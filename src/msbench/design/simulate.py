"""Simulated datasets of the three road studies in the plug-in folder format.

``msbench design simulate-data --study {wp13,wp23,wp43}`` writes a folder that
loads with ``msbench.datasets.folder.FolderDataset`` and has the files and columns
of the kit: ``dataset.toml``, ``ratings.csv``, ``exposure.csv``, ``sessions.csv``,
``motion/``, ``cue/``, ``task/`` (event logs) and ``task_summary.csv`` (reading
outcomes per journey). The files of the kit that no analysis reads are left out:
``gps/``, ``latency/``, ``audio/``, ``meta/``, ``events.csv`` and
``ratings_meta.csv``. ``truth.csv`` holds the simulated parameters, so that
``prereg-check`` can compare estimates with the truth. The kit has no such file.

Simulation model (our assumptions, used to exercise the analyses before data
exist):

* Motion comes from ``msmodels.synth.urban_drive`` at 10 Hz, with calm and
  provoking stretches that differ in turn spacing and lateral acceleration. A
  route profile of the route library (columns ``t_s``, ``v_mps``,
  ``kappa_1pm``) can replace it through ``planar_drive``.
* Sickness follows the Oman two-path dynamics with the population time
  constants of the individual fits and a gain drawn from their log-normal
  distribution. A cue of intensity ``x`` multiplies the drive by
  ``1 - efficacy * x``. Ratings come every ``rating_interval_s`` with Gaussian
  noise (SD 0.5), rounded to integers, and the exposure stops at
  ``stop_misc``.
* WP2.3 draws the log build-up rate of each journey from the data-generating
  model of ``msbench.design.g1`` and scales the gain to it.
* WP4.3 uses the cue always on, reactive from the first rating of 4, and, as a
  stand-in for the controller, on only while a provoking stretch lies within
  the preview horizon.
* Reading: words per minute fall with sickness and with cue intensity, and the
  probability of a correct answer falls with sickness.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tomllib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from msmodels import Motion, concatenate
from msmodels.accumulators import OmanPower
from msmodels.synth import planar_drive, urban_drive

from .. import __version__
from ..population import individual_oman_entrant, usable_fit_table
from ..schema import Ratings, Session
from . import g1
from .h3 import ARMS, williams_sequences
from .planning import Planning
from .reading import EVENT_COLUMNS, summarise_task

STUDIES = ("wp13", "wp23", "wp43")
FS_MOTION = 10.0
RATING_NOISE = 0.5
PAGE_WORDS = 150
QUICK_N = {"wp13": 8, "wp23": 8, "wp43": 12}
JOURNEY_FOLDERS = ("motion", "task", "cue")
CALM = {"turn_every": 70.0, "lateral": 1.2, "stop_every": 120.0, "v_cruise": 13.0}
PROVOKING = {"turn_every": 14.0, "lateral": 3.0, "stop_every": 35.0, "v_cruise": 10.0}


@dataclass(frozen=True)
class PopulationModel:
    log_k1: tuple[float, float]
    tau1: float
    tau2: float
    p: float = 0.4


def population_model() -> PopulationModel:
    fits = usable_fit_table()
    log_k1 = np.log(fits.k1.to_numpy())
    return PopulationModel(
        (float(log_k1.mean()), float(log_k1.std(ddof=1))),
        float(fits.tau1.median()),
        float(fits.tau2.median()),
        float(fits.p.iloc[0]),
    )


@dataclass(frozen=True)
class Route:
    name: str
    motion: Motion
    provoking: np.ndarray
    """Provoking indicator per second."""


def journey_s(study: str, plan: Planning) -> float:
    """Planned exposure of one journey in seconds."""
    return 60.0 * (plan.wp43 if study == "wp43" else plan.h1).journey_min


def study_rngs(study: str, seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Generators for the passengers and for the roads of one study.

    Every study and every seed gets its own random numbers. Two simulated studies would
    share stretches of road if a segment took the sum of the seed and an offset.
    """
    children = np.random.SeedSequence(seed).spawn(2 * len(STUDIES))
    first = 2 * STUDIES.index(study)
    return np.random.default_rng(children[first]), np.random.default_rng(children[first + 1])


def _segment(kind: str, rng: np.random.Generator, duration: float) -> Motion:
    return urban_drive(FS_MOTION, duration, seed=rng, **(PROVOKING if kind == "p" else CALM))


def synthetic_route(name: str, pattern: str, rng: np.random.Generator, duration: float) -> Route:
    """Route of equally long segments; ``pattern`` is a string of c (calm) and p (provoking)."""
    seg_s = duration / len(pattern)
    parts = [_segment(k, rng, seg_s) for k in pattern]
    flags = np.repeat([k == "p" for k in pattern], round(seg_s))
    return Route(name, concatenate(parts), flags)


def route_from_profile(name: str, csv: Path, duration: float, theta: float = 0.7) -> Route:
    """Route from a profile of the route library, looped or cut to ``duration`` seconds."""
    prof = pd.read_csv(csv)
    length = prof["t_s"].iloc[-1]
    tt = np.mod(np.arange(0.0, duration, 1.0 / FS_MOTION), length)
    v = np.interp(tt, prof["t_s"], prof["v_mps"])
    kappa = np.interp(tt, prof["t_s"], prof["kappa_1pm"])
    prov = prof["provoking"].astype(float) if "provoking" in prof else prof["rms_h"] >= theta
    seconds = np.mod(np.arange(duration), length)
    flags = np.interp(seconds, prof["t_s"], prov.to_numpy(dtype=float)) > 0.5
    return Route(name, planar_drive(FS_MOTION, v, kappa), flags)


def study_routes(
    study: str, plan: Planning, seed: int, profiles: dict[str, Path] | None = None
) -> list[Route]:
    duration = journey_s(study, plan)
    if profiles:
        return [route_from_profile(n, p, duration) for n, p in profiles.items()]
    _, rng = study_rngs(study, seed)
    if study == "wp13":  # two routes that change road type within the journey
        return [
            synthetic_route("sim_mixed_a", "cccppp", rng, duration),
            synthetic_route("sim_mixed_b", "pppccc", rng, duration),
        ]
    if study == "wp23":  # one provoking route
        return [synthetic_route("sim_provoking", "pppppp", rng, duration)]
    return [synthetic_route("sim_alternating", "cpcpcp", rng, duration)]


def motion_session(motion: Motion) -> Session:
    """Session with one meaningless rating, for functions that read the motion of a session."""
    return Session(
        dataset="sim",
        participant="x",
        session="x",
        ratings=Ratings(t=np.array([0.0]), value=np.array([0.0]), scale="misc"),
        motion_on=((0.0, motion.duration),),
        duration=motion.duration,
        motion=motion,
    )


def amplitude_drive(motion: Motion) -> np.ndarray:
    """Drive of the individual Oman entrant (acceleration envelope) at 1 Hz."""
    source = individual_oman_entrant().source
    return source.signal(motion_session(motion), 1.0)[: round(motion.duration)]


def run_journey(
    drive: np.ndarray,
    k1: float,
    pop: PopulationModel,
    efficacy: float,
    policy: np.ndarray | Callable[[list[float]], float],
    plan: Planning,
    rng: np.random.Generator,
) -> dict:
    """Sickness, ratings and stop of one journey with one rating per interval.

    ``policy`` holds the cue intensity of every rating interval, or it gives the intensity
    from the ratings so far. Only the second case needs one filter call per interval.
    """
    acc = OmanPower(k1=k1, k2=1.0, tau1=pop.tau1, tau2=pop.tau2, p=pop.p)
    step = round(plan.measures.rating_interval_s)
    n = drive.size // step
    drive = drive[: n * step]
    noise = rng.normal(0.0, RATING_NOISE, n)
    if callable(policy):
        x, misc_s, ratings, state = np.zeros(n), np.zeros(drive.size), [], None
        for k in range(n):
            x[k] = policy(ratings)
            sl = slice(k * step, (k + 1) * step)
            misc_s[sl], state = acc.run(drive[sl] * (1.0 - efficacy * x[k]), 1.0, state)
            ratings.append(float(np.clip(np.rint(misc_s[sl][-1] + noise[k]), 0, 10)))
        value = np.array(ratings)
    else:
        x = policy
        misc_s, _ = acc.run(drive * (1.0 - efficacy * np.repeat(x, step)), 1.0)
        value = np.clip(np.rint(misc_s[step - 1 :: step] + noise), 0, 10)
    high = np.flatnonzero(value >= plan.safety.stop_misc)
    last = int(high[0]) + 1 if high.size else n
    stop = last * step
    return {
        "t": step * np.arange(1.0, last + 1),
        "value": value[:last],
        "stop": float(stop),
        "stopped": bool(high.size),
        "misc_s": misc_s[:stop],
        "x_s": np.repeat(x, step)[:stop],
    }


def reading_events(
    misc_s: np.ndarray, x_s: np.ndarray, base_wpm: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Pages of ``PAGE_WORDS`` words with one four-option question each."""
    rows, t, page = [], 0.0, 0
    end = float(misc_s.size)
    while True:
        k = min(int(t), misc_s.size - 1)
        wpm = max(base_wpm * (1.0 - 0.05 * misc_s[k]) * (1.0 - 0.08 * x_s[k]), 30.0)
        dur = PAGE_WORDS / wpm * 60.0 * rng.lognormal(0.0, 0.1)
        if t + dur + 5.0 > end:
            break
        page += 1
        pid = f"p{page:03d}"
        rows.append((t, "page_shown", pid, "", "", np.nan, np.nan, np.nan))
        rows.append((t + dur, "page_done", pid, "", "", np.nan, PAGE_WORDS, dur))
        p_ok = float(np.clip(0.92 - 0.06 * misc_s[min(int(t + dur), misc_s.size - 1)], 0.1, 0.95))
        ok = bool(rng.random() < p_ok)
        choice = "abcd"[0 if ok else int(rng.integers(1, 4))]
        answer = (t + dur + 4.0, "answer", pid, f"q{page:03d}", choice, float(ok), np.nan, np.nan)
        rows.append(answer)
        t += dur + 5.0
    return pd.DataFrame(rows, columns=list(EVENT_COLUMNS))


def _reactive(threshold: float) -> Callable[[list[float]], float]:
    return lambda ratings: float(any(r >= threshold for r in ratings))


def _preview(provoking: np.ndarray, horizon: float, step: int) -> np.ndarray:
    """Cue on in every rating interval with a provoking stretch before the end of the preview."""
    starts = range(0, provoking.size - step + 1, step)
    return np.array([float(provoking[t : int(t + step + horizon)].any()) for t in starts])


def _journey_plan(
    study: str,
    plan: Planning,
    n: int,
    rng: np.random.Generator,
    arms: tuple[str, ...] = ARMS,
    n_routes: int = 1,
) -> list[dict]:
    """Participant, session, period, condition, cue, site and simulation inputs per journey.

    In WP4.3 a participant rides the same route in every arm, and participants take the
    routes in turn.
    """
    rows = []
    if study == "wp13":
        for i in range(n):
            order = (0, 1) if i % 2 == 0 else (1, 0)
            for j, r in enumerate(order):
                rows.append(
                    {"i": i, "period": j + 1, "condition": "no_cue", "cue": "none", "route": r}
                )
    elif study == "wp23":
        w = plan.wp23
        design = g1.base_design(
            plan, n=n, sd_pc=w.sim_sd_person_by_cue, delta=w.sim_pop_diff_log_rate
        )
        sim = g1.simulate(design, 1, rng)
        names = ("control", "vibrotactile", "visual")
        for i in range(n):
            for j in range(design.journeys):
                y = sim["y"][0, i, j]
                if np.isnan(y):
                    continue
                c = int(sim["cond"][0, i, j])
                rows.append(
                    {
                        "i": i,
                        "period": j + 1,
                        "condition": names[c],
                        "cue": names[c] if c else "none",
                        "route": 0,
                        "log_rate": float(y),
                    }
                )
    else:
        seqs = williams_sequences(len(arms))
        for i in range(n):
            seq = seqs[i % len(seqs)]
            for j, a in enumerate(seq):
                rows.append(
                    {
                        "i": i,
                        "period": j + 1,
                        "sequence": i % len(seqs) + 1,
                        "condition": arms[a],
                        "cue": "none" if arms[a] == "no_cue" else "visual_dots",
                        "route": i % n_routes,
                    }
                )
    for r in rows:
        if study == "wp13":
            r["site"] = "UCL"
        else:
            r["site"] = "UCL" if r["i"] < n // 2 else "Glasgow"
    return rows


@dataclass(frozen=True)
class SimulatedJourney:
    """One simulated journey: its place in the design, the route and what was recorded."""

    participant: str
    session: str
    row: dict
    route: Route
    result: dict
    """Output of ``run_journey``."""
    events: pd.DataFrame
    """Event log of the reading task."""
    truth: dict

    def ratings(self) -> list[dict]:
        head = {"participant": self.participant, "session": self.session}
        pairs = zip(self.result["t"], self.result["value"], strict=True)
        return [{**head, "t": t, "value": v} for t, v in pairs]

    def task(self, plan: Planning) -> dict:
        res, limit = self.result, plan.measures.comprehension_threshold
        return {
            "participant": self.participant,
            "session": self.session,
            **summarise_task(self.events, 0.0, res["stop"], res["stopped"], limit),
        }


def simulate_journeys(
    study: str,
    plan: Planning,
    seed: int,
    quick: bool = False,
    profiles: dict[str, Path] | None = None,
    arms: tuple[str, ...] = ARMS,
    log_rate_shift: float = 0.0,
) -> Iterator[SimulatedJourney]:
    """Every journey of one simulated study. ``arms`` applies to WP4.3 and may add ``no_cue``.

    ``log_rate_shift`` moves the mean log build-up rate of all passengers. A negative value
    gives a sample in which fewer people become sick than the fits of the open data predict.
    """
    if study not in STUDIES:
        raise ValueError(f"study must be one of {STUDIES}")
    rng, _ = study_rngs(study, seed)
    n = (
        QUICK_N[study]
        if quick
        else {"wp13": plan.wp13.n, "wp23": plan.wp23.n}.get(study, plan.wp43.n)
    )
    pop = population_model()
    routes = study_routes(study, plan, seed, profiles)
    drives = [amplitude_drive(r.motion) for r in routes]
    step = round(plan.measures.rating_interval_s)
    off = np.zeros(drives[0].size // step)
    policies = [
        {
            "no_cue": off,
            "always_on": np.ones_like(off),
            "reactive": _reactive(plan.h1.onset_misc),
            "forecast_driven": _preview(r.provoking, plan.controller.preview_s, step),
        }
        for r in routes
    ]
    people = {
        i: {
            "k1": float(np.exp(rng.normal(*pop.log_k1) + log_rate_shift / pop.p)),
            "efficacy": float(np.clip(rng.normal(0.3, 0.1), 0.0, 0.8)),
            "base_wpm": float(rng.normal(220.0, 35.0)),
        }
        for i in range(n)
    }
    sd_day = plan.wp23.sd_day_log_rate
    for row in _journey_plan(study, plan, n, rng, arms, len(routes)):
        i, person = row["i"], people[row["i"]]
        route = routes[row["route"]]
        k1 = person["k1"]
        if study == "wp23":
            k1 = float(np.exp(pop.log_k1[0] + (row["log_rate"] + log_rate_shift) / pop.p))
        else:
            k1 *= float(np.exp(rng.normal(0.0, sd_day) / pop.p))
        if study == "wp43":
            policy, eff = policies[row["route"]][row["condition"]], person["efficacy"]
        else:  # the log build-up rate of WP2.3 already holds the effect of the cue
            policy, eff = off, 0.0
        res = run_journey(drives[row["route"]], k1, pop, eff, policy, plan, rng)
        events = reading_events(res["misc_s"], res["x_s"], person["base_wpm"], rng)
        truth = {
            "k1": k1,
            "log_rate": row.get("log_rate", np.nan),
            "efficacy": eff,
            "base_wpm": person["base_wpm"],
            "stopped": int(res["stopped"]),
        }
        yield SimulatedJourney(f"P{i + 1:03d}", f"S{row['period']}", row, route, res, events, truth)


def _motion_lines(motion: Motion) -> list[str]:
    """Header and rows of the motion file of a complete journey."""
    frame = pd.DataFrame({"t": np.round(motion.t, 2)})
    frame[["ax", "ay", "az"]] = np.round(motion.acc, 4)
    frame[["wx", "wy", "wz"]] = np.round(motion.gyro, 5)
    return frame.to_csv(index=False, lineterminator="\n").splitlines(keepends=True)


def dataset_stamp(plan: Planning, seed: int, quick: bool) -> str:
    """Everything that determines a simulated dataset. ``prereg-check`` reuses only equal ones."""
    values = json.dumps(plan.as_dict(), sort_keys=True)
    digest = hashlib.sha256(values.encode()).hexdigest()[:12]
    return f"seed {seed}; quick {quick}; planning {digest}; msbench {__version__}"


def _write_manifest(study: str, plan: Planning, out: Path, notes: str) -> None:
    lines = [
        f'id = "sim_{study}"',
        f'title = "Simulated {study.upper()} dataset (CALM-RIDE design analysis)"',
        'citation = "Simulated by msbench design simulate-data"',
        'url = "https://github.com/M-Colley/motion-sickness-benchmark"',
        'licence = "CC BY 4.0"',
        'rating_scale = "misc"',
        'setting = "simulated passenger car journeys with a reading task"',
        f'notes = "{notes}"',
        f"stop_rating = {plan.safety.stop_misc:g}",
        f"sim_step = {plan.measures.rating_interval_s:g}",
    ]
    (out / "dataset.toml").write_text("\n".join(lines) + "\n")


def _clear(study: str, out: Path) -> None:
    """Remove the journeys of an earlier simulation, because the new one can lack some of them."""
    manifest = out / "dataset.toml"
    if not manifest.exists():
        return
    if tomllib.loads(manifest.read_text(encoding="utf-8")).get("id") != f"sim_{study}":
        raise FileExistsError(f"{out} holds another dataset")
    for sub in JOURNEY_FOLDERS:
        if (out / sub).exists():
            shutil.rmtree(out / sub)


def simulate_study(
    study: str,
    plan: Planning,
    out: Path,
    seed: int,
    quick: bool = False,
    profiles: dict[str, Path] | None = None,
) -> Path:
    """Write the simulated dataset of one study and return its folder.

    WP4.3 lacks one reactive journey, so that the checks cover an incomplete participant.
    The function replaces an earlier simulation of the study in ``out`` and refuses a folder
    with another dataset.
    """
    _clear(study, out)
    for sub in JOURNEY_FOLDERS:
        (out / sub).mkdir(parents=True, exist_ok=True)
    _write_manifest(study, plan, out, "incomplete")
    ratings, exposure, sessions, tasks, truth = [], [], [], [], []
    motion: dict[str, list[str]] = {}  # journeys on the same route share their rows
    journeys = list(simulate_journeys(study, plan, seed, quick, profiles))
    last = journeys[-1].participant
    for journey in journeys:
        pid, sid, row, route, res = (
            journey.participant, journey.session, journey.row, journey.route, journey.result
        )  # fmt: skip
        if (study, pid, row["condition"]) == ("wp43", last, "reactive"):
            continue
        ratings += journey.ratings()
        exposure.append({"participant": pid, "session": sid, "start": 0.0, "stop": res["stop"]})
        sessions.append(
            {
                "participant": pid,
                "session": sid,
                "condition": row["condition"],
                "cue": row["cue"],
                "route": route.name,
                "site": row["site"],
                "date": f"2028-01-{row['period']:02d}",
                "vehicle": "sim",
                "notes": "simulated",
                "stopped": int(res["stopped"]),
            }
        )
        events = journey.events
        events.to_csv(out / "task" / f"{pid}__{sid}.csv", index=False, float_format="%.3f")
        x_on = res["x_s"]
        cue_t = np.arange(x_on.size, dtype=float)
        change = np.r_[True, np.diff(x_on) != 0]
        pd.DataFrame(
            {
                "t": cue_t[change],
                "intensity": x_on[change],
                "on": (x_on[change] > 0).astype(int),
                "params_json": json.dumps({"kind": row["cue"]}),
            }
        ).to_csv(out / "cue" / f"{pid}__{sid}.csv", index=False)
        tasks.append(journey.task(plan))
        truth.append({"participant": pid, "session": sid, **journey.truth})
        if route.name not in motion:
            motion[route.name] = _motion_lines(route.motion)
        rows = motion[route.name][: 1 + round(res["stop"] * FS_MOTION)]
        (out / "motion" / f"{pid}__{sid}.csv").write_text("".join(rows), newline="\n")
    for name, table in (
        ("ratings", ratings),
        ("exposure", exposure),
        ("sessions", sessions),
        ("task_summary", tasks),
        ("truth", truth),
    ):
        pd.DataFrame(table).to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    routes = f"; routes {', '.join(profiles)}" if profiles else ""
    _write_manifest(study, plan, out, dataset_stamp(plan, seed, quick) + routes)
    return out
