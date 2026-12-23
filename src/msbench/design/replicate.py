"""``msbench design replicate``: the pre-registered tests on many simulated studies.

The power values of ``h1`` and ``h3`` follow from assumed effect sizes. This step
derives the effects instead. It draws whole studies from the simulation model of
``msbench.design.simulate``, in which sickness follows the individual Oman fits of the
open data, a person's log build-up rate varies between days with ``sd_day_log_rate``,
and reading slows with sickness and with the cue. Every simulated study goes through
the pre-registered analysis.

``trial``
    WP4.3 with a no-cue arm in addition, on the synthetic alternating route or on the
    planned routes. Outcomes per journey: mean MISC (``misc``), comprehension-weighted
    reading speed (``crs``), words per minute (``wpm``), words read (``words``), productive
    travel time as pre-registered (``productive_min``, until the accuracy of the last five
    answers falls below the threshold or symptoms stop the reading), and the time before the
    first rating at the onset level of H1 (``symptom_free_min``). Both times are in minutes
    and end with the journey. ``<arm>_onset`` is the share of journeys that reach the onset
    level, to be compared with ``p_onset`` in ``planning.toml``. ``<arm>_strong`` is the
    share that reaches ``controller.s_crit_misc``, the level at which road studies often
    end a journey. ``<arm>_cue`` is the mean cue intensity until the end of the journey.
``forecast``
    WP1.3 for training and the WP2.3 control journeys as test set. H1 as registered, and
    the forecast error against the current rating at several horizons.

The forecast-driven arm uses the stand-in of ``simulate``: the cue is on while a
provoking stretch lies within the preview. The simulated passengers follow the model
class of the ``conflict`` forecaster, so the results for H1 are the best case.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..schema import Ratings, Session
from .analysis import wp13, wp43
from .planning import Planning
from .simulate import SimulatedJourney, simulate_journeys

ARMS = ("no_cue", "always_on", "reactive", "forecast_driven")
OUTCOMES = ("misc", "crs", "wpm", "words", "productive_min", "symptom_free_min")
CONTRASTS = (
    ("forecast_driven", "always_on"),
    ("forecast_driven", "no_cue"),
    ("always_on", "no_cue"),
    ("reactive", "always_on"),
)
HORIZONS_S = (120.0, 300.0, 600.0)


def _tables(journeys: list[SimulatedJourney], plan: Planning) -> pd.DataFrame:
    sessions = pd.DataFrame(
        [
            {
                "participant": j.participant,
                "session": j.session,
                "condition": j.row["condition"],
                "period": j.row["period"],
                "sequence": j.row["sequence"],
                "site": j.row["site"],
            }
            for j in journeys
        ]
    )
    ratings = pd.DataFrame([r for j in journeys for r in j.ratings()])
    task = pd.DataFrame([j.task(plan) for j in journeys])
    return wp43.build_table(sessions, ratings, task, plan)


def _onset_min(journey: SimulatedJourney, plan: Planning) -> float:
    """Minutes before the first rating at the onset level, infinite without one."""
    high = journey.result["value"] >= plan.h1.onset_misc
    if not high.any():
        return float("inf")
    return float(journey.result["t"][high.argmax()] - plan.measures.rating_interval_s) / 60.0


def trial_replicate(
    seed: int,
    plan: Planning,
    profiles: dict[str, Path] | None = None,
    quick: bool = False,
    log_rate_shift: float = 0.0,
) -> dict[str, float]:
    """One simulated WP4.3 trial: the H3 decision and every contrast."""
    journeys = list(simulate_journeys("wp43", plan, seed, quick, profiles, ARMS, log_rate_shift))
    table = _tables(journeys, plan)
    table["productive_min"] = table["usable_time_s"] / 60.0
    index = pd.MultiIndex.from_frame(table[["participant", "session"]])
    onset = pd.Series({(j.participant, j.session): _onset_min(j, plan) for j in journeys})
    minutes = onset.reindex(index).to_numpy()
    table["onset"] = np.isfinite(minutes)
    peak = pd.Series({(j.participant, j.session): j.result["value"].max() for j in journeys})
    table["strong"] = peak.reindex(index).to_numpy() >= plan.controller.s_crit_misc
    cue = pd.Series({(j.participant, j.session): j.result["x_s"].mean() for j in journeys})
    table["cue"] = cue.reindex(index).to_numpy()
    table["symptom_free_min"] = np.where(table["onset"], minutes, plan.wp43.journey_min)
    out: dict[str, float] = {"seed": seed}
    tests = wp43.paired_tests(table, plan)
    out |= {k: tests[k] for k in ("ni_reject", "sup_reject", "h3")}
    wide = table.pivot(index="participant", columns="arm", values=list(OUTCOMES))
    for arm in ARMS:
        for y in OUTCOMES:
            out[f"{arm}_{y}"] = float(wide[(y, arm)].mean())
        for y in ("stopped", "strong", "onset", "cue"):
            out[f"{arm}_{y}"] = float(table.loc[table.arm == arm, y].mean())
    for a, b in CONTRASTS:
        for y in OUTCOMES:
            d = (wide[(y, a)] - wide[(y, b)]).dropna().to_numpy()
            better = "less" if y == "misc" else "greater"
            name = f"{a}_vs_{b}_{y}"
            out[f"{name}_diff"] = float(d.mean())
            out[f"{name}_sd"] = float(d.std(ddof=1))
            out[f"{name}_reject"] = bool(
                stats.ttest_1samp(d, 0.0, alternative=better).pvalue < plan.wp43.alpha_one_sided
            )
    return out


def _session(journey: SimulatedJourney, dataset: str) -> Session:
    stop = journey.result["stop"]
    return Session(
        dataset=dataset,
        participant=journey.participant,
        session=journey.session,
        ratings=Ratings(t=journey.result["t"], value=journey.result["value"], scale="misc"),
        motion_on=((0.0, stop),),
        duration=stop,
        motion=journey.route.motion.crop(0.0, stop),
        condition={"condition": journey.row["condition"]},
    )


def forecast_replicate(
    seed: int, plan: Planning, quick: bool = False, log_rate_shift: float = 0.0
) -> dict[str, float]:
    """One simulated WP1.3 with its test set: the H1 decision and the errors per horizon."""
    journeys = partial(
        simulate_journeys, plan=plan, seed=seed, quick=quick, log_rate_shift=log_rate_shift
    )
    train = [_session(j, "wp13") for j in journeys("wp13")]
    test = [_session(j, "wp23") for j in journeys("wp23") if j.row["condition"] == "control"]
    fits = wp13.fit_forecasters(train, n_spread=0, n_starts=1)
    res, _, _ = wp13.analyse_sessions(train, test, plan, fits)
    out: dict[str, float] = {"seed": seed, "test_onsets": res["test_onsets"], "h1": res["h1"]}
    for m in wp13.METHODS:
        out[f"{m}_hit_rate"] = float(res[f"{m}_hit_rate"])
        out[f"{m}_fa_per_30min"] = float(res[f"{m}_fa_per_30min"])
    for horizon in HORIZONS_S:
        scores = wp13.score_table(train, test, plan, fits, horizon)
        scores = scores[scores.split == "test"]
        error = (scores["score"] - scores["obs_ahead"]).abs()
        mae = error.groupby([scores["participant"], scores["method"]]).mean().unstack()
        label = f"{horizon / 60:g}min"
        for m in wp13.METHODS:
            out[f"{m}_mae_{label}"] = float(mae[m].mean())
        for b in ("current_rating", "elapsed_time"):
            d = (mae["conflict"] - mae[b]).dropna().to_numpy()
            p = stats.ttest_1samp(d, 0.0, alternative="less").pvalue
            out[f"conflict_vs_{b}_mae_{label}_reject"] = bool(p < plan.wp43.alpha_one_sided)
    return out


def replicate(one: Callable[[int], dict], reps: int, seed: int, workers: int) -> pd.DataFrame:
    """Run ``one`` for ``reps`` seeds that start at ``1000 * seed``."""
    seeds = range(1000 * seed, 1000 * seed + reps)
    if workers <= 1:
        return pd.DataFrame([one(s) for s in seeds])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(list(pool.map(one, seeds, chunksize=1)))


def summarise(frame: pd.DataFrame, study: str) -> pd.DataFrame:
    """Mean over replicates and its Monte Carlo error. The mean of a decision is its power."""
    values = frame.drop(columns="seed").astype(float)
    return pd.DataFrame(
        {
            "study": study,
            "quantity": values.columns,
            "mean": values.mean().to_numpy(),
            "mc_se": (values.std(ddof=1) / np.sqrt(len(values))).to_numpy(),
            "reps": len(values),
        }
    )


def run(
    plan: Planning,
    reps: int,
    seed: int,
    workers: int,
    routes: Path | None,
    quick: bool = False,
    log_rate_shift: float = 0.0,
    studies: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Summary table and per-replicate tables of all studies, or of those in ``studies``."""
    profiles = {p.stem: p for p in sorted(routes.glob("*/*.csv"))} if routes else {}
    common = {"plan": plan, "quick": quick, "log_rate_shift": log_rate_shift}
    jobs = {
        "trial_alternating": partial(trial_replicate, **common),
        "forecast": partial(forecast_replicate, **common),
    }
    if profiles:
        jobs["trial_planned"] = partial(trial_replicate, profiles=profiles, **common)
    if studies:
        jobs = {name: jobs[name] for name in studies}
    frames = {name: replicate(one, reps, seed, workers) for name, one in jobs.items()}
    summary = pd.concat([summarise(f, name) for name, f in frames.items()], ignore_index=True)
    return summary, frames
