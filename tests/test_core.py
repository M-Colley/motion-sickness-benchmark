"""Benchmark core on synthetic data: plug-in registration, fitting, protocols, folder format."""

import hashlib
import json
import re
import threading
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import msmodels as ms
import numpy as np
import pandas as pd
import pytest
from msmodels.accumulators import LeakyDose, OmanHill, OmanPower
from scipy.integrate import trapezoid

import msbench
from msbench import metrics
from msbench.cli import main
from msbench.dataset import RemoteFile
from msbench.datasets.folder import FolderDataset
from msbench.entrants import (
    Entrant,
    ExposureSource,
    FeatureSource,
    ModelSource,
    _step_means,
    default_sources,
    structure_entrants,
)
from msbench.fitting import Design, _pack, fit_gain, fit_group, spread_points
from msbench.protocols import RatingTable, run_protocols, score_folds
from msbench.report import key_numbers, write_leaderboard
from msbench.run import SCORE_COLUMNS, entrants_for, paired_columns, summarise
from msbench.schema import DatasetInfo, Features, Ratings, Session

TRUE = OmanPower(k1=30.0, k2=1.0, tau1=60.0, tau2=500.0, p=0.4)
FS = 10.0
LEAKY = LeakyDose(gain=0.02, tau=1800.0)
COARSE_STEP = 60.0


def synthetic_sessions(n_participants: int = 6, noise: float = 0.2) -> list[Session]:
    """Sinusoidal exposures whose ratings follow known Oman dynamics times a personal gain."""
    rng = np.random.default_rng(0)
    out = []
    for i in range(n_participants):
        gain = float(np.exp(rng.normal(0.0, 0.4)))
        for j, amp in enumerate((1.0, 2.0)):
            duration = 1500.0
            motion_on = ((0.0, 900.0),)
            t = np.arange(round(duration * FS) + 1) / FS
            ax = amp * np.sin(2 * np.pi * 0.3 * t) * (t < 900.0)
            motion = ms.Motion.from_axes(FS, ax=ax)
            env = ms.drives.AccelerationEnvelope().drive(motion)
            traj, _ = TRUE.run(env, FS)
            tr = np.arange(0.0, duration + 1, 60.0)
            value = gain * np.interp(tr, t, traj) + rng.normal(0.0, noise, tr.size)
            out.append(
                Session(
                    dataset="synthetic",
                    participant=f"S{i:02d}",
                    session=f"A{j}",
                    ratings=Ratings(t=tr, value=np.maximum(value, 0.0), scale="misc"),
                    motion_on=motion_on,
                    duration=duration,
                    motion=motion,
                    condition={"amplitude": amp},
                )
            )
    return out


@msbench.register_dataset
class Synthetic(msbench.Dataset):
    info = DatasetInfo(
        id="synthetic",
        title="Synthetic Oman passengers",
        citation="generated in the test suite",
        url="",
        licence="CC0",
        level="motion",
    )

    def load(self) -> Iterator[Session]:
        yield from synthetic_sessions()


def coarse_sessions(n_participants: int = 4, noise: float = 0.05) -> list[Session]:
    """Sessions of 6 h: one intensity value per 5 min and ratings of a known leaky dose.

    The length is no multiple of the 60 s step, and the last rating lies at the end.
    """
    rng = np.random.default_rng(1)
    duration = 6 * 3600.0 + 25.0
    t = np.arange(round(duration) + 1.0)
    out = []
    for i in range(n_participants):
        gain = float(np.exp(rng.normal(0.0, 0.3)))
        for j in range(2):
            start = np.arange(0.0, duration, 300.0) + 17.0  # off the 60 s grid on purpose
            value = 0.3 + 0.2 * np.sin(2 * np.pi * start / 7200.0 + i + j)
            value += rng.normal(0.0, 0.05, start.size)
            feature = Features(t=start, value=np.maximum(value, 0.0), name="aw", unit="m/s^2")
            traj, _ = LEAKY.run(feature.sample(t), 1.0)
            tr = np.append(np.arange(1337.0, duration, 1200.0), duration)
            rating = gain * np.interp(tr, t, traj) + rng.normal(0.0, noise, tr.size)
            out.append(
                Session(
                    dataset="synthetic_coarse",
                    participant=f"C{i:02d}",
                    session=f"D{j}",
                    ratings=Ratings(t=tr, value=np.maximum(rating, 0.0), scale="misc"),
                    motion_on=((0.0, duration),),
                    duration=duration,
                    features={"aw": feature},
                )
            )
    return out


@msbench.register_dataset
class SyntheticCoarse(msbench.Dataset):
    info = DatasetInfo(
        id="synthetic_coarse",
        title="Synthetic sessions of 6 h with 5 min input",
        citation="generated in the test suite",
        url="",
        licence="CC0",
        level="features",
        sim_step=COARSE_STEP,
    )

    def load(self) -> Iterator[Session]:
        yield from coarse_sessions()


def test_registered_dataset_is_discoverable():
    assert "synthetic" in msbench.available_datasets()
    assert "atdoms" in msbench.available_datasets()
    ds = msbench.get_dataset("synthetic")
    assert len(ds.sessions) == 12
    assert ds.participants()[0] == "S00"


def test_signal_cache_keeps_sources_and_sessions_apart():
    """Equal names must not share a signal: neither two drive stages nor two recordings."""
    first, second = (one_minute_session(amp) for amp in (1.0, 2.0))
    x = ModelSource(stage=ms.drives.AccelerationEnvelope(axes="x"))
    z = ModelSource(stage=ms.drives.AccelerationEnvelope(axes="z"))
    assert first.key == second.key and x.name == z.name
    signal = x.signal(first, 1.0)
    assert x.signal(first, 1.0) is signal
    assert x.signal(second, 1.0)[-1] == pytest.approx(2.0 * signal[-1])
    assert not np.allclose(z.signal(first, 1.0), signal)


def one_minute_session(amp: float) -> Session:
    """One minute of sinusoidal motion under an id that all recordings share."""
    t = np.arange(round(60 * FS) + 1) / FS
    return Session(
        dataset="same",
        participant="same",
        session="same",
        ratings=Ratings(t=np.array([60.0]), value=np.array([0.0]), scale="misc"),
        motion_on=((0.0, 60.0),),
        duration=60.0,
        motion=ms.Motion.from_axes(FS, ax=amp * np.sin(2 * np.pi * 0.3 * t)),
    )


def test_design_matches_per_session_simulation():
    sessions = synthetic_sessions(3)
    entrant = structure_entrants(default_sources(sessions))[-1]  # oman_power|amplitude
    assert entrant.name == "oman_power|amplitude"
    design = Design(entrant, sessions)
    raw = design.raw()
    start = 0
    for s in sessions:
        single = entrant.raw(s)
        expected = np.interp(s.ratings.t, s.time_grid(entrant.fs), single)
        assert np.allclose(raw[start : start + s.ratings.n], expected, rtol=1e-9, atol=1e-9)
        start += s.ratings.n


def test_design_interpolates_the_output_of_the_accumulator():
    """Ratings between two samples. The output power law is not linear, so it comes first."""
    ratings = Ratings(t=np.array([100.5, 950.25]), value=np.zeros(2), scale="misc")
    session = replace(synthetic_sessions(1)[0], ratings=ratings)
    entrant = Entrant("oman", ExposureSource(), OmanPower(), link="identity", fs=1.0)
    for theta in ({}, {"k1": 5.0, "tau1": 30.0, "tau2": 700.0, "p": 2.5}):
        out, _ = entrant.accumulator.with_params(**theta).run(session.exposure(1.0), 1.0)
        expected = [(out[100] + out[101]) / 2, 0.75 * out[950] + 0.25 * out[951]]
        assert Design(entrant, [session]).raw(theta) == pytest.approx(expected, rel=1e-12)


def test_fit_recovers_generating_structure():
    sessions = synthetic_sessions()
    entrants = {e.name: e for e in structure_entrants(default_sources(sessions))}
    scores = {}
    for name in ("oman_power|amplitude", "power_time|exposure", "energy_dose|amplitude"):
        res = run_protocols(entrants[name], sessions, protocols=("lopo", "personal"), n_starts=2)
        scores[name] = (
            res["lopo"].scores["rmse"].mean(),
            res["personal"].scores["rmse"].mean(),
        )
    # The generating structure wins, and a personal gain removes most of the error.
    assert scores["oman_power|amplitude"][0] < scores["power_time|exposure"][0]
    assert scores["oman_power|amplitude"][0] < scores["energy_dose|amplitude"][0]
    assert scores["oman_power|amplitude"][1] < 0.6 * scores["oman_power|amplitude"][0]
    assert scores["oman_power|amplitude"][1] < 0.45


def test_group_fit_is_deterministic():
    sessions = synthetic_sessions(4)
    entrant = structure_entrants({"exposure": ExposureSource()})[2]  # leaky_dose
    design = Design(entrant, sessions)
    train = design.participant != "S00"
    a = fit_group(design, train, n_starts=2, seed=1)
    b = fit_group(design, train, n_starts=2, seed=1)
    assert a == b


def test_spread_points_are_nested_and_inside_the_unit_cube():
    assert spread_points(7, 1)[:, 0].tolist() == [0.5, 0.75, 0.25, 0.375, 0.875, 0.625, 0.125]
    assert np.array_equal(spread_points(3, 2), spread_points(7, 2)[:3])
    points = spread_points(7, 2)
    assert ((points > 0.0) & (points < 1.0)).all()
    assert spread_points(0, 2).shape == (0, 2)
    assert spread_points(4, 0).shape == (0, 0)


def test_spread_starts_never_raise_the_training_error():
    # The spread starts come on top of the Gaussian ones, so the best fit can only improve.
    sessions = synthetic_sessions(4)
    entrants = {e.name: e for e in structure_entrants(default_sources(sessions))}
    for name in ("leaky_dose|exposure", "oman_power|amplitude", "energy_dose|exposure"):
        design = Design(entrants[name], sessions)
        train = design.participant != "S00"
        plain = fit_group(design, train, n_starts=2, n_spread=0)
        spread = fit_group(design, train, n_starts=2, n_spread=3)
        assert spread.sse <= plain.sse
        if name.startswith("energy_dose"):  # no time constant, no spread starts
            assert spread == plain


def test_personal_protocol_scores_the_participants_with_two_sessions():
    def session(participant: str, name: str, rating: float) -> Session:
        ratings = Ratings(t=np.array([60.0, 120.0]), value=np.full(2, rating), scale="misc")
        return Session("d", participant, name, ratings, ((0.0, 120.0),), duration=120.0)

    def score(sessions: list[Session]) -> dict:
        table = RatingTable.from_sessions(sessions)
        folds = {s.participant: (0.0, np.ones(table.obs.size)) for s in sessions}
        return score_folds(table, sessions, folds, pd.DataFrame(), protocols=("lopo", "personal"))

    first, second, only = session("P1", "A", 2.0), session("P1", "B", 4.0), session("P2", "A", 5.0)
    results = score([first, second, only])
    assert results["lopo"].scores["participant"].tolist() == ["P1", "P2"]
    # With a constant prediction of 1, the gain of a session is the rating of the other one.
    # Session A is predicted as 4 and session B as 2, so every error is 2.
    assert results["personal"].scores["participant"].tolist() == ["P1"]
    assert results["personal"].scores["rmse"].tolist() == [2.0]
    assert set(score([first, only])) == {"lopo"}


def test_forecast_pairs_stay_inside_one_phase():
    sessions = synthetic_sessions(4)
    entrant = structure_entrants(default_sources(sessions))[-1]
    res = run_protocols(entrant, sessions, protocols=("forecast",), n_starts=1)["forecast"]
    pairs = res.predictions
    assert set(pairs["horizon"]) == {120.0, 300.0, 600.0}
    # The motion stops at 900 s. No pair may start before and end after the stop, and the
    # rating at the stop is a target.
    target = pairs["t_now"] + pairs["horizon"]
    assert not ((pairs["t_now"] < 900.0) & (target > 900.0)).any()
    assert (target == 900.0).any()
    assert {"mae", "mae_anchored", "mae_persistence", "onset_auc"} <= set(res.scores.columns)


def forecast_pairs(t: np.ndarray, motion_on: tuple, horizons: tuple[float, ...]) -> pd.DataFrame:
    """Forecast pairs of one session with ratings at the times ``t``."""
    ratings = Ratings(t=t, value=np.zeros(t.size), scale="misc")
    session = Session("d", "P", "S", ratings, motion_on, duration=float(t[-1]), t0=float(t[0]))
    table = RatingTable.from_sessions([session])
    folds = {"P": (0.0, np.ones(t.size))}
    results = score_folds(
        table, [session], folds, pd.DataFrame(), protocols=("forecast",), horizons=horizons
    )
    return results["forecast"].predictions


def test_forecast_pairs_have_no_switch_of_the_motion_between_them():
    # One rating per minute. The motion is on from 0 to 300 s and from 600 to 900 s.
    t = np.arange(-60.0, 1201.0, 60.0)
    pairs = forecast_pairs(t, ((0.0, 300.0), (600.0, 900.0)), (120.0,))
    # A rating at a switch is the last target of one phase and the first start of the next one.
    starts = pairs.groupby("moving")["t_now"].apply(list)
    assert starts[True] == [0.0, 60.0, 120.0, 180.0, 600.0, 660.0, 720.0, 780.0]
    assert starts[False] == [300.0, 360.0, 420.0, 480.0, 900.0, 960.0, 1020.0, 1080.0]


@pytest.mark.parametrize(
    "motion_on",
    [((0.0, 300.0), (300.0, 600.0)), ((300.0, 600.0), (0.0, 400.0))],
    ids=["touching", "overlapping"],
)
def test_forecast_pairs_treat_joined_intervals_as_one_phase(motion_on):
    # The motion never switches between 0 and 600 s, so the pairs equal those of one interval.
    t = np.arange(0.0, 901.0, 60.0)
    pairs = forecast_pairs(t, motion_on, (120.0,))
    pd.testing.assert_frame_equal(pairs, forecast_pairs(t, ((0.0, 600.0),), (120.0,)))


def test_forecast_targets_lie_within_one_second_of_the_horizon():
    # 119.5 s is within 1 s of 120 s, and 301.5 s is not within 1 s of 300 s.
    t = np.array([0.0, 119.5, 301.5, 600.0])
    pairs = forecast_pairs(t, ((0.0, 600.0),), (120.0, 300.0, 600.0))
    assert pairs[["t_now", "horizon"]].to_numpy().tolist() == [[0.0, 120.0], [0.0, 600.0]]


def test_vertical_only_model_is_not_applicable_to_horizontal_motion():
    sessions = synthetic_sessions(4)
    from msbench.entrants import published_entrants

    iso = next(e for e in published_entrants() if e.name == "iso2631_msdv_z")
    assert run_protocols(iso, sessions) == {}


def test_dataset_info_checks_the_step():
    base = {"id": "x", "title": "", "citation": "", "url": "", "licence": "CC0"}
    assert DatasetInfo(**base).sim_step == 1.0
    assert DatasetInfo(**base, sim_step=0.5).sim_step == 0.5
    for bad in (0.0, -1.0, 2.5):
        with pytest.raises(ValueError, match="sim_step"):
            DatasetInfo(**base, sim_step=bad)


def test_dataset_step_reaches_baselines_and_structures():
    coarse = entrants_for(msbench.get_dataset("synthetic_coarse"), ("published", "structure"))
    assert {e.family for e in coarse} == {"baseline", "structure"}
    assert all(e.fs == pytest.approx(1.0 / COARSE_STEP) for e in coarse)
    default = entrants_for(msbench.get_dataset("synthetic"), ("structure",))
    assert all(e.fs == 1.0 for e in default)


def test_time_constants_stay_at_or_above_the_step():
    for step in (1.0, COARSE_STEP):
        for entrant in structure_entrants({"exposure": ExposureSource()}, fs=1.0 / step):
            specs = {s.name: s for s in entrant.accumulator.param_specs()}
            space = _pack(entrant)
            lowest, start = space.unpack(space.lo).theta, space.unpack(space.x0).theta
            for name, lower in lowest.items():
                if specs[name].unit != "s":
                    continue
                # At 1 s the declared bounds hold. At 60 s the step replaces lower ones.
                assert lower == pytest.approx(max(specs[name].bounds[0], step))
                assert start[name] >= lower
    with pytest.raises(ValueError, match="time constant tau"):
        Entrant("fixed", ExposureSource(), LeakyDose(gain=1.0, tau=30.0), fs=1.0 / COARSE_STEP)


def test_declared_order_holds_everywhere_in_the_box():
    # Every optimiser point maps to an ordered pair inside the bounds, and the start to the
    # declared values.
    rng = np.random.default_rng(0)
    ordered = set()
    for step in (1.0, COARSE_STEP):
        for entrant in structure_entrants({"exposure": ExposureSource()}, fs=1.0 / step):
            specs = {s.name: s for s in entrant.accumulator.param_specs()}
            pairs = [(s.name, s.below) for s in specs.values() if getattr(s, "below", None)]
            space = _pack(entrant)
            assert len(space.ordered) == len(pairs)
            if not pairs:
                continue
            ordered.add(entrant.name.split("|")[0])
            declared = {name: specs[name].value for name in entrant.fit}
            assert space.unpack(space.x0).theta == pytest.approx(declared)
            u = rng.random((200, space.lo.size))
            u[0], u[1] = 0.0, 1.0  # lowest and highest corner
            u[2, ::2], u[2, 1::2] = 0.0, 1.0  # two mixed corners
            u[3] = 1.0 - u[2]
            for x in space.lo + u * (space.hi - space.lo):
                theta = space.unpack(x).theta
                for low, up in pairs:
                    assert theta[low] <= theta[up] * (1.0 + 1e-12)
                for name, value in theta.items():
                    s = specs[name]
                    lower = max(s.bounds[0], step) if s.unit == "s" else s.bounds[0]
                    assert lower * (1.0 - 1e-12) <= value <= s.bounds[1] * (1.0 + 1e-12)
    assert "oman_hill" in ordered


def test_order_with_one_fixed_parameter_tightens_its_partner():
    acc = OmanHill(beta1=50.0, beta2=100.0)
    low = _pack(Entrant("low", ExposureSource(), acc, fit=("beta1",), link="identity", fs=1.0))
    up = _pack(Entrant("up", ExposureSource(), acc, fit=("beta2",), link="identity", fs=1.0))
    assert not low.ordered and not up.ordered
    assert 10.0 ** low.hi[0] == pytest.approx(100.0)
    assert 10.0 ** up.lo[0] == pytest.approx(50.0)


def test_group_fit_enters_and_ends_in_the_declared_order():
    # A start with beta1 > beta2 enters the fit at beta1 = beta2.
    sessions = synthetic_sessions(4)
    acc = OmanHill(beta1=500.0, beta2=100.0)
    source = default_sources(sessions)["amplitude"]
    fit = ("b", "beta1", "beta2", "k")
    entrant = Entrant("swapped", source, acc, fit=fit, link="identity", fs=1.0)
    space = _pack(entrant)
    assert space.unpack(space.x0).theta["beta1"] == pytest.approx(100.0)
    design = Design(entrant, sessions)
    fit = fit_group(design, design.participant != "S00", n_starts=2, n_spread=3, max_nfev=20)
    assert fit.theta["beta1"] <= fit.theta["beta2"]


def test_grid_covers_the_end_of_the_session():
    session = coarse_sessions(1)[0]
    for fs in (10.0, 1.0):  # the step divides the length: one sample at the end, as before
        grid = session.time_grid(fs)
        assert grid.size == round(session.duration * fs) + 1 and grid[-1] == session.duration
    coarse = session.time_grid(1.0 / COARSE_STEP)
    assert coarse[-2] < session.duration <= coarse[-1]
    assert session.ratings.t[-1] == session.duration
    # A step with less than half of its samples takes the mean of the step before.
    fine = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    assert _step_means(fine, 4, 4).tolist() == [1.0, 1.0, 0.75, 0.75]
    assert _step_means(fine, 4, 3).tolist() == [1.0, 1.0, 0.75]


def test_coarse_input_is_the_mean_of_the_one_second_input():
    session = coarse_sessions(1)[0]
    source = FeatureSource(feature="aw", name="feature:aw")
    fine = source.signal(session, 1.0)
    coarse = source.signal(session, 1.0 / COARSE_STEP)
    assert coarse.size == session.time_grid(1.0 / COARSE_STEP).size
    assert coarse[10] == pytest.approx(fine[570:630].mean())
    assert coarse[0] == pytest.approx(fine[:30].mean())
    # The filters integrate with the trapezoidal rule, which keeps the time integral
    # (here over the first 5 h, away from the held input at the end of the session).
    assert trapezoid(coarse[:301], dx=COARSE_STEP) == pytest.approx(fine[:18000].sum(), rel=1e-3)
    # Beyond the end of the session the input is held.
    assert coarse[-1] == coarse[-2] == pytest.approx(fine[21570:].mean())
    with pytest.raises(ValueError, match="whole number of seconds"):
        source.signal(session, 1.0 / 2.5)


def test_coarse_grid_matches_the_one_second_grid():
    sessions = coarse_sessions()
    source = {"aw": FeatureSource(feature="aw", name="feature:aw")}
    fine = {e.name: e for e in structure_entrants(source, fs=1.0)}
    coarse = {e.name: e for e in structure_entrants(source, fs=1.0 / COARSE_STEP)}
    # Same parameters on both grids, including the rating at the end of each session.
    # oman_hill is left out: its fast time constant starts below the step and is raised.
    # The largest deviation is 0.9 % (oman_power, whose fast time constant equals the step).
    for name in ("power_time", "energy_dose", "leaky_dose", "hill_lag2", "oman_power"):
        a = Design(fine[f"{name}|aw"], sessions).raw()
        b = Design(coarse[f"{name}|aw"], sessions).raw()
        assert np.abs(a - b).max() < 0.015 * np.abs(a).max(), name


def test_fit_on_coarse_grid_agrees_with_the_one_second_grid():
    sessions = coarse_sessions()
    source = {"aw": FeatureSource(feature="aw", name="feature:aw")}
    rmse, tau = {}, {}
    for step in (1.0, COARSE_STEP):
        entrants = {e.name: e for e in structure_entrants(source, fs=1.0 / step)}
        res = run_protocols(
            entrants["leaky_dose|aw"], sessions, protocols=("lopo", "personal"), n_starts=2
        )
        rmse[step] = [res[p].scores["rmse"].mean() for p in ("lopo", "personal")]
        tau[step] = res["lopo"].fits["theta.tau"].to_numpy()
    assert np.allclose(tau[COARSE_STEP], LEAKY.tau, rtol=0.1)
    assert np.allclose(tau[COARSE_STEP], tau[1.0], rtol=0.02)
    # The scores agree within 0.2 % of the largest rating.
    scale = max(s.ratings.value.max() for s in sessions)
    assert np.allclose(rmse[COARSE_STEP], rmse[1.0], rtol=0.0, atol=0.002 * scale)


def test_fit_gain_closed_form():
    pred = np.array([1.0, 2.0, 3.0])
    assert fit_gain(pred, 2.0 * pred) == pytest.approx(2.0)
    assert 1.0 < fit_gain(pred, 2.0 * pred, prior_weight=5.0) < 2.0
    assert fit_gain(np.zeros(3), np.ones(3)) == 1.0


def test_auc():
    assert metrics.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert metrics.auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert np.isnan(metrics.auc([0, 0], [0.1, 0.2]))


def write_folder(root: Path, sessions: list[Session], dataset_id: str = "folder_demo") -> Path:
    """The sessions in the CSV layout of ``datasets/folder.py``."""
    (root / "motion").mkdir(parents=True)
    (root / "dataset.toml").write_text(
        f'id = "{dataset_id}"\ntitle = "Demo"\ncitation = "none"\nurl = ""\n'
        'licence = "CC0"\nrating_scale = "misc"\nstop_rating = 6\nsim_step = 2\n',
        encoding="utf-8",
    )
    ratings, exposure, meta = [], [], []
    for s in sessions:
        for t, v in zip(s.ratings.t, s.ratings.value, strict=True):
            ratings.append({"participant": s.participant, "session": s.session, "t": t, "value": v})
        for a, b in s.motion_on:
            exposure.append(
                {"participant": s.participant, "session": s.session, "start": a, "stop": b}
            )
        meta.append({"participant": s.participant, "session": s.session, "cue": "none"})
        pd.DataFrame({"t": s.motion.t, "ax": s.motion.acc[:, 0]}).to_csv(
            root / "motion" / f"{s.participant}__{s.session}.csv", index=False
        )
    pd.DataFrame(ratings).to_csv(root / "ratings.csv", index=False)
    pd.DataFrame(exposure).to_csv(root / "exposure.csv", index=False)
    pd.DataFrame(meta).to_csv(root / "sessions.csv", index=False)
    return root


def test_folder_dataset_roundtrip(tmp_path):
    sessions = synthetic_sessions(3)
    ds = FolderDataset(write_folder(tmp_path, sessions))
    loaded = ds.sessions
    assert ds.info.level == "motion" and ds.info.id == "folder_demo"
    assert ds.info.sim_step == 2
    assert len(loaded) == len(sessions)
    first = loaded[0]
    assert first.motion_on == sessions[0].motion_on
    assert first.condition == {"cue": "none"}
    assert first.stop_rating == 6
    assert np.allclose(first.motion.acc[:, 0], sessions[0].motion.acc[:, 0])
    assert np.allclose(first.ratings.value, sessions[0].ratings.value)


def test_folder_dataset_keeps_ids_as_text(tmp_path):
    """The motion file of participant 01 is 01__1.csv, so the id must keep its zero."""
    sessions = [
        replace(s, participant=s.participant.strip("S"), session=s.session.strip("A"))
        for s in synthetic_sessions(2)
    ]
    loaded = FolderDataset(write_folder(tmp_path, sessions)).sessions
    ids = [("00", "0"), ("00", "1"), ("01", "0"), ("01", "1")]
    assert [(s.participant, s.session) for s in loaded] == ids
    assert all(s.level == "motion" and s.condition == {"cue": "none"} for s in loaded)


def test_folder_dataset_names_motion_files_without_a_session(tmp_path):
    root = write_folder(tmp_path, synthetic_sessions(2))
    ratings = pd.read_csv(root / "ratings.csv")
    # A session without ratings is left out. It stays in sessions.csv, so its file is no error.
    rated = ratings[(ratings.participant != "S01") | (ratings.session != "A1")]
    rated.to_csv(root / "ratings.csv", index=False)
    assert len(FolderDataset(root).sessions) == 3
    (root / "motion" / "S01__A1.csv").rename(root / "motion" / "S1__A1.csv")
    with pytest.raises(ValueError, match=r"S1__A1\.csv"):
        next(FolderDataset(root).load())


def test_folder_dataset_leaves_out_a_session_without_motion(tmp_path):
    root = write_folder(tmp_path, synthetic_sessions(2))
    exposure = pd.read_csv(root / "exposure.csv")
    driven = exposure[(exposure.participant != "S01") | (exposure.session != "A1")]
    driven.to_csv(root / "exposure.csv", index=False)
    ids = [(s.participant, s.session) for s in FolderDataset(root).sessions]
    assert ids == [("S00", "A0"), ("S00", "A1"), ("S01", "A0")]


@pytest.mark.parametrize("ids", [("my_dataset", "my_dataset"), ("atdoms",)])
def test_run_rejects_a_folder_whose_id_is_taken(tmp_path, monkeypatch, ids):
    monkeypatch.setattr("msbench.dataset._EXTRA", {})
    folders = [
        str(write_folder(tmp_path / str(i), synthetic_sessions(3), dataset_id=name))
        for i, name in enumerate(ids)
    ]
    options = ["--only", "baseline_clock", "--protocols", "lopo", "--out", str(tmp_path / "out")]
    with pytest.raises(ValueError, match=ids[-1]):
        main(["run", "--folder", *folders, *options])


def test_run_without_an_installed_dataset_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("msbench.dataset._EXTRA", {})
    monkeypatch.setattr("msbench.dataset.entry_points", lambda group: [])
    with pytest.raises(SystemExit, match="no dataset"):
        main(["run", "--out", str(tmp_path)])


def test_number_of_workers_does_not_change_the_results(tmp_path, monkeypatch):
    """The dataset is a folder, because a worker process does not find it in its registry."""
    folder = str(write_folder(tmp_path / "data", synthetic_sessions(3)))
    files = {}
    for workers in ("1", "2"):
        monkeypatch.setattr("msbench.dataset._EXTRA", {})
        out = tmp_path / workers
        options = ["--only", "baseline", "--out", str(out), "--workers", workers]
        main(["run", "--folder", folder, *options])
        files[workers] = {p.name: p.read_bytes() for p in out.iterdir()}
    assert files["1"] == files["2"]
    record = json.loads(files["1"]["run_info.json"])["run"]
    assert record["parameters"]["datasets"] == ["folder_demo"]
    assert {"LEADERBOARD.md", "scores.csv", "forecast_scores.csv"} <= set(files["1"])


def test_rating_table_matches_design():
    sessions = synthetic_sessions(3)
    design = Design(structure_entrants(default_sources(sessions))[0], sessions)
    table = RatingTable.from_sessions(sessions)
    for name in ("row", "t", "obs", "participant", "session_participant"):
        assert np.array_equal(getattr(table, name), getattr(design, name))


def test_automl_features_describe_the_drive_up_to_each_rating():
    from msbench.automl import feature_table, leaky_integral

    sessions = synthetic_sessions(2)
    table = feature_table(sessions, default_sources(sessions), fs=1.0)
    assert len(table) == sum(s.ratings.n for s in sessions)
    t = np.concatenate([s.ratings.t - s.t0 for s in sessions])
    assert np.allclose(table["clock:integral"], t, atol=1e-6)
    # exposure lasts 900 s in every synthetic session
    assert np.allclose(table["exposure:integral"], np.minimum(t, 900.0), atol=1.0)
    assert {"amplitude:value", "amplitude:leaky60", "amplitude:leaky600"} <= set(table.columns)
    # the leaky integral of a constant input approaches input times tau
    assert leaky_integral(np.ones(20000), 1.0, 600.0)[-1] == pytest.approx(600.0, rel=1e-6)


def test_automl_features_ignore_the_input_at_the_time_of_the_rating():
    """A rating at the moment the motion stops must not see that it stopped."""
    from msbench.automl import feature_table

    s = synthetic_sessions(1)[0]
    stop = Session(
        dataset=s.dataset, participant=s.participant, session="stop",
        ratings=Ratings(t=np.array([600.0, 900.0, 960.0]), value=np.zeros(3), scale="misc"),
        motion_on=s.motion_on, duration=s.duration, motion=s.motion,
    )  # fmt: skip
    table = feature_table([stop], {"exposure": ExposureSource()}, fs=1.0)
    assert table["exposure:value"].tolist() == [1.0, 1.0, 0.0]  # motion stops at 900 s
    assert table["exposure:integral"].tolist() == pytest.approx([600.0, 900.0, 900.0])
    before = feature_table([stop], {"exposure": ExposureSource()}, fs=1.0)["exposure:leaky60"]
    assert before[1] > before[2]


def test_paired_columns_fold_identical_entrants_and_compare_to_the_reference():
    rng = np.random.default_rng(0)
    base = rng.uniform(1.0, 2.0, 12)
    rows = []
    for name, rmse in (
        ("baseline_clock", base),
        ("model_a", base - 0.3),
        ("model_a_twin", base - 0.3),
        ("model_b", base + 0.1),
    ):
        for i, v in enumerate(rmse):
            rows.append({"dataset": "d", "protocol": "lopo", "entrant": name,
                         "participant": f"P{i}", "rmse": v, "mae": v / 2, "r": 0.5})  # fmt: skip
    out = paired_columns(pd.DataFrame(rows), ["dataset", "protocol"], "rmse", ("rmse", "mae", "r"))
    out = out.set_index("entrant")
    assert out.loc["model_a_twin", "same_as"] == "model_a"
    assert out.loc["model_a", "same_as"] == ""
    assert out.loc["baseline_clock", "d_ref"] == pytest.approx(0.0)
    assert out.loc["model_a", "d_ref"] == pytest.approx(-0.3)
    assert out.loc["model_a", "d_ref_hi"] < 0.0
    assert out.loc["model_a", "d_best"] == pytest.approx(0.0)
    assert out.loc["model_b", "d_best_lo"] > 0.0


def test_paired_columns_with_an_undefined_correlation():
    # The correlation needs three ratings, so it is NaN for every entrant here.
    rows = [
        {"dataset": "d", "protocol": "lopo", "entrant": name, "participant": f"P{i}",
         "rmse": v, "mae": v, "r": np.nan}
        for name, v in (("baseline_clock", 1.0), ("twin", 1.0), ("other", 2.0))
        for i in range(3)
    ]  # fmt: skip
    out = paired_columns(pd.DataFrame(rows), ["dataset", "protocol"], "rmse", ("rmse", "mae", "r"))
    assert out.set_index("entrant")["same_as"].to_dict() == {
        "baseline_clock": "",
        "twin": "baseline_clock",
        "other": "",
    }


def leaderboard_rows(text: str) -> list[dict[str, str]]:
    """Rows of the table of a leaderboard by column name. Every row has all columns."""
    lines = [line for line in text.splitlines() if line.startswith("| ")]
    header, *rows = ([c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]] for line in lines)
    return [dict(zip(header, row, strict=True)) for row in rows]


def test_leaderboard_folds_identical_entrants(tmp_path):
    sessions = synthetic_sessions(4)
    entrants = [e for e in structure_entrants(default_sources(sessions)) if e.name in
                ("power_time|exposure", "leaky_dose|amplitude")]  # fmt: skip
    rows = []
    for e in entrants:
        res = run_protocols(e, sessions, protocols=("lopo",), n_starts=1)["lopo"]
        meta = {"protocol": "lopo", "dataset": "synthetic", "family": "structure"}
        rows.append(res.scores.assign(entrant=e.name, n_group_params=e.n_group_params, **meta))
        if e.name == "power_time|exposure":
            for name, family in (("baseline_clock", "baseline"), ("autogluon_tabular", "automl")):
                rows.append(res.scores.assign(protocol="lopo", dataset="synthetic", entrant=name,
                                              family=family, n_group_params=-1))  # fmt: skip
    scores = pd.concat(rows, ignore_index=True)
    by = ["dataset", "protocol", "entrant", "family", "n_group_params"]
    summary = summarise(scores, SCORE_COLUMNS, by).merge(
        paired_columns(scores, ["dataset", "protocol"], "rmse", ("rmse", "mae", "r")),
        on=["dataset", "protocol", "entrant"],
    )
    text = write_leaderboard({"summary": summary}, tmp_path / "LEADERBOARD.md")
    rows = leaderboard_rows(text)
    assert len(rows) == 2  # three identical entrants share one row
    assert r"`autogluon_tabular`<br>`baseline_clock`<br>`power_time\|exposure`" in text
    assert "Δ clock" in rows[0]
    assert rows[0]["top group"] == "yes"  # the best entrant is in its own top group


def test_entrants_with_fewer_participants_rank_behind_the_complete_ones(tmp_path):
    # The entrant with the lowest mean error covers 4 of the 10 participants.
    entrants = (("baseline_clock", 10, 2.0), ("complete", 10, 1.5), ("partial", 4, 1.0))
    scores = pd.DataFrame(
        {"entrant": name, "participant": f"P{i}", "rmse": rmse, "mae": rmse, "r": 0.5, "skill": 0.0}
        for name, n, rmse in entrants
        for i in range(n)
    ).assign(dataset="d", protocol="lopo", family="structure", n_group_params=1)
    by = ["dataset", "protocol", "entrant", "family", "n_group_params"]
    paired = paired_columns(scores, by[:2], "rmse", ("rmse", "mae"))
    # The best entrant is the complete one: 2.0 - 1.5 = 0.5 and 1.0 - 1.5 = -0.5.
    d_best = paired.set_index("entrant")["d_best"].to_dict()
    assert d_best == {"baseline_clock": 0.5, "complete": 0.0, "partial": -0.5}
    summary = summarise(scores, SCORE_COLUMNS, by).merge(paired, on=by[:3])
    rows = leaderboard_rows(write_leaderboard({"summary": summary}, tmp_path / "LEADERBOARD.md"))
    assert [r["entrant"] for r in rows] == ["`complete`", "`baseline_clock`", "`partial`"]
    assert [r["n"] for r in rows] == ["10", "10", "4"]
    numbers = key_numbers({"summary": summary}).loc[0]
    assert (numbers["best_lopo_entrant"], numbers["best_lopo"]) == ("complete", 1.5)
    assert numbers["model_gain"] == 0.25


def test_persistence_belongs_to_the_selected_forecast(tmp_path):
    # Entrants cover different sessions, so each has its own persistence. The best forecast error
    # and the best onset AUC come from two entrants, and the third covers fewer participants.
    forecast = pd.DataFrame(
        [
            ("few", 4, 0.2, 0.2, 0.5, 0.99, 0.99, 0.97),
            ("low_error", 10, 0.9, 0.5, 1.0, 0.70, 0.75, 0.80),
            ("high_auc", 10, 0.8, 0.9, 1.2, 0.85, 0.80, 0.60),
        ],
        columns=[
            *("entrant", "n_participants", "mae", "mae_anchored", "mae_persistence"),
            *("onset_auc", "onset_auc_anchored", "onset_auc_persistence"),
        ],
    ).assign(dataset="d", horizon=120.0, family="structure")
    clock = {"dataset": "d", "protocol": "lopo", "entrant": "baseline_clock", "family": "baseline"}
    summary = pd.DataFrame([clock | {"n_participants": 10, "rmse": 2.0}])
    numbers = key_numbers({"summary": summary, "forecast_summary": forecast}).loc[0]
    assert (numbers["forecast_mae_2min"], numbers["persistence_mae_2min"]) == (0.5, 1.0)
    assert numbers["forecast_gain_2min"] == 0.5
    assert (numbers["onset_auc_2min"], numbers["onset_auc_persistence_2min"]) == (0.85, 0.60)
    text = write_leaderboard({"forecast_summary": forecast}, tmp_path / "LEADERBOARD.md")
    rows = [(r["entrant"], r["n"]) for r in leaderboard_rows(text)]
    assert rows == [("`low_error`", "10"), ("`high_auc`", "10"), ("`few`", "4")]
    assert "Persistence: MAE 0.50 to 1.20, onset AUC 0.60 to 0.97 (entrants" in text


def test_key_numbers_leave_out_the_columns_without_a_reference(capsys):
    lopo = {"dataset": "d", "protocol": "lopo", "entrant": "model", "family": "structure"}
    lopo |= {"n_participants": 10, "rmse": 2.0}
    personal = lopo | {"protocol": "personal", "rmse": 1.5}
    numbers = key_numbers({"summary": pd.DataFrame([lopo, personal])}).loc[0]
    assert numbers.to_dict() == {
        "dataset": "d",
        "n_participants": 10,
        "best_lopo": 2.0,
        "best_lopo_entrant": "model",
        "best_personal": 1.5,
        "best_personal_entrant": "model",
        "personal_gain": 0.25,
    }
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and "baseline_clock" in lines[0]
    numbers = key_numbers({"summary": pd.DataFrame([personal])}).loc[0]
    assert list(numbers.index) == [
        *("dataset", "n_participants", "best_personal", "best_personal_entrant")
    ]


def test_report_of_forecast_scores_alone(tmp_path, capsys):
    row = {"dataset": "d", "horizon": 120.0, "entrant": "model", "n_participants": 10}
    columns = ("mae", "mae_anchored", "mae_persistence")
    columns += ("onset_auc_anchored", "onset_auc_persistence")
    forecast = pd.DataFrame([row | dict.fromkeys(columns, 0.5)])
    forecast.to_csv(tmp_path / "forecast_summary.csv", index=False)
    main(["report", "--results", str(tmp_path)])
    assert "horizon 2 min" in (tmp_path / "LEADERBOARD.md").read_text(encoding="utf-8")
    assert "key_numbers.csv" in capsys.readouterr().err


def test_autogluon_baseline_runs_under_the_protocols():
    pytest.importorskip("autogluon.tabular")
    from msbench.automl import run_autogluon

    res = run_autogluon(Synthetic(), protocols=("lopo", "personal"), workers=2)
    assert set(res) == {"lopo", "personal"}
    assert len(res["lopo"].scores) == 6
    assert np.isfinite(res["lopo"].scores["rmse"]).all()
    assert res["lopo"].scores["rmse"].mean() < 1.0


def test_fetch_repeats_a_failed_download(tmp_path):
    """The first answer of the server is an error, as it sometimes happens with Zenodo."""
    content, requests = b"t,value\n0,1\n", []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            body = b"" if len(requests) == 1 else content
            self.send_response(200 if body else 500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        data = Synthetic(tmp_path)
        url = f"http://127.0.0.1:{server.server_port}/a.csv"
        data.files = (RemoteFile("a.csv", url, hashlib.sha256(content).hexdigest()),)
        assert data.fetch()["a.csv"].read_bytes() == content
        server.shutdown()
    assert len(requests) == 2
