"""Benchmark core on synthetic data: plug-in registration, fitting, protocols, folder format."""

from collections.abc import Iterator

import msmodels as ms
import numpy as np
import pandas as pd
import pytest
from msmodels.accumulators import OmanPower

import msbench
from msbench import metrics
from msbench.datasets.folder import FolderDataset
from msbench.entrants import ExposureSource, default_sources, structure_entrants
from msbench.fitting import Design, fit_gain, fit_group, spread_points
from msbench.protocols import run_protocols
from msbench.schema import DatasetInfo, Ratings, Session

TRUE = OmanPower(k1=30.0, k2=1.0, tau1=60.0, tau2=500.0, p=0.4)
FS = 10.0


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


def test_registered_dataset_is_discoverable():
    assert "synthetic" in msbench.available_datasets()
    assert "atdoms" in msbench.available_datasets()
    ds = msbench.get_dataset("synthetic")
    assert len(ds.sessions) == 12
    assert ds.participants()[0] == "S00"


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


def test_forecast_pairs_stay_inside_one_phase():
    sessions = synthetic_sessions(4)
    entrant = structure_entrants(default_sources(sessions))[-1]
    res = run_protocols(entrant, sessions, protocols=("forecast",), n_starts=1)["forecast"]
    pairs = res.predictions
    assert set(pairs["horizon"]) == {120.0, 300.0, 600.0}
    # The motion stops at 900 s: no pair may start before and end after it.
    assert not ((pairs["t_now"] < 900.0) & (pairs["t_now"] + pairs["horizon"] >= 900.0)).any()
    assert {"mae", "mae_anchored", "mae_persistence", "onset_auc"} <= set(res.scores.columns)


def test_vertical_only_model_is_not_applicable_to_horizontal_motion():
    sessions = synthetic_sessions(4)
    from msbench.entrants import published_entrants

    iso = next(e for e in published_entrants() if e.name == "iso2631_msdv_z")
    assert run_protocols(iso, sessions) == {}


def test_fit_gain_closed_form():
    pred = np.array([1.0, 2.0, 3.0])
    assert fit_gain(pred, 2.0 * pred) == pytest.approx(2.0)
    assert 1.0 < fit_gain(pred, 2.0 * pred, prior_weight=5.0) < 2.0
    assert fit_gain(np.zeros(3), np.ones(3)) == 1.0


def test_auc():
    assert metrics.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert metrics.auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert np.isnan(metrics.auc([0, 0], [0.1, 0.2]))


def test_folder_dataset_roundtrip(tmp_path):
    sessions = synthetic_sessions(3)
    (tmp_path / "motion").mkdir()
    (tmp_path / "dataset.toml").write_text(
        'id = "folder_demo"\ntitle = "Demo"\ncitation = "none"\nurl = ""\n'
        'licence = "CC0"\nrating_scale = "misc"\nstop_rating = 6\n',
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
            tmp_path / "motion" / f"{s.participant}__{s.session}.csv", index=False
        )
    pd.DataFrame(ratings).to_csv(tmp_path / "ratings.csv", index=False)
    pd.DataFrame(exposure).to_csv(tmp_path / "exposure.csv", index=False)
    pd.DataFrame(meta).to_csv(tmp_path / "sessions.csv", index=False)

    ds = FolderDataset(tmp_path)
    loaded = ds.sessions
    assert ds.info.level == "motion" and ds.info.id == "folder_demo"
    assert len(loaded) == len(sessions)
    first = loaded[0]
    assert first.motion_on == sessions[0].motion_on
    assert first.condition == {"cue": "none"}
    assert first.stop_rating == 6
    assert np.allclose(first.motion.acc[:, 0], sessions[0].motion.acc[:, 0])
    assert np.allclose(first.ratings.value, sessions[0].ratings.value)
