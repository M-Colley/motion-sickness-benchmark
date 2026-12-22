"""Tests of the dataset plug-ins.

Each test that reads raw files skips when they are not in the local cache, so
the suite stays offline-safe.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.io import savemat

from msbench.datasets.agulhas_winter2022 import (
    BURST_S,
    WARMUP_S,
    AgulhasWinter2022,
    last_of_bursts,
    tag_columns,
)
from msbench.datasets.atdoms import ATDOMS
from msbench.datasets.hold_me_tight import HoldMeTight
from msbench.datasets.ludicrous_speed import LudicrousSpeed
from msbench.datasets.reuten_cues import ReutenCues

SCALE_RANGE = {"misc": (0.0, 10.0), "fms": (0.0, 20.0), "illness_rating": (0.0, 3.0)}


def _load(cls):
    ds = cls()
    if not all((ds.root / f.name).exists() for f in ds.files):
        pytest.skip(f"{cls.info.id} files are not cached")
    return ds


def _check_common(ds, n_participants, n_sessions, n_ratings):
    sessions = ds.sessions
    assert len(ds.participants()) == n_participants
    assert len(sessions) == n_sessions
    assert sum(s.ratings.n for s in sessions) == n_ratings
    lo, hi = SCALE_RANGE[ds.info.rating_scale]
    for s in sessions:
        assert s.level == ds.info.level
        assert s.ratings.scale == ds.info.rating_scale
        assert np.all(np.diff(s.ratings.t) > 0), s.key
        assert s.ratings.t[-1] <= s.duration + 1e-9, s.key
        assert lo <= s.ratings.value.min() and s.ratings.value.max() <= hi, s.key
    assert len({s.key for s in sessions}) == len(sessions)


def test_atdoms_motion_starts_and_stops_at_a_rating(tmp_path, monkeypatch):
    """The labels of a complete session give 60, 10, 30 and 5 min of motion and rest in turn."""
    complete = {
        "Initial": (-30.0, -30.0),
        "Phase1": (0.0, 3600.0),
        "Rest1": (3630.0, 4200.0),
        "Phase2": (4230.0, 6000.0),
        "Rest2": (6030.0, 6300.0),
    }
    stopped = {"Initial": (-30.0, -30.0), "Phase1": (0.0, 1620.0)}

    def ratings(spans, phase):
        time = np.arange(spans[phase][0], spans[phase][1] + 1.0, 30.0) if phase in spans else []
        return {"misc": {"time": time, "score": np.zeros(len(time))}}

    person = {"Age": 30.0, "MSSQ": {"Score": 50.0}}
    for name, spans in (("C1", complete), ("C2", stopped)):
        person[name] = {phase: ratings(spans, phase) for phase in complete}
    path = tmp_path / "ATDOMS.mat"
    savemat(path, {"ATDOMS": {"P_01": person}})
    monkeypatch.setattr(ATDOMS, "fetch", lambda self: {path.name: path})
    first, second = ATDOMS().sessions
    assert first.motion_on == ((0.0, 3600.0), (4200.0, 6000.0))
    assert first.duration - first.motion_on[-1][1] == 300.0
    assert second.motion_on == ((0.0, 1620.0),)


def test_reuten_cues():
    ds = _load(ReutenCues)
    _check_common(ds, 24, 96, 1027)
    sessions = ds.sessions
    assert {s.session for s in sessions} == {"AA", "AC", "VA", "VC"}
    for s in sessions:
        assert s.ratings.t[0] == 0.0
        assert np.allclose(np.diff(s.ratings.t), 60.0)
        assert s.motion_on == ((0.0, s.duration),)
        assert s.condition["order"] in (1, 2, 3, 4)
    # every participant did each order number once
    for p in ds.participants():
        orders = sorted(s.condition["order"] for s in sessions if s.participant == p)
        assert orders == [1, 2, 3, 4]
    anticipatory = {s.session for s in sessions if s.condition["cue_timing"] == "anticipatory"}
    assert anticipatory == {"AA", "VA"}


def test_ludicrous_speed():
    ds = _load(LudicrousSpeed)
    _check_common(ds, 17, 51, 2421)
    sessions = ds.sessions
    assert {s.session for s in sessions} == {"gain", "attenuation", "matched"}
    ax = np.concatenate([s.motion.acc[:, 0] for s in sessions])
    assert np.isfinite(ax).all()
    assert np.percentile(np.abs(ax), 99) < 6.0
    for s in sessions:
        assert not s.motion.acc[:, 1:].any()  # no lateral or vertical acceleration
        assert not s.motion.gyro.any()
        assert len(s.motion_on) == 4
        assert all(a < b for a, b in s.motion_on)
        assert all(b <= c for (_, b), (c, _) in zip(s.motion_on, s.motion_on[1:], strict=False))
        assert np.allclose(s.ratings.t % 30.0, 0.0)
        assert set(s.covariates) == {"age", "mssq", "gender"}
        assert 0.0 <= s.outcomes["task_correct"] <= 1.0
    # mean MISC is highest for attenuation, as reported in the paper
    mean = {
        c: np.mean([s.ratings.value.mean() for s in sessions if s.session == c])
        for c in ("gain", "attenuation", "matched")
    }
    assert mean["attenuation"] == max(mean.values())


def test_hold_me_tight():
    ds = _load(HoldMeTight)
    _check_common(ds, 30, 60, 1141)
    sessions = ds.sessions
    assert {s.session for s in sessions} == {"control", "intervention"}
    assert sum(not s.condition["complete"] for s in sessions) == 11
    allowed = {f"{site}_acc_rms_{a}" for site in ("torso", "head") for a in "xyz"} | {
        "acc_rms_xy",
        "head_acc_rms_xy",
        "msdv",
        "aw_rms",
    }
    for s in sessions:
        assert set(s.features) <= allowed
        assert s.features, s.key
        assert s.ratings.t[0] == 0.0
        for f in s.features.values():
            assert np.all(np.diff(f.t) > 0)
            assert np.isfinite(f.value).all()
            assert f.t[-1] <= s.duration
            assert f.name
    msdv = [s.features["msdv"] for s in sessions if "msdv" in s.features]
    assert len(msdv) == 59
    for f in msdv:
        assert np.all(np.diff(f.value) >= 0)  # cumulative dose
    for s in sessions:
        if {"acc_rms_xy", "torso_acc_rms_x", "torso_acc_rms_y"} <= set(s.features):
            f = s.features["acc_rms_xy"]
            x = s.features["torso_acc_rms_x"].sample(f.t)
            y = s.features["torso_acc_rms_y"].sample(f.t)
            assert np.allclose(f.value, np.hypot(x, y))


def test_agulhas_tag_rule():
    tags = tag_columns()
    assert sorted(tags) == list(range(1, 97))
    assert len(set(tags.values())) == 96
    assert tags[1] == "NFC_D10_001"  # Monkey Island
    assert tags[2] == "SVRG_D09_001"  # Bridge
    assert tags[26] == "SVRG_D07_003"  # Deck 7 Setup
    assert tags[64] == "NFC_D04_001"  # Passenger Dining Saloon
    assert tags[73] == "NFC_D04_010"  # Business Centre - Tag 2
    assert tags[75] == "SVRG_D04_004"  # Chain Locker Room
    assert tags[96] == "SVRG_D01_015"  # Shaftline - Port


def test_agulhas_last_of_bursts():
    t = np.array([0.0, 10.0, 30.0, 200.0, 259.0, 500.0])
    assert last_of_bursts(t, gap=60.0).tolist() == [False, False, True, False, True, True]
    assert last_of_bursts(np.array([5.0])).tolist() == [True]
    assert last_of_bursts(np.array([])).size == 0


def test_agulhas_winter2022():
    ds = _load(AgulhasWinter2022)
    _check_common(ds, 16, 138, 528)
    sessions = ds.sessions
    values = np.concatenate([s.ratings.value for s in sessions])
    assert np.bincount(values.astype(int)).tolist() == [422, 87, 14, 5]
    assert sum(s.outcomes["vomited"] for s in sessions) == 6
    # The simulation step is a fifth of the usual interval of the input.
    intervals = np.concatenate([np.diff(f.t) for s in sessions for f in s.features.values()])
    assert np.median(intervals) == 5 * ds.info.sim_step == 300.0
    in_port = [s.key for s in sessions if not s.motion_on]
    assert in_port == ["agulhas_winter2022/P08/2022-07-11"]
    for s in sessions:
        assert "2022-07-11" <= s.session <= "2022-07-30"
        assert s.condition["date"] == s.session
        assert s.ratings.n >= 2
        assert np.all(np.diff(s.ratings.t) >= BURST_S)
        assert s.ratings.t[0] >= 0.0 and s.duration <= 86400.0
        assert s.t0 == -WARMUP_S
        assert len(s.motion_on) <= 1
        for start, stop in s.motion_on:
            assert s.t0 <= start < stop <= s.duration
        assert set(s.features) == {"aw_z_rms", "aw_z_rms_ship"}
        own, ship = s.features["aw_z_rms"], s.features["aw_z_rms_ship"]
        for f in (own, ship):
            assert f.kind == "intensity" and f.unit == "m/s^2"
            assert np.all(np.diff(f.t) > 0)
            assert f.t[0] >= s.t0 and f.t[-1] <= s.duration
            assert np.isfinite(f.value).all() and f.value.min() > 0.0
        assert np.array_equal(own.t, ship.t)
        # weighted r.m.s. vertical acceleration of a ship in m/s^2
        assert ship.value.max() < 0.7 and own.value.max() < 1.7
        share = s.condition["location_share"]
        assert 0.0 <= share <= 1.0
        if share == 0.0:
            assert np.array_equal(own.value, ship.value)
        assert set(s.covariates) == {"age", "sex", "sick_on_ships", "medication_before_voyage"}
    # participants 42 and 86 have no location file, participant 38 is absent from the diary
    for s in sessions:
        if s.participant in ("P42", "P86"):
            assert s.condition["location_share"] == 0.0
        missing = s.covariates["age"] is None
        assert missing == (s.participant == "P38")
    # the open sea is rougher than the ice: 13 July against 20 July
    level = {
        date: np.median(
            [s.features["aw_z_rms_ship"].value.mean() for s in sessions if s.session == date]
        )
        for date in ("2022-07-13", "2022-07-20")
    }
    assert level["2022-07-13"] > 10.0 * level["2022-07-20"]
