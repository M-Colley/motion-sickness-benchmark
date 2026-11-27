"""Tests of the reuten_cues, ludicrous_speed and hold_me_tight plug-ins.

Each test skips when the raw files are not in the local cache, so the suite
stays offline-safe.
"""

from __future__ import annotations

import numpy as np
import pytest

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
