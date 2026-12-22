"""Route library tests that need only the core dependencies (no osmnx, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from msmodels.accumulators import LeakyDose

from msbench import routes
from msbench.routes.config import RouteConfig
from msbench.routes.dose import provoking_mask, stretches, trial_amplitudes
from msbench.routes.preview import Route, load_route, preview, time_to_next_provoking
from msbench.routes.profile import edge_limit_mps, heading_curvature, limit_speed

CFG = RouteConfig.load()


def _circle(radius: float, step: float = 1.0):
    s = np.arange(0.0, 2 * np.pi * radius, step)
    return np.column_stack([radius * np.cos(s / radius), radius * np.sin(s / radius)]), s


@pytest.mark.parametrize("radius", [30.0, 100.0, 500.0])
def test_circle_curvature(radius):
    xy, s = _circle(radius)
    _, kappa = heading_curvature(
        xy, s, CFG.profile["curvature_window_m"], CFG.profile["curvature_polyorder"]
    )
    inner = kappa[20:-20]
    assert np.allclose(inner, 1.0 / radius, rtol=0.02)


def test_clockwise_circle_is_negative():
    xy, s = _circle(80.0)
    xy[:, 1] *= -1
    _, kappa = heading_curvature(xy, s, 15.0, 2)
    assert np.all(kappa[20:-20] < 0)


def test_straight_line_has_no_curvature():
    s = np.arange(0.0, 500.0, 1.0)
    xy = np.column_stack([0.6 * s, 0.8 * s])
    _, kappa = heading_curvature(xy, s, 15.0, 2)
    assert np.max(np.abs(kappa)) < 1e-6


def test_speed_limits_hold():
    ds = 1.0
    n = 1500
    rng = np.random.default_rng(0)
    cap = np.full(n, 13.4)
    cap[300:320] = 3.0
    cap[900] = 0.0
    cap[1100:1200] = rng.uniform(2.0, 13.4, 100)
    v = limit_speed(cap, ds, CFG.profile["a_acc"], CFG.profile["a_brake"])
    assert np.all(v <= cap + 1e-9)
    assert v[0] == 0.0
    assert v[-1] == 0.0
    a = np.diff(v**2) / (2 * ds)
    assert a.max() <= CFG.profile["a_acc"] + 1e-9
    assert a.min() >= -CFG.profile["a_brake"] - 1e-9


def test_default_speed_limits():
    mph = 0.44704
    assert edge_limit_mps("primary", float("nan"), "Glasgow", CFG) == pytest.approx(30 * mph)
    assert edge_limit_mps("primary", float("nan"), "UCL", CFG) == pytest.approx(20 * mph)
    assert edge_limit_mps("motorway", float("nan"), "UCL", CFG) == pytest.approx(70 * mph)
    assert edge_limit_mps("primary", 13.0, "UCL", CFG) == 13.0


def _mask(parts: list[tuple[int, int]]) -> np.ndarray:
    rms = np.concatenate([np.full(d, v) for d, v in parts]).astype(float)
    p = CFG.provocation
    return provoking_mask(rms, 1.0, 0.7, p["merge_gap_s"], p["min_stretch_s"])


def test_gap_shorter_than_30_s_is_merged():
    mask = _mask([(50, 0), (100, 1), (20, 0), (100, 1), (50, 0)])
    assert stretches(mask, 1.0) == [(50.0, 270.0)]


def test_gap_of_30_s_or_more_is_kept():
    mask = _mask([(50, 0), (100, 1), (40, 0), (100, 1), (50, 0)])
    assert stretches(mask, 1.0) == [(50.0, 150.0), (190.0, 290.0)]


def test_short_stretch_is_dropped_and_long_is_kept():
    mask = _mask([(100, 0), (50, 1), (100, 0), (70, 1), (100, 0)])
    assert stretches(mask, 1.0) == [(250.0, 320.0)]


def test_short_stretch_survives_when_merged_into_a_long_one():
    mask = _mask([(100, 0), (40, 1), (10, 0), (40, 1), (100, 0)])
    assert stretches(mask, 1.0) == [(100.0, 190.0)]


def _route(duration=300.0, fs=10.0) -> Route:
    t = np.arange(0.0, duration, 1.0 / fs)
    frame = pd.DataFrame(
        {
            "s_m": t * 10,
            "t_s": t,
            "lat": 51.5,
            "lon": -0.1,
            "v_mps": 10.0,
            "kappa_1pm": 0.0,
            "ax": t,
            "ay": 2 * t,
            "rms_h": 0.0,
            "provoking": (t >= 120) & (t < 180),
            "misc_leaky": 0.0,
            "misc_conflict": 0.0,
        }
    )
    return Route("R", frame, fs)


def test_preview_length_and_content():
    route = _route()
    p = preview(route, 100.0, 40.0)
    assert list(p.columns) == ["t", "ax", "ay"]
    assert len(p) == 400
    assert p["t"].iloc[0] == 0.0
    assert p["t"].iloc[-1] == pytest.approx(39.9)
    assert p["ax"].iloc[0] == pytest.approx(100.0)
    assert p["ay"].iloc[-1] == pytest.approx(2 * 139.9)
    assert len(preview(route, 100.0)) == 400


def test_preview_is_cut_at_the_end_of_the_route():
    assert len(preview(_route(), 290.0, 40.0)) == 100
    assert len(preview(_route(), 400.0, 40.0)) == 0


def test_time_to_next_provoking():
    route = _route()
    assert time_to_next_provoking(route, 100.0) == pytest.approx(20.0)
    assert time_to_next_provoking(route, 150.0) == 0.0
    assert time_to_next_provoking(route, 200.0) == float("inf")


def test_load_route_roundtrip(tmp_path):
    f = _route().frame.copy()
    f["provoking"] = f["provoking"].astype(int)
    f.to_csv(tmp_path / "R9.csv", index=False)
    loaded = load_route(tmp_path / "R9.csv")
    assert loaded.id == "R9"
    assert loaded.fs == pytest.approx(10.0)
    assert loaded.frame["provoking"].dtype == bool
    assert len(preview(loaded, 10.0)) == 400
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_route(tmp_path / "bad.csv")


def _sine_route(amplitude=1.0, freq=0.2, duration=600.0, fs=10.0) -> pd.DataFrame:
    t = np.arange(0.0, duration, 1.0 / fs)
    return pd.DataFrame(
        {"t_s": t, "ax": np.zeros_like(t), "ay": amplitude * np.sin(2 * np.pi * freq * t)}
    )


def test_trial_amplitudes_of_a_sinusoid():
    frame = _sine_route(amplitude=1.5)
    rms = trial_amplitudes(frame, 120.0)
    assert rms.shape == (5,)
    assert np.allclose(rms, 1.5 / np.sqrt(2), rtol=0.03)
    amp = trial_amplitudes(frame, 120.0, amplitude=True)
    assert np.allclose(amp, 1.5, rtol=0.03)


def test_trial_amplitudes_ignore_constant_acceleration():
    frame = _sine_route(amplitude=0.0)
    frame["ay"] = 1.0
    assert trial_amplitudes(frame).max() < 0.05


def test_trial_amplitudes_partial_window():
    assert len(trial_amplitudes(_sine_route(duration=300.0), 120.0)) == 3  # 60 s left: kept
    assert len(trial_amplitudes(_sine_route(duration=290.0), 120.0)) == 2  # 50 s left: dropped


def test_trial_amplitudes_accept_a_route():
    assert trial_amplitudes(_route(), 60.0).shape == (5,)


def test_config_override(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text("[provocation]\ntheta = 1.0\n")
    cfg = RouteConfig.load(f)
    assert cfg.provocation["theta"] == 1.0
    assert cfg.provocation["rms_window_s"] == 60.0
    assert CFG.with_theta(0.5).provocation["theta"] == 0.5
    f.write_text("[nonsense]\na = 1\n")
    with pytest.raises(KeyError):
        RouteConfig.load(f)


def test_config_override_of_a_nested_table_keeps_the_other_keys(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text("[stops.dwell_s]\nstop = 5.0\n[speed_limits_mph]\nbusway = 20.0\n")
    cfg = RouteConfig.load(f)
    assert cfg.stops["dwell_s"] == {"stop": 5.0, "traffic_signals": 10.0}
    assert cfg.speed_limits_mph["busway"] == 20.0
    assert cfg.speed_limits_mph["primary"] == 30.0


@pytest.mark.parametrize("text", ["[stops]\nsede = 1\n", "[validation.synthetic]\nnoise = 1\n"])
def test_config_rejects_an_unknown_key(tmp_path, text):
    f = tmp_path / "c.toml"
    f.write_text(text)
    with pytest.raises(KeyError, match="unknown keys"):
        RouteConfig.load(f)


def test_leaky_gain_matches_the_steady_state_of_a_sinusoid():
    d = CFG.dose
    fs = 10.0
    t = np.arange(0.0, 6 * d["leaky_tau_s"], 1.0 / fs)
    dose = LeakyDose(gain=d["leaky_gain"], tau=d["leaky_tau_s"])
    misc = dose.run(np.abs(np.sin(2 * np.pi * 0.2 * t)), fs)[0]
    assert misc[-int(100 * fs) :].mean() == pytest.approx((1 + 70.8) ** 0.4, rel=0.02)


def test_missing_extras_message(monkeypatch):
    def fail(name):
        raise ImportError(name)

    monkeypatch.setattr(routes.importlib, "import_module", fail)
    with pytest.raises(SystemExit, match=r"motion-sickness-benchmark\[routes\]"):
        routes.require_extras()
