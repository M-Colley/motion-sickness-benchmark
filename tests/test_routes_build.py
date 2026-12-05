"""Route build and validation on a synthetic network. They skip without the routes extra."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

for _module in ("osmnx", "geopandas", "shapely", "pyproj", "matplotlib", "yaml"):
    pytest.importorskip(_module)

import geopandas as gpd  # noqa: E402
import yaml  # noqa: E402

from msbench.cli import main  # noqa: E402
from msbench.datasets.folder import FolderDataset  # noqa: E402
from msbench.routes import report  # noqa: E402
from msbench.routes.build import build_route  # noqa: E402
from msbench.routes.config import RouteConfig  # noqa: E402
from msbench.routes.dose import trial_amplitudes  # noqa: E402
from msbench.routes.osm import load_graph, parse_maxspeed, snap_waypoint  # noqa: E402
from msbench.routes.preview import load_route  # noqa: E402
from msbench.routes.validate import (  # noqa: E402
    map_match,
    synthetic_drive,
    validate_drive,
    write_validation,
)

MINI = Path(__file__).parent / "data" / "mini.osm"
CFG = RouteConfig.load()
LAT0, LON0 = 51.5247, -0.1338
M_LAT = 111_320.0
M_LON = M_LAT * math.cos(math.radians(LAT0))


def _wp(name, x, y=0.0, **extra):
    return {"name": name, "lat": LAT0 + y / M_LAT, "lon": LON0 + x / M_LON, **extra}


CANDIDATE = {
    "id": "T1",
    "site": "UCL",
    "name": "Synthetic test route",
    "purpose": "test",
    "status": "test",
    "waypoints": [_wp("start", 0), _wp("mid", 3000), _wp("end", 4500)],
}


@pytest.fixture(scope="module")
def graph():
    return load_graph(CANDIDATE["waypoints"], CFG, MINI)


@pytest.fixture(scope="module")
def result(graph):
    return build_route(CANDIDATE, CFG, graph=graph)


def _expected_length() -> float:
    x = np.linspace(1500, 3000, 200001)
    y = 15 * np.sin(2 * np.pi * (x - 1500) / 120)
    return 1500 + np.hypot(np.diff(x), np.diff(y)).sum() + 1500


def test_parse_maxspeed():
    assert parse_maxspeed("20 mph") == pytest.approx(8.9408)
    assert parse_maxspeed("50") == pytest.approx(50 / 3.6)
    assert parse_maxspeed(["30 mph", "20 mph"]) == pytest.approx(8.9408)
    assert math.isnan(parse_maxspeed("national"))
    assert math.isnan(parse_maxspeed(None))


def test_route_geometry(result):
    frame = result.frame
    assert frame["s_m"].iloc[-1] == pytest.approx(_expected_length(), rel=0.01)
    assert frame["v_mps"].iloc[0] == 0.0
    assert frame["v_mps"].iloc[-1] < 0.5  # the last sample is within 0.1 s of the end
    assert frame["lat"].between(51.52, 51.53).all()


def test_lateral_speed_cap_holds(result):
    ay = result.frame["ay"].abs()
    assert ay.max() <= CFG.profile["a_lat_max"] * 1.01
    assert ay.max() > 0.9 * CFG.profile["a_lat_max"]  # the slalom reaches the cap


def test_longitudinal_limits_hold(result):
    ax = result.frame["ax"]
    assert ax.max() <= CFG.profile["a_acc"] * 1.01
    assert ax.min() >= -CFG.profile["a_brake"] * 1.01


def test_speed_limits_and_stops(result):
    frame = result.frame
    assert frame["v_mps"].max() == pytest.approx(30 * 0.44704, rel=1e-3)
    tail = frame[frame["s_m"] > 4000]
    assert tail["v_mps"].max() <= 20 * 0.44704 * 1.001  # untagged road, UCL default
    assert [round(s, -2) for s, _ in result.profile.stops] == [700.0, 3800.0]
    standing = (frame["v_mps"] == 0.0).sum() / CFG.profile["fs_hz"]
    assert standing == pytest.approx(10.0 + 3.0, abs=0.5)


def test_provoking_stretch_is_the_slalom(result):
    frame = result.frame
    prov = frame[frame["provoking"]]
    assert result.summary["n_prov_stretches"] == 1
    assert result.summary["alternations"] == 2
    # the centred 60 s window starts the flag up to 30 s (400 m) before the slalom
    assert prov["s_m"].min() > 1100
    assert prov["s_m"].max() < 3500
    assert not frame.loc[frame["s_m"] < 800, "provoking"].any()
    assert 0.3 < result.summary["share_provoking"] < 0.7
    assert result.summary["n_reversals"] == 0


def test_predicted_misc_is_finite_and_grows(result):
    for col in ("misc_leaky", "misc_conflict"):
        x = result.frame[col].to_numpy()
        assert np.isfinite(x).all()
        assert x.max() > 0.1


def test_bearing_picks_the_carriageway(graph):
    east = snap_waypoint(graph, _wp("e", 3350, bearing="90,30"), CFG)
    west = snap_waypoint(graph, _wp("w", 3350, bearing="270,30"), CFG)
    assert graph.nodes[east]["x"] > graph.nodes[west]["x"]


def test_cli_build_end_to_end(tmp_path):
    routes_dir, out = tmp_path / "candidates", tmp_path / "out"
    routes_dir.mkdir()
    (routes_dir / "ucl_T1.yaml").write_text(yaml.safe_dump(CANDIDATE), encoding="utf-8")
    argv = ["routes", "build", "--routes", str(routes_dir), "--out", str(out)]
    main([*argv, "--offline-graph", str(MINI)])
    for name in ("T1.csv", "T1.geojson", "T1.pdf"):
        assert (out / "ucl" / name).exists()
    summary = pd.read_csv(out / "summary.csv")
    expected = {"duration_min", "length_km", "share_provoking", "alternations", "rms_mean"}
    assert expected <= set(summary.columns)
    assert "ODbL" in (out / "LICENSE-ODbL.txt").read_text(encoding="utf-8")
    info = (out / "run_info.json").read_text(encoding="utf-8")
    assert '"theta": 0.7' in info
    assert "git_commit" in info

    pdf = (out / "ucl" / "T1.pdf").read_bytes()
    assert pdf.startswith(b"%PDF")
    assert b"/Type3" not in pdf
    geo = gpd.read_file(out / "ucl" / "T1.geojson")
    assert list(geo["kind"]) == ["route", "provoking"]
    assert geo.geometry.iloc[0].geom_type == "LineString"
    assert geo.geometry.iloc[1].geom_type == "MultiLineString"

    route = load_route(out / "ucl" / "T1.csv")
    assert route.fs == pytest.approx(10.0)
    amps = trial_amplitudes(route)
    assert amps.max() > 0.7 > amps.min()


def test_synthetic_drive_validates(tmp_path, result):
    out = tmp_path / "routes" / "ucl"
    report.write_csv(result.frame, out / "T1.csv", CFG)
    route = load_route(out / "T1.csv")
    drive = synthetic_drive(route, tmp_path / "drive", CFG, seed=1)

    session = next(iter(FolderDataset(drive).load()))
    assert session.motion is not None
    assert session.motion.fs == pytest.approx(50.0)

    val = validate_drive(route, drive, None, None, CFG)
    assert val.r > 0.9
    assert val.rmse < 0.5
    assert val.offroute_share < 0.05
    md, pdf = write_validation(val, tmp_path / "validation", CFG)
    assert "Pearson r" in md.read_text(encoding="utf-8")
    assert pdf.exists()

    argv = ["routes", "validate", "--route", "T1", "--drive", str(drive)]
    main([*argv, "--routes-dir", str(tmp_path / "routes")])
    assert (tmp_path / "routes" / "validation" / "T1.md").exists()


def test_road_statistics_in_summary(result):
    s = result.summary
    assert "Slalom Lane" in s["main_roads"]
    assert s["km_residential"] == pytest.approx(1.5, rel=0.01)
    assert s["km_motorway"] == 0.0


def test_stop_mode_none_removes_stops(graph, tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('[stops]\nmode = "none"\n')
    res = build_route(CANDIDATE, RouteConfig.load(f), graph=graph)
    assert res.profile.stops == []
    assert res.summary["duration_min"] < 8.0


def test_map_matching_on_a_route_that_doubles_back():
    # 500 m out and 500 m back on the same road, with a stop on the way out. A stationary fix
    # is as near to the return leg, 100 m further along the route, as to the outbound leg.
    x = np.concatenate([np.arange(0.0, 500.0, 1.0), np.arange(500.0, -1.0, -1.0)])
    route_xy = np.column_stack([x, np.zeros_like(x)])
    route_s = np.arange(len(x), dtype=float)
    true_s = np.concatenate(
        [np.arange(0.0, 450.0, 10.0), np.full(10, 450.0), np.arange(460.0, 1001.0, 10.0)]
    )
    speed = np.full(len(true_s), 10.0)
    speed[45:55] = 0.1
    heading = np.where(true_s < 500.0, 90.0, 270.0)
    rng = np.random.default_rng(0)
    xy = np.column_stack([np.interp(true_s, route_s, x), np.zeros(len(true_s))])
    xy += rng.normal(0, 2.0, xy.shape)
    t = np.arange(len(xy), dtype=float)
    s, _ = map_match(xy, t, speed, heading, route_s, route_xy, CFG)
    assert np.all(np.diff(s) >= 0)
    assert np.max(np.abs(s - true_s)) < 12.0
