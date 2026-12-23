"""Route build and validation on a synthetic network. They skip without the routes extra."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

for _module in ("osmnx", "geopandas", "shapely", "pyproj", "matplotlib", "yaml"):
    pytest.importorskip(_module)

import geopandas as gpd  # noqa: E402
import osmnx as ox  # noqa: E402
import yaml  # noqa: E402

from msbench.cli import main  # noqa: E402
from msbench.datasets.folder import FolderDataset  # noqa: E402
from msbench.routes import report  # noqa: E402
from msbench.routes.build import build_route  # noqa: E402
from msbench.routes.config import RouteConfig  # noqa: E402
from msbench.routes.dose import trial_amplitudes  # noqa: E402
from msbench.routes.osm import load_graph, parse_maxspeed, path_from_nodes, snap_waypoint  # noqa: E402
from msbench.routes.preview import load_route  # noqa: E402
from msbench.routes.profile import (  # noqa: E402
    PathData,
    build_profile,
    heading_curvature,
    resample_line,
)
from msbench.routes.validate import (  # noqa: E402
    map_match,
    pick_session,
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


def _write_osm(path: Path, nodes: dict, ways: list) -> Path:
    """OSM XML from ``nodes`` {id: (x_m, y_m, tags)} and ``ways`` [(node ids, tags)]."""

    def tags(items):
        return "".join(f'<tag k="{k}" v="{v}"/>' for k, v in items.items())

    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6" generator="test">']
    for nid, (x, y, node_tags) in nodes.items():
        lat, lon = LAT0 + y / M_LAT, LON0 + x / M_LON
        out.append(f'<node id="{nid}" lat="{lat:.7f}" lon="{lon:.7f}">{tags(node_tags)}</node>')
    for wid, (ids, way_tags) in enumerate(ways, 1):
        refs = "".join(f'<nd ref="{i}"/>' for i in ids)
        out.append(f'<way id="{wid}">{refs}{tags(way_tags)}</way>')
    path.write_text("\n".join([*out, "</osm>"]), encoding="utf-8")
    return path


def test_controls_of_the_opposite_direction_are_dropped(tmp_path):
    road = {
        1: (0, 0, {}),
        2: (100, 0, {"highway": "traffic_signals", "traffic_signals:direction": "forward"}),
        3: (200, 0, {"highway": "stop", "direction": "backward"}),
        4: (300, 0, {"highway": "give_way", "direction": "backward"}),
        5: (400, 0, {"highway": "traffic_signals", "traffic_signals:direction": "both"}),
        6: (500, 0, {}),
    }
    ids = list(road)
    wps = [_wp("a", 0), _wp("b", 500)]
    two_way = _write_osm(tmp_path / "two.osm", road, [(ids, {"highway": "residential"})])
    graph = load_graph(wps, CFG, two_way)
    east = path_from_nodes(graph, ids)  # in the direction of the way
    assert east.node_tag[1:5] == ["traffic_signals", None, None, "traffic_signals"]
    assert east.n_opposite_control == 2
    west = path_from_nodes(graph, ids[::-1])
    assert west.node_tag[1:5] == ["traffic_signals", "give_way", "stop", None]
    assert west.n_opposite_control == 1
    res = build_route({**CANDIDATE, "waypoints": wps}, CFG, graph=graph)
    assert list(res.summary)[-1] == "n_opposite_control"
    assert res.summary["n_opposite_control"] == 2
    assert res.summary["n_stops"] == 2

    one_way = _write_osm(
        tmp_path / "one.osm",
        road,
        [(ids, {"highway": "residential", "oneway": "yes"}), ([6, 1], {"highway": "residential"})],
    )
    path = path_from_nodes(load_graph(wps, CFG, one_way), ids)
    assert path.n_opposite_control == 0


@pytest.mark.parametrize(
    "tags",
    [
        {"highway": "footway"},
        {"highway": "service"},
        {"highway": "residential", "access": "private"},
        {"highway": "residential", "motor_vehicle": "no"},
        {"highway": "residential", "motorcar": "no"},
        {"highway": "residential", "area": "yes"},
        {"highway": "unclassified", "service": "driveway"},
        {"building": "yes"},
    ],
)
def test_offline_xml_keeps_only_drivable_ways(tmp_path, tags):
    nodes = {1: (0, 0, {}), 2: (200, 150, {}), 3: (400, 0, {})}
    ways = [([1, 2, 3], {"highway": "residential"}), ([1, 3], tags)]  # the second is shorter
    graph = load_graph([], CFG, _write_osm(tmp_path / "m.osm", nodes, ways))
    assert not graph.has_edge(1, 3)
    assert graph.has_edge(1, 2)


def test_simplified_graph_is_rejected(tmp_path):
    f = tmp_path / "simple.graphml"
    ox.save_graphml(ox.graph_from_xml(MINI, simplify=True), f)
    with pytest.raises(ValueError, match="simplified"):
        load_graph(CANDIDATE["waypoints"], CFG, f)


@pytest.mark.parametrize("position", [1.4, 398.7])
def test_stop_next_to_an_end_of_the_route_is_ignored(position):
    node_s = np.array(sorted([0.0, position, 100.0, 400.0]))
    path = PathData(
        xy=np.array([[0.0, 0.0], [400.0, 0.0]]),
        edge_s=np.array([0.0, 400.0]),
        edge_highway=["residential"],
        edge_name=[""],
        edge_maxspeed_mps=np.array([np.nan]),
        node_s=node_s,
        node_tag=[None if s in (0.0, 400.0) else "traffic_signals" for s in node_s],
    )
    cfg = RouteConfig.load()
    cfg.profile["fs_hz"] = 1.0  # keeps the arrays small if the drive time has no bound
    prof = build_profile(path, "Glasgow", cfg)
    assert [s for s, _ in prof.stops] == [100.0]
    assert prof.frame["t_s"].iloc[-1] < 120.0


def _curvature(line: np.ndarray, bends: bool):
    pc = CFG.profile
    xy, s = resample_line(line, pc["step_m"])
    turns = (line, pc["bend_min_turn_deg"], pc["bend_max_turn_deg"]) if bends else None
    window, order = pc["curvature_window_m"], pc["curvature_polyorder"]
    return s, heading_curvature(xy, s, window, order, turns)[1]


def test_curvature_of_a_bend_with_distant_vertices():
    radius, spacing = 100.0, 30.0
    phi = np.arange(12) * 2 * np.arcsin(spacing / (2 * radius))  # chords of 30 m
    line = radius * np.column_stack([np.cos(phi), np.sin(phi)])
    s, kappa = _curvature(line, bends=True)
    middle = (s > s[-1] / 3) & (s < 2 * s[-1] / 3)
    assert np.allclose(kappa[middle], 1.0 / radius, rtol=0.05)


def test_curvature_of_a_right_angle_corner_is_unchanged():
    line = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0]])
    _, kappa = _curvature(line, bends=True)
    np.testing.assert_array_equal(kappa, _curvature(line, bends=False)[1])
    # a heading step of pi/2 times the positive weights of the filter, sum(0..7) / 280
    assert kappa.max() == pytest.approx(np.pi / 2 * 28 / 280, rel=1e-3)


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


@pytest.mark.parametrize(
    ("y", "bearing", "message"),
    [(10_000, "90,60", "more than 150 m"), (0, "0,30", "runs in the bearing")],
)
def test_waypoint_with_a_bearing_can_be_rejected(graph, y, bearing, message):
    # the road at x = 700 m runs east and west, so no edge there runs north
    with pytest.raises(ValueError, match=message):
        snap_waypoint(graph, _wp("w", 700, y, bearing=bearing), CFG)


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


def test_cli_build_only_keeps_the_other_routes(tmp_path):
    routes_dir, out = tmp_path / "candidates", tmp_path / "out"
    routes_dir.mkdir()
    for rid in ("T1", "T2", "T3"):
        text = yaml.safe_dump({**CANDIDATE, "id": rid})
        (routes_dir / f"ucl_{rid}.yaml").write_text(text, encoding="utf-8")
    screen = tmp_path / "screen.csv"
    cols = "length_km,model_min,osrm_min,share_prov,share_prov_th05,share_prov_th10"
    cols += ",n_prov_stretches,alternations,rms_median"
    rows = "".join(f"{rid}{',1' * 9}\n" for rid in ("T1", "T2", "T3"))
    screen.write_text(f"id,{cols}\n{rows}", encoding="utf-8")
    config = tmp_path / "c.toml"
    config.write_text(f"[output]\nscreen_csv = '{screen.as_posix()}'\n", encoding="utf-8")
    argv = ["routes", "build", "--routes", str(routes_dir), "--out", str(out)]
    argv += ["--offline-graph", str(MINI), "--config", str(config)]
    main(argv)
    full = (out / "run_info.json").read_text(encoding="utf-8")
    tables = ["summary.csv", "comparison_osrm_screen.csv"]
    before = [(out / name).read_text(encoding="utf-8") for name in tables]
    main([*argv, "--only", "T2"])
    assert [(out / name).read_text(encoding="utf-8") for name in tables] == before
    assert (out / "run_info.json").read_text(encoding="utf-8") == full
    assert (out / "run_info_T2.json").exists()


def test_osm_snapshot_times_name_the_responses_that_hold_the_route(tmp_path):
    for k, ids in enumerate([[1, 2, 3], [2, 3, 4], [9]]):
        elements = [{"type": "node", "id": i} for i in ids] + [{"type": "way", "id": 4}]
        response = {
            "osm3s": {"timestamp_osm_base": f"2026-12-05T16:5{k}:00Z"},
            "elements": elements,
        }
        path = tmp_path / f"{k}.json"
        path.write_text(json.dumps(response), encoding="utf-8")
        os.utime(path, (0, 0))  # the file times say nothing about the use of a response
    (tmp_path / "geocoder.json").write_text("[]", encoding="utf-8")
    times = report.osm_snapshot_times(tmp_path, {"A": [2, 3], "B": [1, 2], "C": [4, 9]})
    first, second = "2026-12-05T16:50:00Z", "2026-12-05T16:51:00Z"
    assert times == {"A": [first, second], "B": [first], "C": []}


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


def test_validation_finds_the_vehicle_of_ids_with_leading_zeros(tmp_path, result):
    report.write_csv(result.frame, tmp_path / "T1.csv", CFG)
    route = load_route(tmp_path / "T1.csv")
    drive = synthetic_drive(route, tmp_path / "drive", CFG, participant="01", session="02")
    assert validate_drive(route, drive, None, None, CFG).vehicle == "synthetic"


@pytest.mark.parametrize(("participant", "session"), [("P02", None), (None, "S2")])
def test_pick_session_with_one_argument(tmp_path, participant, session):
    (tmp_path / "gps").mkdir()
    for name in ("P01__S1.csv", "P02__S2.csv"):
        (tmp_path / "gps" / name).touch()
    assert pick_session(tmp_path, participant, session) == ("P02", "S2")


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
