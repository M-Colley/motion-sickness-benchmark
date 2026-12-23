"""Build the route library: candidates in, profiles, figures and tables out.

Needs the ``routes`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyproj

from ..provenance import run_info, write_run_info
from . import PACKAGES, report
from .config import RouteConfig
from .dose import analyse, predict_misc
from .osm import build_path, load_graph, read_candidate
from .profile import Profile, build_profile


@dataclass
class RouteResult:
    candidate: dict
    frame: pd.DataFrame
    profile: Profile
    summary: dict
    node_ids: list[int]  # OSM ids of the route nodes


def build_route(candidate: dict, cfg: RouteConfig, graph=None, offline=None) -> RouteResult:
    """Plan one candidate route on the network and compute provocation and dose."""
    if graph is None:
        graph = load_graph(candidate["waypoints"], cfg, offline)
    path = build_path(graph, candidate, cfg)
    prof = build_profile(path, candidate["site"], cfg)
    frame = prof.frame
    fs = cfg.profile["fs_hz"]
    frame["rms_h"], frame["provoking"] = analyse(
        frame["ax"].to_numpy(), frame["ay"].to_numpy(), fs, cfg
    )
    frame["misc_leaky"], frame["misc_conflict"] = predict_misc(prof.motion, cfg)
    to_ll = pyproj.Transformer.from_crs(cfg.osm["crs"], "EPSG:4326", always_xy=True)
    frame["lon"], frame["lat"] = to_ll.transform(frame["x"].to_numpy(), frame["y"].to_numpy())
    row = report.summary_row(candidate, frame, len(prof.stops), prof.n_reversals, cfg, path)
    return RouteResult(candidate, frame, prof, row, path.node_ids)


def _write_table(rows: pd.DataFrame, path: Path, update: bool) -> None:
    """Write a table by route. With ``update`` the other routes of an existing file stay."""
    if update and path.exists():
        old = pd.read_csv(path)
        rows = pd.concat([old[~old["id"].isin(rows["id"])], rows]).sort_values("id")
    rows.to_csv(path, index=False, float_format="%.4g")


def build_all(
    routes_dir: Path,
    out: Path,
    cfg: RouteConfig,
    offline: Path | None = None,
    only: list[str] | None = None,
    log=print,
) -> pd.DataFrame:
    """Build every candidate in ``routes_dir``. Writes the outputs of ``msbench routes build``.

    With ``only`` the tables in ``out`` are updated for the built routes and keep the other
    rows. The run record then goes to ``run_info_<ids>.json``, so that the record of a full
    build stays. Returns the rows of the built routes.
    """
    files = sorted(Path(routes_dir).glob("*.yaml"))
    candidates = [read_candidate(f) for f in files]
    if only:
        candidates = [c for c in candidates if c["id"] in only]
    if not candidates:
        raise SystemExit(f"no candidate routes found in {routes_dir}")
    graph = load_graph(candidates[0]["waypoints"], cfg, offline) if offline else None
    rows, nodes = [], {}
    for cand in candidates:
        log(f"{cand['id']}: {cand['name']}")
        res = build_route(cand, cfg, graph=graph)
        folder = Path(out) / cand["site"].lower()
        report.write_csv(res.frame, folder / f"{cand['id']}.csv", cfg)
        report.write_geojson(res.frame, cand, res.summary, folder / f"{cand['id']}.geojson", cfg)
        report.plot_route(res.frame, cfg, folder / f"{cand['id']}.pdf")
        rows.append(res.summary)
        nodes[cand["id"]] = res.node_ids
        log(
            f"  {res.summary['length_km']:.2f} km, {res.summary['duration_min']:.1f} min, "
            f"provoking {res.summary['share_provoking']:.2f}"
        )
    summary = pd.DataFrame(rows)
    out = Path(out)
    _write_table(summary, out / "summary.csv", bool(only))
    report.write_licence(out)
    comparison = report.compare_with_screen(summary, Path(cfg.output["screen_csv"]))
    # a route that the screen does not list gives an empty table without columns
    if comparison is not None and not (only and comparison.empty):
        _write_table(comparison, out / "comparison_osrm_screen.csv", bool(only))
    params = {
        "routes": list(nodes),
        "offline_graph": Path(offline).as_posix() if offline else None,
        "config": cfg.as_dict(),
    }
    info = run_info("msbench routes build", params, packages=PACKAGES)
    info["osm_base_timestamps"] = (
        {} if offline else report.osm_snapshot_times(cfg.osm["cache_folder"], nodes)
    )
    record = "_".join(["run_info", *sorted(nodes)]) if only else "run_info"
    write_run_info(out / f"{record}.json", {"build": info})
    return summary
