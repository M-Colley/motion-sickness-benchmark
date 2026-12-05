"""Build the route library: candidates in, profiles, figures and tables out.

Needs the ``routes`` extra.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyproj

from . import report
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
    return RouteResult(candidate, frame, prof, row)


def build_all(
    routes_dir: Path,
    out: Path,
    cfg: RouteConfig,
    offline: Path | None = None,
    only: list[str] | None = None,
    log=print,
) -> pd.DataFrame:
    """Build every candidate in ``routes_dir``. Writes the outputs of ``msbench routes build``."""
    started = time.time()
    files = sorted(Path(routes_dir).glob("*.yaml"))
    candidates = [read_candidate(f) for f in files]
    if only:
        candidates = [c for c in candidates if c["id"] in only]
    if not candidates:
        raise SystemExit(f"no candidate routes found in {routes_dir}")
    graph = load_graph(candidates[0]["waypoints"], cfg, offline) if offline else None
    rows = []
    for cand in candidates:
        log(f"{cand['id']}: {cand['name']}")
        res = build_route(cand, cfg, graph=graph)
        folder = Path(out) / cand["site"].lower()
        report.write_csv(res.frame, folder / f"{cand['id']}.csv", cfg)
        report.write_geojson(res.frame, cand, res.summary, folder / f"{cand['id']}.geojson", cfg)
        report.plot_route(res.frame, cfg, folder / f"{cand['id']}.pdf")
        rows.append(res.summary)
        log(
            f"  {res.summary['length_km']:.2f} km, {res.summary['duration_min']:.1f} min, "
            f"provoking {res.summary['share_provoking']:.2f}"
        )
    summary = pd.DataFrame(rows)
    out = Path(out)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.4g")
    report.write_licence(out)
    comparison = report.compare_with_screen(summary, Path(cfg.output["screen_csv"]))
    if comparison is not None:
        comparison.to_csv(out / "comparison_osrm_screen.csv", index=False, float_format="%.4g")
    info = report.run_info(
        cfg,
        routes=[c["id"] for c in candidates],
        offline_graph=None if offline is None else str(offline),
        osm_base_timestamps=[]
        if offline
        else report.osm_snapshot_times(cfg.osm["cache_folder"], started),
    )
    report.write_run_info(out / "run_info.json", info)
    return summary
