"""Outputs of the route library: CSV, GeoJSON, PDF figure, summary table and run record.

Route data are derived from OpenStreetMap and carry the ODbL (``LICENSE_ODBL``). Figures
are vector PDFs with embedded TrueType fonts (``pdf.fonttype = 42``), Okabe-Ito colours,
text of at least 9 pt, no title and no tile basemap. This module needs the ``routes`` extra.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RouteConfig
from .dose import provoking_mask, stretches
from .preview import COLUMNS

OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}

LICENSE_ODBL = """Route data in this folder are derived from OpenStreetMap.

(c) OpenStreetMap contributors. The data are available under the Open Database Licence
(ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/ and https://www.openstreetmap.org/copyright

Files covered: route geometries (GeoJSON, the lat and lon columns of the CSV files, the
PDF maps) and quantities computed from them (speed, curvature, acceleration, provocation).
Anyone who uses or redistributes these files must credit "(c) OpenStreetMap contributors"
and must share a derived database under the ODbL.

The code of msbench that produced them is MIT licensed. The ODbL applies to the data, not
to the code.
"""

PACKAGES = (
    "motion-sickness-benchmark",
    "motion-sickness-models",
    "osmnx",
    "geopandas",
    "shapely",
    "pyproj",
    "scipy",
    "numpy",
    "pandas",
    "matplotlib",
    "pyyaml",
)


def road_stats(path, top: int = 5) -> dict:
    """Length by road name and type, to check a route against its intended roads."""
    length = np.diff(path.edge_s)
    by_name: dict[str, float] = {}
    for name, m in zip(path.edge_name, length, strict=True):
        by_name[name] = by_name.get(name, 0.0) + m
    named = sorted(((n, m) for n, m in by_name.items() if n), key=lambda x: -x[1])
    hw = np.array(path.edge_highway)
    return {
        "km_motorway": float(length[np.isin(hw, ["motorway", "motorway_link"])].sum() / 1000.0),
        "km_residential": float(length[hw == "residential"].sum() / 1000.0),
        "km_unnamed": float(by_name.get("", 0.0) / 1000.0),
        "main_roads": "; ".join(n for n, _ in named[:top]),
    }


def summary_row(
    candidate: dict, frame: pd.DataFrame, n_stops: int, n_rev: int, cfg: RouteConfig, path=None
):
    """One row of ``summary.csv``."""
    p = cfg.provocation
    fs = 1.0 / float(np.median(np.diff(frame["t_s"])))
    prov = frame["provoking"].to_numpy(dtype=bool)
    rms = frame["rms_h"].to_numpy()
    row = {
        "id": candidate["id"],
        "site": candidate["site"],
        "name": candidate["name"],
        "length_km": frame["s_m"].iloc[-1] / 1000.0,
        "duration_min": frame["t_s"].iloc[-1] / 60.0,
        "mean_speed_kmh": frame["s_m"].iloc[-1] / frame["t_s"].iloc[-1] * 3.6,
        "n_stops": n_stops,
        "n_reversals": n_rev,
        "share_provoking": float(prov.mean()),
    }
    for th in p["theta_sensitivity"]:
        mask = provoking_mask(rms, fs, th, p["merge_gap_s"], p["min_stretch_s"])
        row[f"share_prov_th{round(th * 10):02d}"] = float(mask.mean())
    row.update(
        n_prov_stretches=len(stretches(prov, fs)),
        alternations=int(np.count_nonzero(np.diff(prov.astype(np.int8)))),
        rms_mean=float(rms.mean()),
        rms_median=float(np.median(rms)),
        rms_p95=float(np.quantile(rms, 0.95)),
        rms_max=float(rms.max()),
        misc_leaky_end=float(frame["misc_leaky"].iloc[-1]),
        misc_conflict_end=float(frame["misc_conflict"].iloc[-1]),
    )
    if path is not None:
        row.update(road_stats(path))
        row["n_opposite_control"] = path.n_opposite_control
    return row


def write_csv(frame: pd.DataFrame, path: Path, cfg: RouteConfig) -> None:
    """Per-route CSV in the column order of ``preview.COLUMNS``."""
    out = frame[list(COLUMNS)].copy()
    out["provoking"] = out["provoking"].astype(int)
    out["lat"] = out["lat"].map("{:.6f}".format)
    out["lon"] = out["lon"].map("{:.6f}".format)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format=f"%.{cfg.output['csv_sig_digits']}g")


def write_geojson(frame: pd.DataFrame, candidate: dict, row: dict, path: Path, cfg: RouteConfig):
    """FeatureCollection: the route as a LineString and the provoking stretches."""
    import geopandas as gpd
    import shapely

    step = cfg.output["geojson_step_m"]
    keep = np.concatenate([[True], np.diff(np.floor(frame["s_m"].to_numpy() / step)) > 0])
    thin = frame[keep | (frame.index == frame.index[-1])]
    line = shapely.LineString(thin[["lon", "lat"]].to_numpy())
    pieces = []
    fs = 1.0 / float(np.median(np.diff(frame["t_s"])))
    for t0, t1 in stretches(frame["provoking"].to_numpy(dtype=bool), fs):
        seg = frame[(frame["t_s"] >= t0) & (frame["t_s"] <= t1 - 0.5 / fs)]
        seg = seg[np.concatenate([[True], np.diff(seg["s_m"].to_numpy()) > 0])]
        if len(seg) >= 2:
            pieces.append(shapely.LineString(seg[["lon", "lat"]].to_numpy()))
    props = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}
    props["purpose"] = candidate.get("purpose", "")
    props["status"] = candidate.get("status", "")
    features = [
        {"kind": "route", **props, "geometry": line},
        {"kind": "provoking", "id": candidate["id"], "geometry": shapely.MultiLineString(pieces)},
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(features, crs="EPSG:4326").to_file(
        path, driver="GeoJSON", COORDINATE_PRECISION=6
    )


def _style():
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return mpl


def shade(ax, t_min: np.ndarray, prov: np.ndarray) -> None:
    """Shade the provoking stretches on a time axis in minutes."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], prov.astype(np.int8), [0]])))
    for i0, i1 in zip(edges[::2], edges[1::2], strict=True):
        ax.axvspan(
            t_min[i0],
            t_min[min(i1, t_min.size) - 1],
            color=OKABE_ITO["vermillion"],
            alpha=0.15,
            lw=0,
        )


def plot_route(frame: pd.DataFrame, cfg: RouteConfig, path: Path) -> None:
    """Map (left) and profile (right) of one route. No title, no basemap."""
    _style()
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    c = OKABE_ITO
    fig = plt.figure(figsize=(10.0, 4.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[1.0, 1.0])
    m = fig.add_subplot(grid[:, 0])
    pts = frame[["lon", "lat"]].to_numpy()
    prov = frame["provoking"].to_numpy(dtype=bool)
    # one polyline per run of one colour is much faster to draw than one line per sample
    cuts = np.flatnonzero(np.diff(prov[:-1])) + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [len(pts) - 1]])
    lines = [pts[i0 : i1 + 1] for i0, i1 in zip(starts, ends, strict=True)]
    colours = [c["vermillion"] if prov[i] else c["blue"] for i in starts]
    m.add_collection(LineCollection(lines, colors=colours, linewidths=1.8))
    m.autoscale()
    m.set_aspect(1.0 / np.cos(np.deg2rad(frame["lat"].mean())))
    m.plot(*pts[0], "o", color=c["black"], ms=6)
    m.xaxis.set_major_locator(MaxNLocator(3))
    m.yaxis.set_major_locator(MaxNLocator(4))
    m.ticklabel_format(useOffset=False, style="plain")
    m.set_xlabel("Longitude (deg)")
    m.set_ylabel("Latitude (deg)")
    m.legend(
        handles=[
            Line2D([], [], color=c["blue"], lw=2, label="calm"),
            Line2D([], [], color=c["vermillion"], lw=2, label="provoking"),
            Line2D([], [], color=c["black"], marker="o", ls="", label="start"),
        ],
        frameon=False,
        loc="best",
    )

    step = cfg.output["plot_decimate"]
    d = frame.iloc[::step]
    t_min = d["t_s"].to_numpy() / 60.0
    p_d = d["provoking"].to_numpy(dtype=bool)
    a = fig.add_subplot(grid[0, 1])
    shade(a, t_min, p_d)
    a.plot(t_min, d["ay"], color=c["sky"], lw=0.6, label="$a_y$")
    a.plot(t_min, d["rms_h"], color=c["black"], lw=1.2, label="60 s RMS")
    a.axhline(cfg.provocation["theta"], color=c["black"], ls="--", lw=0.8, label=r"$\theta$")
    a.set_ylabel("Acceleration (m/s$^2$)")
    a.legend(frameon=False, ncols=3, loc="upper right")
    a.tick_params(labelbottom=False)
    b = fig.add_subplot(grid[1, 1], sharex=a)
    shade(b, t_min, p_d)
    b.plot(t_min, d["misc_leaky"], color=c["blue"], lw=1.4, label="leaky dose")
    b.plot(t_min, d["misc_conflict"], color=c["green"], lw=1.4, label="conflict model")
    b.set_ylabel("Predicted MISC")
    b.set_xlabel("Time (min)")
    b.legend(frameon=False, loc="upper left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    plt.close(fig)


def write_licence(out: Path) -> None:
    (out / "LICENSE-ODbL.txt").write_text(LICENSE_ODBL, encoding="utf-8")


def compare_with_screen(summary: pd.DataFrame, screen_csv: Path) -> pd.DataFrame | None:
    """Table of this build next to the OSRM screen, or None if the screen file is missing."""
    if not Path(screen_csv).exists():
        return None
    screen = pd.read_csv(screen_csv).set_index("id")
    rows = []
    for _, r in summary.iterrows():
        if r["id"] not in screen.index:
            continue
        s = screen.loc[r["id"]]
        rows.append(
            {
                "id": r["id"],
                "length_km": r["length_km"],
                "length_km_screen": s["length_km"],
                "duration_min": r["duration_min"],
                "model_min_screen": s["model_min"],
                "osrm_min_screen": s["osrm_min"],
                "share_provoking": r["share_provoking"],
                "share_provoking_screen": s["share_prov"],
                "share_prov_th05": r.get("share_prov_th05"),
                "share_prov_th05_screen": s["share_prov_th05"],
                "share_prov_th10": r.get("share_prov_th10"),
                "share_prov_th10_screen": s["share_prov_th10"],
                "n_prov_stretches": r["n_prov_stretches"],
                "n_prov_stretches_screen": s["n_prov_stretches"],
                "alternations": r["alternations"],
                "alternations_screen": s["alternations"],
                "rms_median": r["rms_median"],
                "rms_median_screen": s["rms_median"],
            }
        )
    return pd.DataFrame(rows)


def _git(*args: str) -> str | None:
    try:
        root = Path(__file__).resolve().parents[3]
        out = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=20
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def osm_snapshot_times(cache_folder: str | Path, since: float) -> list[str]:
    """Overpass ``timestamp_osm_base`` values of cache files written or read since ``since``."""
    found = set()
    for f in Path(cache_folder).glob("*.json"):
        if f.stat().st_mtime < since - 1.0 and f.stat().st_atime < since - 1.0:
            continue
        head = f.read_bytes()[:1500].decode("utf-8", errors="ignore")
        match = re.search(r'"timestamp_osm_base"\s*:\s*"([^"]+)"', head)
        if match:
            found.add(match.group(1))
    return sorted(found)


def run_info(cfg: RouteConfig, **extra) -> dict:
    """Versions, git commit and parameters behind an output folder."""
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python": sys.version.split()[0],
        "platform": platform.system(),
        "packages": packages,
        "config": cfg.as_dict(),
        **extra,
    }


def write_run_info(path: Path, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, default=str) + "\n", encoding="utf-8")
