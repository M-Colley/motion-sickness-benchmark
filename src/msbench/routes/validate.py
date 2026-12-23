"""Compare a recorded drive with the planned profile of a route, and make synthetic drives.

A drive is a kit session folder (``msbench.datasets.folder`` layout plus ``gps/``). The
recorded GPS fixes are matched to the route by the nearest route point inside a forward
window that starts at the previous match, so the matched position never moves backwards.
The recorded ``ay`` and the planned ``ay`` are band-passed with the provocation band, averaged
in bins of route position, and compared with the Pearson correlation and the RMSE. Position
bins make the comparison independent of the speed the driver chose. Needs the ``routes`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
from msmodels.synth import band_noise
from scipy.ndimage import uniform_filter1d
from scipy.stats import pearsonr

from .config import RouteConfig
from .dose import bandpass
from .preview import Route


@dataclass
class Validation:
    route: str
    participant: str
    session: str
    drive: str
    vehicle: str
    r: float
    rmse: float
    n_bins: int
    speed_r: float
    offroute_share: float
    median_distance_m: float
    duration_recorded_s: float
    duration_planned_s: float
    position: np.ndarray
    ay_recorded: np.ndarray
    ay_planned: np.ndarray
    v_recorded: np.ndarray
    v_planned: np.ndarray


def find_route_csv(route_id: str, routes_dir: Path) -> Path:
    """Locate ``<routes_dir>/<site>/<route_id>.csv``."""
    hits = sorted(Path(routes_dir).glob(f"*/{route_id}.csv"))
    if not hits:
        raise FileNotFoundError(f"no CSV for route {route_id!r} under {routes_dir}")
    return hits[0]


def pick_session(drive: Path, participant: str | None, session: str | None) -> tuple[str, str]:
    """Participant and session to use: the arguments, completed from the first GPS file
    that matches them."""
    if participant and session:
        return participant, session
    for f in sorted((drive / "gps").glob("*__*.csv")):
        p, s = f.stem.split("__", 1)
        if participant in (None, p) and session in (None, s):
            return p, s
    raise FileNotFoundError(
        f"no gps/{participant or '<participant>'}__{session or '<session>'}.csv in {drive}"
    )


def route_heading(route_xy: np.ndarray, span: int) -> np.ndarray:
    """Compass heading (deg, clockwise from north) of the route at each point."""
    n = len(route_xy)
    ahead = route_xy[np.minimum(np.arange(n) + span, n - 1)]
    behind = route_xy[np.maximum(np.arange(n) - span, 0)]
    d = ahead - behind
    return np.rad2deg(np.arctan2(d[:, 0], d[:, 1])) % 360.0


def map_match(
    xy: np.ndarray,
    t: np.ndarray,
    speed: np.ndarray,
    heading: np.ndarray,
    route_s: np.ndarray,
    route_xy: np.ndarray,
    cfg: RouteConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Route position (m) and distance to the route (m) of each fix.

    Each fix takes the nearest route point inside a window that starts at the previous
    match and extends ``match_window_m`` plus twice the distance covered at the reported
    speed, so the position never moves backwards. The first fix searches the first
    ``match_start_m``. Where a route doubles back on a road it has already used, several
    route points are equally near. Two rules separate them: while the vehicle moves, the
    route heading must agree with the GPS heading, and among points within
    ``match_tolerance_m`` of the nearest the earliest on the route is taken (ties).
    """
    vc = cfg.validation
    route_hdg = route_heading(route_xy, vc["match_heading_span"])
    n = len(xy)
    idx = np.zeros(n, dtype=int)
    dist = np.zeros(n)
    prev = 0
    for k in range(n):
        if k == 0:
            reach = vc["match_start_m"]
        else:
            reach = vc["match_window_m"] + 2.0 * max(speed[k], 0.0) * (t[k] - t[k - 1])
        hi = int(np.searchsorted(route_s, route_s[prev] + reach, side="right"))
        d = np.hypot(*(route_xy[prev:hi] - xy[k]).T)
        valid = np.ones(d.size, dtype=bool)
        if speed[k] >= vc["match_min_speed_mps"]:
            diff = np.abs((route_hdg[prev:hi] - heading[k] + 180.0) % 360.0 - 180.0)
            valid = diff <= vc["match_heading_tol_deg"]
        if not valid.any():
            valid[:] = True
        near = np.flatnonzero(valid & (d <= d[valid].min() + vc["match_tolerance_m"]))
        j = int(near[0])
        prev += j
        idx[k], dist[k] = prev, d[j]
    return route_s[idx], dist


def fuse_position(
    t: np.ndarray, s_match: np.ndarray, speed: np.ndarray, window_s: float
) -> np.ndarray:
    """Position from the integrated GPS speed, anchored to the matched position.

    The speed from the Doppler shift is more accurate than the position. Its integral gives
    a smooth position with a slow drift. The difference to the matched position is averaged
    over ``window_s`` seconds and added back, which removes the jitter of the matches and
    the drift. The result never moves backwards.
    """
    s_int = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t))])
    size = max(round(window_s / float(np.median(np.diff(t)))), 1)
    offset = uniform_filter1d(s_match - s_int, size=size, mode="nearest")
    return np.maximum.accumulate(s_int + offset)


def _bin_mean(position: np.ndarray, values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    b = np.clip(np.digitize(position, edges) - 1, 0, len(edges) - 2)
    total = np.bincount(b, weights=values, minlength=len(edges) - 1)
    count = np.bincount(b, minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def validate_drive(
    route: Route,
    drive: Path,
    participant: str | None,
    session: str | None,
    cfg: RouteConfig,
) -> Validation:
    """Map-match a recorded drive and compare band-passed ``ay`` with the plan."""
    p, s = pick_session(Path(drive), participant, session)
    gps = pd.read_csv(Path(drive) / "gps" / f"{p}__{s}.csv")
    motion = pd.read_csv(Path(drive) / "motion" / f"{p}__{s}.csv")
    vehicle = ""
    sessions = Path(drive) / "sessions.csv"
    if sessions.exists():
        table = pd.read_csv(sessions, dtype=str, keep_default_na=False)
        mine = table[(table["participant"] == p) & (table["session"] == s)]
        if len(mine) and "vehicle" in mine:
            vehicle = mine["vehicle"].iloc[0]

    frame = route.frame
    to_m = pyproj.Transformer.from_crs("EPSG:4326", cfg.osm["crs"], always_xy=True)
    first = np.concatenate([[True], np.diff(frame["s_m"].to_numpy()) > 0])
    r_s = frame["s_m"].to_numpy()[first]
    r_xy = np.column_stack(
        to_m.transform(frame["lon"].to_numpy()[first], frame["lat"].to_numpy()[first])
    )
    g_xy = np.column_stack(to_m.transform(gps["lon"].to_numpy(), gps["lat"].to_numpy()))
    s_gps, dist = map_match(
        g_xy,
        gps["t"].to_numpy(),
        gps["speed"].to_numpy(),
        gps["heading"].to_numpy(),
        r_s,
        r_xy,
        cfg,
    )

    s_gps = fuse_position(
        gps["t"].to_numpy(), s_gps, gps["speed"].to_numpy(), cfg.validation["fuse_window_s"]
    )
    fs_rec = 1.0 / float(np.median(np.diff(motion["t"])))
    ay_rec = bandpass(motion["ay"].to_numpy(), fs_rec, cfg)
    s_rec = np.interp(motion["t"].to_numpy(), gps["t"].to_numpy(), s_gps)
    ay_plan = bandpass(frame["ay"].to_numpy(), route.fs, cfg)

    step = cfg.validation["compare_step_m"]
    lo, hi = float(s_gps.min()), float(s_gps.max())
    edges = np.arange(lo, hi + step, step)
    centre = 0.5 * (edges[:-1] + edges[1:])
    rec = _bin_mean(s_rec, ay_rec, edges)
    pred = _bin_mean(frame["s_m"].to_numpy(), ay_plan, edges)
    v_rec = _bin_mean(s_gps, gps["speed"].to_numpy(), edges)
    v_plan = _bin_mean(frame["s_m"].to_numpy(), frame["v_mps"].to_numpy(), edges)
    ok = np.isfinite(rec) & np.isfinite(pred)
    ok_v = np.isfinite(v_rec) & np.isfinite(v_plan)
    return Validation(
        route=route.id,
        participant=p,
        session=s,
        drive=Path(drive).name,
        vehicle=vehicle,
        r=float(pearsonr(rec[ok], pred[ok])[0]),
        rmse=float(np.sqrt(np.mean((rec[ok] - pred[ok]) ** 2))),
        n_bins=int(ok.sum()),
        speed_r=float(pearsonr(v_rec[ok_v], v_plan[ok_v])[0]),
        offroute_share=float(np.mean(dist > cfg.validation["offroute_m"])),
        median_distance_m=float(np.median(dist)),
        duration_recorded_s=float(gps["t"].iloc[-1] - gps["t"].iloc[0]),
        duration_planned_s=route.duration,
        position=centre,
        ay_recorded=rec,
        ay_planned=pred,
        v_recorded=v_rec,
        v_planned=v_plan,
    )


def write_validation(val: Validation, out: Path, cfg: RouteConfig) -> tuple[Path, Path]:
    """Write ``<route>.md`` and ``<route>.pdf`` into ``out``."""
    from .report import OKABE_ITO as c
    from .report import _style

    out.mkdir(parents=True, exist_ok=True)
    md = out / f"{val.route}.md"
    lo, hi = cfg.provocation["bandpass_hz"]
    md.write_text(
        f"# Validation of route {val.route}\n\n"
        f"Drive folder: `{val.drive}`. Participant {val.participant}, session {val.session}, "
        f"vehicle `{val.vehicle}`.\n\n"
        "| quantity | value |\n|---|---|\n"
        f"| Pearson r of band-passed ay | {val.r:.3f} |\n"
        f"| RMSE of band-passed ay (m/s²) | {val.rmse:.3f} |\n"
        f"| position bins compared | {val.n_bins} |\n"
        f"| Pearson r of speed | {val.speed_r:.3f} |\n"
        f"| GPS fixes farther than {cfg.validation['offroute_m']:g} m from the route | "
        f"{val.offroute_share:.1%} |\n"
        f"| median distance of fixes to the route (m) | {val.median_distance_m:.1f} |\n"
        f"| duration recorded / planned (s) | {val.duration_recorded_s:.0f} / "
        f"{val.duration_planned_s:.0f} |\n\n"
        f"Method: GPS fixes are matched to the route by the nearest route point, monotone along "
        f"the route. Recorded and planned ay are band-passed at {lo:g} to {hi:g} Hz and averaged "
        f"in {cfg.validation['compare_step_m']:g} m bins of route position. "
        f"Figure: `{val.route}.pdf`.\n",
        encoding="utf-8",
    )
    import matplotlib.pyplot as plt

    _style()
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.0, 4.8), sharex=True, constrained_layout=True)
    km = val.position / 1000.0
    a.plot(km, val.ay_planned, color=c["blue"], lw=1.0, label="planned")
    a.plot(km, val.ay_recorded, color=c["vermillion"], lw=0.8, label="recorded")
    a.set_ylabel("Band-passed $a_y$ (m/s$^2$)")
    a.legend(frameon=False, ncols=2, loc="upper right")
    b.plot(km, val.v_planned, color=c["blue"], lw=1.0)
    b.plot(km, val.v_recorded, color=c["vermillion"], lw=0.8)
    b.set_ylabel("Speed (m/s)")
    b.set_xlabel("Route position (km)")
    pdf = out / f"{val.route}.pdf"
    fig.savefig(pdf, format="pdf")
    plt.close(fig)
    return md, pdf


def _ar1(rng: np.random.Generator, n: int, sc: dict, dt: float) -> np.ndarray:
    """First-order autoregressive position error in metres (GNSS errors are correlated in time)."""
    corr = sc["gps_noise_corr_s"]
    phi = float(np.exp(-dt / corr)) if corr > 0 else 0.0
    e = rng.normal(0.0, sc["gps_noise_m"] * np.sqrt(1.0 - phi**2), n)
    out = np.empty(n)
    out[0] = rng.normal(0.0, sc["gps_noise_m"])
    for i in range(1, n):
        out[i] = phi * out[i - 1] + e[i]
    return out


def synthetic_drive(
    route: Route,
    out: str | Path,
    cfg: RouteConfig,
    participant: str = "P01",
    session: str = "S1",
    seed: int = 0,
) -> Path:
    """Write the planned profile plus noise as a kit session folder.

    Motion at ``fs_motion`` Hz is the planned ``ax`` and ``ay`` plus white noise and
    band-limited noise in the provocation band, and GPS at ``fs_gps`` Hz is the planned
    position and speed plus noise. The folder loads with ``msbench.datasets.folder``.
    The ratings are the conflict-model prediction, written only so that the folder is a
    complete dataset.
    """
    sc = cfg.validation["synthetic"]
    rng = np.random.default_rng(seed)
    out = Path(out)
    (out / "motion").mkdir(parents=True, exist_ok=True)
    (out / "gps").mkdir(parents=True, exist_ok=True)
    f = route.frame
    t_plan = f["t_s"].to_numpy()
    duration = float(t_plan[-1])

    fs = sc["fs_motion"]
    t = np.arange(0.0, duration, 1.0 / fs)
    lo, hi = cfg.provocation["bandpass_hz"]
    ax = np.interp(t, t_plan, f["ax"]) + rng.normal(0, sc["acc_noise"], t.size)
    ay = np.interp(t, t_plan, f["ay"]) + rng.normal(0, sc["acc_noise"], t.size)
    ay += band_noise(fs, t.size / fs, lo, hi, sc["inband_noise"], axis="y", seed=seed).acc[
        : t.size, 1
    ]
    v = np.interp(t, t_plan, f["v_mps"])
    wz = v * np.interp(t, t_plan, f["kappa_1pm"])
    motion = pd.DataFrame(
        {
            "t": t,
            "ax": ax,
            "ay": ay,
            "az": rng.normal(0, sc["acc_noise"], t.size),
            "wx": 0.0,
            "wy": 0.0,
            "wz": wz + rng.normal(0, 0.005, t.size),
        }
    )
    motion["t"] = motion["t"].map("{:.3f}".format)  # five significant digits repeat times
    motion.to_csv(
        out / "motion" / f"{participant}__{session}.csv", index=False, float_format="%.5g"
    )

    tg = np.arange(0.0, duration, 1.0 / sc["fs_gps"])
    lat0 = float(f["lat"].mean())
    m_lat = 111_320.0
    m_lon = m_lat * np.cos(np.deg2rad(lat0))
    lat = np.interp(tg, t_plan, f["lat"]) + _ar1(rng, tg.size, sc, 1.0 / sc["fs_gps"]) / m_lat
    lon = np.interp(tg, t_plan, f["lon"]) + _ar1(rng, tg.size, sc, 1.0 / sc["fs_gps"]) / m_lon
    # Course over ground as a receiver reports it: from the true motion, not from noisy fixes.
    dlat = np.interp(tg + 0.5, t_plan, f["lat"]) - np.interp(tg - 0.5, t_plan, f["lat"])
    dlon = np.interp(tg + 0.5, t_plan, f["lon"]) - np.interp(tg - 0.5, t_plan, f["lon"])
    heading = np.rad2deg(np.arctan2(dlon * m_lon, dlat * m_lat))
    heading = (heading + rng.normal(0, sc["heading_noise_deg"], tg.size)) % 360.0
    gps = pd.DataFrame(
        {
            "t": tg,
            "lat": lat,
            "lon": lon,
            "speed": np.maximum(
                np.interp(tg, t_plan, f["v_mps"]) + rng.normal(0, sc["speed_noise"], tg.size), 0.0
            ),
            "heading": heading,
            "accuracy_m": sc["accuracy_m"],
        }
    )
    gps.to_csv(out / "gps" / f"{participant}__{session}.csv", index=False, float_format="%.7g")

    rated = np.arange(60.0, duration, 60.0)
    pd.DataFrame(
        {
            "participant": participant,
            "session": session,
            "t": rated,
            "value": np.clip(np.round(np.interp(rated, t_plan, f["misc_conflict"])), 0, 10),
        }
    ).to_csv(out / "ratings.csv", index=False)
    pd.DataFrame(
        {"participant": [participant], "session": [session], "start": [0.0], "stop": [duration]}
    ).to_csv(out / "exposure.csv", index=False)
    pd.DataFrame(
        {
            "participant": [participant],
            "session": [session],
            "condition": ["none"],
            "cue": ["none"],
            "route": [route.id],
            "site": [""],
            "date": [""],
            "vehicle": ["synthetic"],
            "notes": ["planned profile plus noise; ratings are model output"],
        }
    ).to_csv(out / "sessions.csv", index=False)
    (out / "dataset.toml").write_text(
        f'id = "synthetic_{route.id}"\n'
        f'title = "Synthetic drive on route {route.id}"\n'
        'citation = "Generated by msbench routes synthetic. Not measured data."\n'
        'url = "https://github.com/M-Colley/motion-sickness-benchmark"\n'
        'licence = "CC0-1.0"\n'
        'rating_scale = "misc"\n'
        'setting = "synthetic, planned route profile plus noise"\n'
        "stop_rating = 7\n"
        "sim_step = 60\n",
        encoding="utf-8",
    )
    return out
