"""Planned speed, curvature and acceleration of a route.

Pipeline: resample the path every ``step_m`` metres (shapely), estimate the curvature,
cap the speed by the speed limit, the lateral acceleration and the stops, apply the
longitudinal limits with a forward and a backward pass, integrate to time, resample to
the time base and build the motion with ``msmodels.synth.planar_drive``.

Curvature smoothing. The heading of the 1 m path is the direction of each step. A
Savitzky-Golay filter (``scipy.signal.savgol_filter``, polynomial order 2, window of
``curvature_window_m``) differentiates the unwrapped heading with respect to arc length.
We chose it over a smoothing spline (``splprep``) because it needs no smoothing factor
that depends on the noise of the digitised geometry and it has one length scale in metres.
With a 15 m window a right-angle junction gives a peak curvature of 0.157 per metre, which
caps the speed at 3.6 m/s.

Bends. OSM vertices of a bend can be farther apart than the window. Each vertex would then
give its own curvature peak, several times ``1 / R``. At a vertex inside a bend the heading
change is therefore spread linearly over the adjacent half segments, which is exact for a
circular bend. A vertex is inside a bend when it turns by less than ``bend_max_turn_deg``
and in the same direction as a neighbouring vertex that turns by more than
``bend_min_turn_deg``. All other vertices are corners and keep their step in heading.

Speeds. All limits are in ``config.toml``. The lateral cap is ``sqrt(a_lat_max / |kappa|)``
with a floor ``v_floor``. Longitudinal acceleration and braking limits apply to the speed
profile, so the planned ``|ax|`` never exceeds them. Stops (OSM nodes tagged ``stop`` or
``traffic_signals``, without those of the opposite direction) set the speed to zero for a
dwell time. ``give_way`` nodes cap the speed. Traffic is not modelled.

This module needs numpy, pandas, scipy and msmodels. Shapely is imported when a path is
resampled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from msmodels import Motion
from msmodels.synth import planar_drive
from scipy.signal import savgol_filter

from .config import RouteConfig

MPH = 0.44704


@dataclass
class PathData:
    """A route as a polyline in a metric CRS, with the attributes of its edges and nodes."""

    xy: np.ndarray
    edge_s: np.ndarray  # arc length at the start of each edge, plus the total length
    edge_highway: list[str]
    edge_name: list[str]
    edge_maxspeed_mps: np.ndarray  # NaN where the edge has no usable maxspeed tag
    node_s: np.ndarray  # arc length of each route node
    node_tag: list[str | None]  # OSM highway tag of each route node
    n_opposite_control: int = 0  # tags dropped because they face the opposite direction
    node_ids: list[int] = field(default_factory=list)  # OSM ids of the route nodes


@dataclass
class Profile:
    """Planned drive on the time base."""

    frame: pd.DataFrame  # s_m, t_s, x, y, v_mps, kappa_1pm, ax, ay
    motion: Motion
    s: np.ndarray  # 1 m grid
    kappa: np.ndarray  # curvature on the grid
    v: np.ndarray  # speed on the grid
    stops: list[tuple[float, float]] = field(default_factory=list)  # (s_m, dwell_s)
    n_reversals: int = 0


def resample_line(xy: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points at equal arc-length spacing close to ``step`` along a polyline (shapely)."""
    import shapely

    line = shapely.LineString(xy)
    n = max(round(line.length / step), 1)
    s = np.linspace(0.0, line.length, n + 1)
    pts = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    return pts, s


def _wrap(angle: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * angle))


def spread_bends(
    psi: np.ndarray, s_mid: np.ndarray, line: np.ndarray, min_turn_deg: float, max_turn_deg: float
) -> np.ndarray:
    """Heading ``psi`` at ``s_mid`` with linear turns at the vertices of ``line`` inside bends."""
    d = np.diff(line, axis=0)
    length = np.hypot(*d.T)
    end = np.cumsum(length)
    keep = length > 0.05  # shorter segments have no reliable direction
    d, length, end = d[keep], length[keep], end[keep]
    heading = np.arctan2(d[:, 1], d[:, 0])
    turn = _wrap(np.diff(heading))
    sign = np.sign(turn)
    large = np.abs(turn) > np.deg2rad(min_turn_deg)
    same = sign[1:] == sign[:-1]
    near = np.zeros(turn.size, dtype=bool)
    near[1:] |= same & large[:-1]
    near[:-1] |= same & large[1:]
    out = psi.copy()
    for i in np.flatnonzero(near & (np.abs(turn) < np.deg2rad(max_turn_deg))):
        lo, hi = end[i] - length[i] / 2.0, end[i] + length[i + 1] / 2.0
        i0, i1 = np.searchsorted(s_mid, [lo, hi])
        ramp = heading[i] + turn[i] * (s_mid[i0:i1] - lo) / (hi - lo)
        out[i0:i1] += _wrap(ramp - psi[i0:i1])  # keeps the branch of the unwrapped heading
    return out


def heading_curvature(
    xy: np.ndarray,
    s: np.ndarray,
    window_m: float,
    polyorder: int,
    bends: tuple[np.ndarray, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Heading (rad, unwrapped) of each step and curvature (1/m, positive to the left) per node.

    ``bends`` is ``(line, min_turn_deg, max_turn_deg)`` with the polyline that ``xy`` was
    resampled from. The curvature then uses the heading of ``spread_bends``.
    """
    d = np.diff(xy, axis=0)
    psi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    ds = float(np.mean(np.diff(s)))
    win = round(window_m / ds) | 1  # odd
    win = min(win, (psi.size // 2) * 2 - 1)
    if win <= polyorder:
        return psi, np.zeros(s.size)
    s_mid = 0.5 * (s[:-1] + s[1:])
    smooth = psi if bends is None else spread_bends(psi, s_mid, *bends)
    kappa_mid = savgol_filter(smooth, win, polyorder, deriv=1, delta=ds)
    return psi, np.interp(s, s_mid, kappa_mid)


def count_reversals(psi: np.ndarray, angle_deg: float, span_samples: int) -> int:
    """Number of places where the heading turns by at least ``angle_deg`` within a short span."""
    span = max(int(span_samples), 1)
    if psi.size <= span:
        return 0
    turn = np.abs(psi[span:] - psi[:-span]) >= np.deg2rad(angle_deg)
    return int(np.sum(np.diff(np.concatenate([[False], turn]).astype(np.int8)) == 1))


def edge_limit_mps(highway: str, maxspeed_mps: float, site: str, cfg: RouteConfig) -> float:
    """Speed limit of an edge: the tag if present, else the site or road type default."""
    if np.isfinite(maxspeed_mps):
        return float(maxspeed_mps)
    site_mph = cfg.site_default_mph.get(site.lower())
    if site_mph is not None and highway not in cfg.site_default["exempt_types"]:
        return site_mph * MPH
    return cfg.speed_limits_mph.get(highway, cfg.profile["fallback_mph"]) * MPH


def limit_speed(v_cap: np.ndarray, ds: float, a_acc: float, a_brake: float) -> np.ndarray:
    """Highest speed profile below ``v_cap`` that starts and ends at rest within the limits.

    A forward pass limits acceleration, a backward pass limits braking.
    """
    v2 = np.asarray(v_cap, dtype=float) ** 2
    v2[0] = 0.0
    v2[-1] = 0.0
    for i in range(1, v2.size):
        v2[i] = min(v2[i], v2[i - 1] + 2.0 * a_acc * ds)
    for i in range(v2.size - 2, -1, -1):
        v2[i] = min(v2[i], v2[i + 1] + 2.0 * a_brake * ds)
    return np.sqrt(v2)


def find_stops(
    path: PathData, cfg: RouteConfig, length: float, margin: float = 0.0
) -> tuple[list, list]:
    """Stops ``(s_m, dwell_s)`` and give-way positions ``s_m`` along the path.

    A stop within ``margin`` metres of either end is ignored.
    """
    sc = cfg.stops
    if sc["mode"] == "none":
        return [], []
    rng = np.random.default_rng(sc["seed"])
    stops, yields = [], []
    for s, tag in zip(path.node_s, path.node_tag, strict=True):
        if tag is None or s <= 0.0 or s >= length:
            continue
        if tag in sc["stop_tags"]:
            if s <= margin or s >= length - margin:
                continue
            if sc["mode"] == "random" and rng.random() >= sc["probability"][tag]:
                continue
            stops.append((float(s), float(sc["dwell_s"][tag])))
        elif tag in sc["yield_tags"]:
            yields.append(float(s))
    merged: list[tuple[float, float]] = []
    for s, dwell in sorted(stops):
        if merged and s - merged[-1][0] < sc["min_spacing_m"]:
            continue
        merged.append((s, dwell))
    return merged, yields


def build_profile(path: PathData, site: str, cfg: RouteConfig) -> Profile:
    """Plan the drive along ``path``."""
    pc = cfg.profile
    xy, s = resample_line(path.xy, pc["step_m"])
    ds = float(s[1] - s[0])
    psi, kappa = heading_curvature(
        xy,
        s,
        pc["curvature_window_m"],
        pc["curvature_polyorder"],
        bends=(path.xy, pc["bend_min_turn_deg"], pc["bend_max_turn_deg"]),
    )
    n_rev = count_reversals(
        psi, cfg.osm["reversal_angle_deg"], round(cfg.osm["reversal_span_m"] / ds)
    )

    edge = np.clip(np.searchsorted(path.edge_s, s, side="right") - 1, 0, len(path.edge_highway) - 1)
    edge_limit = np.array(
        [
            edge_limit_mps(h, m, site, cfg)
            for h, m in zip(path.edge_highway, path.edge_maxspeed_mps, strict=True)
        ]
    )
    v_cap = edge_limit[edge]
    lateral = np.sqrt(pc["a_lat_max"] / np.maximum(np.abs(kappa), 1e-9))
    v_cap = np.minimum(v_cap, np.maximum(lateral, pc["v_floor"]))

    # The drive is at rest at both ends. A stop that rounds to the neighbouring grid point
    # would give two points at zero speed, and the time between them has no bound.
    stops, yields = find_stops(path, cfg, s[-1], margin=2.0 * ds)
    dwell = np.zeros(s.size)
    for pos, seconds in stops:
        i = int(np.clip(round(pos / ds), 1, s.size - 2))
        v_cap[i] = 0.0
        dwell[i] = seconds
    for pos in yields:
        i = int(np.clip(round(pos / ds), 1, s.size - 2))
        v_cap[i] = min(v_cap[i], cfg.stops["yield_speed_mps"])
    v = limit_speed(v_cap, ds, pc["a_acc"], pc["a_brake"])

    # Time of arrival at each grid point: constant acceleration between points.
    pair = v[:-1] + v[1:]
    dt = 2.0 * ds / np.maximum(pair, 1e-6)
    t_move = np.concatenate([[0.0], np.cumsum(dt)])
    t_arrive = t_move + np.concatenate([[0.0], np.cumsum(dwell)[:-1]])
    t_depart = t_arrive + dwell
    knots_t = np.empty(2 * s.size)
    knots_t[0::2], knots_t[1::2] = t_arrive, t_depart

    fs = pc["fs_hz"]
    tau = np.arange(0.0, t_depart[-1] + 0.5 / fs, 1.0 / fs)
    tau = tau[tau <= t_depart[-1] + 1e-9]
    s_t = np.interp(tau, knots_t, np.repeat(s, 2))
    v_t = np.interp(tau, knots_t, np.repeat(v, 2))
    kappa_t = np.interp(s_t, s, kappa)
    motion = planar_drive(fs, v_t, kappa_t)
    frame = pd.DataFrame(
        {
            "s_m": s_t,
            "t_s": tau,
            "x": np.interp(s_t, s, xy[:, 0]),
            "y": np.interp(s_t, s, xy[:, 1]),
            "v_mps": v_t,
            "kappa_1pm": kappa_t,
            "ax": motion.acc[:, 0],
            "ay": motion.acc[:, 1],
        }
    )
    return Profile(frame, motion, s, kappa, v, stops, n_rev)
