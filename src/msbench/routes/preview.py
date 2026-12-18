"""Route preview from the planned profile: what the passenger will feel next.

``load_route`` reads a per-route CSV written by ``msbench routes build``. ``preview`` and
``time_to_next_provoking`` answer the questions of the controller during a drive, given
the time on the route clock. This module needs only numpy and pandas.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = (
    "s_m",
    "t_s",
    "lat",
    "lon",
    "v_mps",
    "kappa_1pm",
    "ax",
    "ay",
    "rms_h",
    "provoking",
    "misc_leaky",
    "misc_conflict",
)


@dataclass(frozen=True)
class Route:
    """Planned profile of one route on a uniform time base."""

    id: str
    frame: pd.DataFrame
    fs: float

    @property
    def duration(self) -> float:
        return float(self.frame["t_s"].iloc[-1])


def load_route(path: str | Path) -> Route:
    """Read the per-route CSV of ``msbench routes build``. The id is the file name stem."""
    path = Path(path)
    frame = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    frame["provoking"] = frame["provoking"].astype(bool)
    dt = np.diff(frame["t_s"].to_numpy(dtype=float))
    if dt.size == 0 or not np.allclose(dt, dt[0], rtol=1e-3, atol=1e-6):
        raise ValueError(f"{path}: the time base must be uniform")
    return Route(id=path.stem, frame=frame, fs=1.0 / float(dt[0]))


def preview(route: Route, t_now: float, horizon_s: float = 40.0) -> pd.DataFrame:
    """Planned horizontal acceleration for the next ``horizon_s`` seconds.

    Returns a DataFrame with columns ``t`` (seconds ahead of ``t_now``, starting at 0), and
    ``ax`` and ``ay`` in m/s^2 (vehicle frame, x forward, y left). The window is cut at
    the end of the route, so it can be shorter than ``horizon_s``.
    """
    frame = route.frame
    i0 = int(np.searchsorted(frame["t_s"].to_numpy(), t_now - 0.5 / route.fs))
    n = round(horizon_s * route.fs)
    window = frame.iloc[i0 : i0 + n]
    return pd.DataFrame(
        {
            "t": np.arange(len(window)) / route.fs,
            "ax": window["ax"].to_numpy(),
            "ay": window["ay"].to_numpy(),
        }
    )


def time_to_next_provoking(route: Route, t_now: float) -> float:
    """Seconds until the next provoking stretch starts.

    Returns 0.0 inside a provoking stretch and ``inf`` when none follows.
    """
    t = route.frame["t_s"].to_numpy()
    flag = route.frame["provoking"].to_numpy()
    i = int(np.searchsorted(t, t_now - 0.5 / route.fs))
    ahead = np.flatnonzero(flag[i:])
    if ahead.size == 0:
        return float("inf")
    return max(float(t[i + ahead[0]] - t_now), 0.0)
