"""Dataset read from a folder of CSV files. No code is needed to add data.

Folder layout::

    my_dataset/
        dataset.toml      metadata (see below)
        ratings.csv       participant, session, t, value
        exposure.csv      participant, session, start, stop        (optional)
        sessions.csv      participant, session, <any further columns>  (optional)
        motion/<participant>__<session>.csv   t, ax, ay, az, wx, wy, wz  (optional)

``dataset.toml``::

    id = "my_dataset"
    title = "Passenger study on route X"
    citation = "Author (year). Title. Repository. DOI."
    url = "https://doi.org/..."
    licence = "CC BY 4.0"
    rating_scale = "misc"        # misc, fms or illness_rating
    setting = "passenger car, public road, reading task"
    notes = ""
    stop_rating = 6              # optional: rating that ended an exposure

Rules:

* ``msbench run`` needs an ``id`` that no other dataset has.
* Times are seconds on one clock per session. ``t = 0`` is the start of the
  first motion phase. Ratings taken before the motion have negative times.
* ``exposure.csv`` lists the intervals during which the motion was on. A session
  that it does not list had no motion and is left out. Without the file the
  motion is taken as on from 0 to the last rating.
* Participant and session ids are text, so ``01`` and ``1`` are two ids. A
  motion file whose ids are in none of the three tables is an error.
* Motion files hold the inertial acceleration in m/s^2 without gravity
  (x forward, y left, z up) and the angular velocity in rad/s. Missing columns
  are zero. The sampling must be uniform. The first sample time becomes the
  session's ``t0``.
* Columns of ``sessions.csv`` other than participant and session are stored
  as the session's condition, for example the mitigation or the visual task.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from msmodels import Motion

from ..dataset import Dataset
from ..schema import DatasetInfo, Ratings, Session

_MOTION_COLUMNS = ("ax", "ay", "az", "wx", "wy", "wz")
# Read as numbers, ids would lose the leading zeros that the names of the motion files have.
_ID_TYPES = {"participant": str, "session": str}


def _key(frame: pd.DataFrame) -> pd.Series:
    return frame["participant"].astype(str) + "\t" + frame["session"].astype(str)


class FolderDataset(Dataset):
    """A dataset described by a manifest and CSV files in one folder."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        with open(self.root / "dataset.toml", "rb") as fh:
            meta = tomllib.load(fh)
        self._stop_rating = meta.pop("stop_rating", None)
        has_motion = (self.root / "motion").is_dir()
        self.info = DatasetInfo(level="motion" if has_motion else "exposure", **meta)

    def fetch(self) -> dict[str, Path]:
        return {p.name: p for p in self.root.iterdir() if p.is_file()}

    def _motion(self, participant: str, session: str) -> tuple[Motion, float] | None:
        path = self.root / "motion" / f"{participant}__{session}.csv"
        if not path.exists():
            return None
        table = pd.read_csv(path)
        t = table["t"].to_numpy(dtype=float)
        dt = np.diff(t)
        if dt.size == 0 or not np.allclose(dt, dt[0], rtol=1e-3, atol=1e-6):
            raise ValueError(f"{path}: motion must be uniformly sampled")
        axes = {
            c: (table[c].to_numpy(dtype=float) if c in table else None) for c in _MOTION_COLUMNS
        }
        if all(v is None for v in axes.values()):
            raise ValueError(f"{path}: no motion columns found")
        return Motion.from_axes(1.0 / float(dt[0]), **axes), float(t[0])

    def _check_motion_files(self, keys: set[str]) -> None:
        """Raise if no table lists the session of a motion file.

        A session whose ids differ from the name of its file would load without motion.
        """
        folder = self.root / "motion"
        expected = {folder / (str(key).replace("\t", "__") + ".csv") for key in keys}
        unused = [p.name for p in sorted(folder.glob("*.csv")) if p not in expected]
        if unused:
            raise ValueError(f"{folder}: no table lists the session of {', '.join(unused)}")

    def load(self) -> Iterator[Session]:
        ratings = pd.read_csv(self.root / "ratings.csv", dtype=_ID_TYPES)
        ratings["_key"] = _key(ratings)
        exposure = None
        if (self.root / "exposure.csv").exists():
            exposure = pd.read_csv(self.root / "exposure.csv", dtype=_ID_TYPES)
            exposure["_key"] = _key(exposure)
        conditions: dict[str, dict] = {}
        if (self.root / "sessions.csv").exists():
            table = pd.read_csv(self.root / "sessions.csv", dtype=_ID_TYPES)
            for key, row in zip(_key(table), table.to_dict("records"), strict=True):
                conditions[key] = {
                    k: v for k, v in row.items() if k not in ("participant", "session")
                }
        exposed = [] if exposure is None else exposure["_key"]
        self._check_motion_files({*ratings["_key"], *exposed, *conditions})
        for key, rows in ratings.groupby("_key", sort=True):
            participant, session = key.split("\t")
            t = rows["t"].to_numpy(dtype=float)
            if exposure is not None:
                mine = exposure[exposure["_key"] == key]
                if mine.empty:
                    continue
                motion_on = tuple(
                    (float(a), float(b)) for a, b in zip(mine["start"], mine["stop"], strict=True)
                )
            else:
                motion_on = ((0.0, float(t.max())),)
            motion = self._motion(participant, session)
            t0 = min(float(t.min()), 0.0)
            duration = max(float(t.max()), max(stop for _, stop in motion_on))
            if motion is not None:
                t0 = motion[1]
                duration = max(duration, t0 + motion[0].duration)
            yield Session(
                dataset=self.info.id,
                participant=participant,
                session=session,
                ratings=Ratings(
                    t=t, value=rows["value"].to_numpy(dtype=float), scale=self.info.rating_scale
                ),
                motion_on=motion_on,
                duration=duration,
                motion=None if motion is None else motion[0],
                condition=conditions.get(key, {}),
                stop_rating=self._stop_rating,
                t0=t0,
            )
