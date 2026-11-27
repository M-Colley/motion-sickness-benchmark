"""Active seat belt tension and passenger motion sickness ("Hold me tight").

Thirty participants sensitive to motion sickness took two 20 min passenger
rides in a within-subjects design. Each ride consisted of a series of cornering
manoeuvres while the participant played a visuomotor game. In the intervention
ride the seat belt tension was set from the vehicle acceleration and was held
during cornering. The control ride had no tension. The OSF project and its
abstract state this protocol. Paper: doi 10.1080/00140139.2025.2580407
(Ergonomics, 2025), given on the OSF wiki. The full text was not accessible, so
the facts below are read from the data file only.

``data.csv`` is semicolon delimited with decimal commas. It holds 1260 data rows
(30 participants x 2 groups x 21 minutes, ``Minute`` 0 to 20) and 160 empty
separator rows that the loader drops. Columns:

* Participant_ID, Group (Control, Intervention), Minute, Order (First, Second),
  Age, Gender (M, F), MSSQ_Short_Score, Session (Complete, Incomplete) and the
  covariates Level_of_fitness, Level_of_wakefulness, Prior_coffee_consumption,
  Prior_sleeping_time, STAI, Outside_Temperature.
* FMS (0 to 20) once per minute, and the MSAQ scores MSAQ_TS and four subscales,
  which are stored on every row.
* MSDV, a cumulative motion sickness dose value. It is 0 at minute 0 and
  increases, so the value at minute m covers the time from 0 to m.
* Per-minute statistics named ``<stat>_<site>_<axis>``. The statistic is RMS,
  SD, p2p (peak to peak), skw (skewness) or kts (kurtosis). The site is head or
  torso. The axis is x, y or z for linear acceleration, vx, vy, vz for linear
  velocity, tx, ty, tz for rotation and tvx, tvy, tvz for rotation velocity.
  That gives 5 x 2 x 12 = 120 columns. The RMS columns are absent at minute 0,
  so the statistics of minute m describe the minute that ends at m.

Incomplete sessions (11 of 60) ended early. After the last minute with
sensor data the file repeats the last FMS value up to minute 20. These repeated
values are not ratings and are dropped: ratings and features end at the last
minute with data. In 10 of the 11 incomplete sessions that last minute equals
the first minute of the constant FMS tail. The final FMS of incomplete sessions
is 15 in 7 cases, 16, 19, 12 and 14 in one case each, which suggests a stop
rule at FMS 15 or above. This is not verified and ``stop_rating`` is None.

Features are piecewise constant. Minute m of a per-minute statistic is stored
at ``t = 60 * (m - 1)`` so that it covers ``[t, t + 60)``. MSDV is stored at
``t = 60 * m`` because it is cumulative. This differs from a plain
``t = 60 * Minute`` for the per-minute statistics, which would delay them by one
minute. Sensor values are missing in many minutes, and those minutes are
omitted from the feature, so ``Features.sample`` holds the previous value.

Assumptions that could not be verified: the unit of the acceleration columns,
the sensor axes and their orientation at the head and torso, the sensor
location and the rate and wording of the FMS. ``ACC_UNIT`` is set to
``unverified``. The values (torso x about 6, head x about 22) are too large for
m/s^2 r.m.s. in a car passenger ride, so no unit is claimed. The unit of MSDV
is taken as m/s^1.5, the usual unit, and the column definition is not verified.
FMS is taken as asked once per minute because the file has one row per minute.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pandas as pd

from ..dataset import Dataset, RemoteFile
from ..schema import DatasetInfo, Features, Ratings, Session

MINUTE_S = 60.0
ACC_UNIT = "unverified"  # assumption: the unit of the acceleration columns is not documented
MSDV_UNIT = "m/s^1.5"  # assumption: usual MSDV unit
ORDER = {"First": 1, "Second": 2}
_STAT_PREFIXES = ("RMS_", "SD_", "p2p_", "skw_", "kts_")


def _series(minutes: np.ndarray, values: np.ndarray, shift: float, name: str, unit: str):
    ok = np.isfinite(values)
    if not ok.any():
        return None
    return Features(t=MINUTE_S * (minutes[ok] + shift), value=values[ok], name=name, unit=unit)


class HoldMeTight(Dataset):
    info = DatasetInfo(
        id="hold_me_tight",
        title="Hold me tight: active seat belt tension and passenger motion sickness",
        citation=(
            "Emond, W., and Zare, M. (2025). Hold me tight! Effect of active seat belt tension "
            "on preventing passenger motion sickness. Ergonomics, 69(11), 2403-2421. "
            "Data: OSF project d968s."
        ),
        url="https://osf.io/d968s/",
        doi=None,
        paper_doi="10.1080/00140139.2025.2580407",
        licence="none stated (public OSF project)",
        level="features",
        rating_scale="fms",
        n_participants=30,
        setting="20 min passenger ride with cornering and a game, active seat belt tension",
        notes=(
            "Per-minute head and torso acceleration r.m.s. and MSDV, FMS once per minute. "
            "Unit, axes and sensor placement of the acceleration columns are not "
            "documented in the OSF project and are not verified; the unit is set to "
            "'unverified'. Statistics of minute m are stored at t = 60 (m - 1) because "
            "minute 0 has none and MSDV is cumulative. Repeated FMS values after an "
            "early end of a session are dropped. The stop rule is unknown."
        ),
    )
    files = (
        RemoteFile(
            "data.csv",
            "https://osf.io/download/ykf94",
            "7e245e7443d2899cb500ddaf35ddcab7d1376e924afdfc6d4bad5698c411c721",
        ),
    )

    def load(self) -> Iterator[Session]:
        paths = self.fetch()
        table = pd.read_csv(paths["data.csv"], sep=";", decimal=",")
        table = table.dropna(subset=["Participant_ID"])
        stat_cols = [c for c in table.columns if c.startswith(_STAT_PREFIXES) or c == "MSDV"]
        for (pid, group), rows in table.groupby(["Participant_ID", "Group"], sort=True):
            rows = rows.sort_values("Minute")
            minutes = rows["Minute"].to_numpy(dtype=float)
            has_data = rows[stat_cols].notna().any(axis=1).to_numpy()
            last = float(minutes[has_data].max())
            keep = minutes <= last
            minutes = minutes[keep]
            rows = rows[keep]

            def col(name: str, rows: pd.DataFrame = rows) -> np.ndarray:
                return rows[name].to_numpy(dtype=float)

            feats: dict[str, Features | None] = {}
            for site in ("torso", "head"):
                axes = {a: col(f"RMS_{site}_{a}") for a in "xyz"}
                for a, v in axes.items():
                    per_axis = _series(minutes, v, -1.0, f"RMS_{site}_{a}", ACC_UNIT)
                    if per_axis is not None:
                        # Single axes are kept for inspection. The benchmark drives
                        # accumulators with the combined horizontal value only.
                        per_axis = replace(per_axis, kind="component")
                    feats[f"{site}_acc_rms_{a}"] = per_axis
                name = f"sqrt(RMS_{site}_x^2 + RMS_{site}_y^2)"
                xy = np.sqrt(axes["x"] ** 2 + axes["y"] ** 2)
                feats["acc_rms_xy" if site == "torso" else "head_acc_rms_xy"] = _series(
                    minutes, xy, -1.0, name, ACC_UNIT
                )
            feats["msdv"] = _series(minutes, col("MSDV"), 0.0, "MSDV", MSDV_UNIT)
            if feats["msdv"] is not None:
                feats["msdv"] = replace(feats["msdv"], kind="cumulative")
                # MSDV^2 is the time integral of the squared weighted acceleration, so
                # its increment per interval gives the weighted r.m.s. of that interval.
                t_dose, dose = feats["msdv"].t, np.asarray(feats["msdv"].value)
                if t_dose.size >= 2:
                    aw = np.sqrt(np.maximum(np.diff(dose**2), 0.0) / np.diff(t_dose))
                    feats["aw_rms"] = Features(
                        t=t_dose[:-1], value=aw, name="sqrt(diff(MSDV^2) / dt)", unit="m/s^2"
                    )
            first = rows.iloc[0]
            end = MINUTE_S * last
            yield Session(
                dataset=self.info.id,
                participant=f"P{int(pid):02d}",
                session=str(group).lower(),
                ratings=Ratings(t=MINUTE_S * minutes, value=col("FMS"), scale="fms"),
                motion_on=((0.0, end),),
                duration=end,
                features={k: v for k, v in feats.items() if v is not None},
                condition={
                    "group": str(group).lower(),
                    "order": ORDER[first["Order"]],
                    "complete": first["Session"] == "Complete",
                },
                covariates={
                    "age": float(first["Age"]),
                    "gender": str(first["Gender"]),
                    "mssq_short": float(first["MSSQ_Short_Score"]),
                },
            )
