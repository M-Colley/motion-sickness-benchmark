"""Amplitude and Temporal Dynamics of Motion Sickness (ATDOMS).

Seventeen participants, four sessions each, at least one week apart. Each
session exposed the seated participant, without vision, to 0.3 Hz sinusoidal
fore-aft motion on the SIMONA research simulator at one acceleration amplitude
(1, 1.5, 2 or 2.5 m/s^2). A first motion phase lasted up to 60 min or until a
Misery Scale rating of 6, followed by 10 min of rest, a second motion phase of
up to 30 min, and a final rest. Ratings were taken every 30 s.

The repository holds the ratings only. The motion is reconstructed from the
protocol in the paper: frequency, amplitude, the 10 s linear fade at the start
and end of each motion phase, and the phase boundaries given by the rating
time stamps. The first phase starts at 0 and the second one at the last rating
of the rest before it. Each phase stops at its own last rating. In a session
that ran the full time, the labels of the file then give 60 min of motion,
10 min of rest, 30 min of motion and 5 min of rest. These are the durations in
the paper.

The files label the sessions C1 to C4 without stating the amplitude. The
mapping C1 = 1 m/s^2 to C4 = 2.5 m/s^2 follows the order of the dataset
description and agrees with the monotone decrease of the time to a rating of 6
from C1 to C4.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from msmodels import Motion
from scipy.io import loadmat

from ..dataset import Dataset, RemoteFile
from ..schema import DatasetInfo, Ratings, Session

FREQ_HZ = 0.3
FADE_S = 10.0
AMPLITUDES = {"C1": 1.0, "C2": 1.5, "C3": 2.0, "C4": 2.5}
MOTION_FS = 10.0
_BASE = "https://data.4tu.nl/file/24d81854-b10b-446b-8798-ae31fb8782d0"


def _arr(x: object) -> np.ndarray:
    return np.atleast_1d(np.asarray(x, dtype=float))


def reconstruct_motion(
    amplitude: float, motion_on: tuple[tuple[float, float], ...], t0: float, duration: float
) -> Motion:
    """Fore-aft sinusoid with linear fades inside each motion interval."""
    n = round((duration - t0) * MOTION_FS) + 1
    t = t0 + np.arange(n) / MOTION_FS
    envelope = np.zeros(n)
    for start, stop in motion_on:
        ramp_in = np.clip((t - start) / FADE_S, 0.0, 1.0)
        ramp_out = np.clip((stop - t) / FADE_S, 0.0, 1.0)
        envelope = np.maximum(envelope, np.minimum(ramp_in, ramp_out))
    ax = amplitude * envelope * np.sin(2.0 * np.pi * FREQ_HZ * t)
    return Motion.from_axes(
        MOTION_FS, ax=ax, meta={"kind": "reconstructed", "freq": FREQ_HZ, "peak": amplitude}
    )


class ATDOMS(Dataset):
    info = DatasetInfo(
        id="atdoms",
        title="Amplitude and Temporal Dynamics of Motion Sickness dataset",
        citation=(
            "Kotian, V., Irmak, T., Happee, R., de Winkel, K. N., and Pool, D. M. (2022). "
            "Amplitude and Temporal Dynamics of Motion Sickness Dataset. 4TU.ResearchData."
        ),
        url="https://data.4tu.nl/datasets/24d81854-b10b-446b-8798-ae31fb8782d0/1",
        doi="10.4121/18133973.v1",
        paper_doi="10.3389/fnsys.2022.866503",
        licence="CC BY 4.0",
        level="motion",
        rating_scale="misc",
        n_participants=17,
        setting="motion simulator, 0.3 Hz fore-aft oscillation, no vision",
        notes=(
            "Motion is reconstructed from the published protocol, not recorded. One "
            "frequency and one axis, so the data separate accumulation dynamics and "
            "amplitude dependence but not frequency weightings or perception stages."
        ),
    )
    files = (
        RemoteFile(
            "ATDOMS.mat",
            f"{_BASE}/edd09a97-d206-4d67-83cc-2d062e0f1bd8",
            "f428a797a2ac2c0ffc9d535f044280cf0e30aa42eca74b2a570c6ace6479e8ba",
        ),
        RemoteFile(
            "readme.txt",
            f"{_BASE}/e1a54811-0d5f-4128-be99-e0e1588d04a3",
            "76c9b875ed976cb2bca33cf3f5b9c9ee95b15f12ddba4a112ec280e678a7d4ac",
        ),
    )

    def load(self) -> Iterator[Session]:
        paths = self.fetch()
        mat = loadmat(paths["ATDOMS.mat"], squeeze_me=True, struct_as_record=False)
        top = mat["ATDOMS"]
        for pname in top._fieldnames:
            person = getattr(top, pname)
            covariates = {
                "age": float(person.Age),
                "mssq": float(person.MSSQ.Score),
            }
            for cname, amplitude in AMPLITUDES.items():
                if not hasattr(person, cname):
                    continue
                cond = getattr(person, cname)
                phases = {
                    ph: (_arr(getattr(cond, ph).misc.time), _arr(getattr(cond, ph).misc.score))
                    for ph in ("Initial", "Phase1", "Rest1", "Phase2", "Rest2")
                }
                t_all = np.concatenate([p[0] for p in phases.values()])
                v_all = np.concatenate([p[1] for p in phases.values()])
                if phases["Phase1"][0].size == 0:
                    continue

                # The motion switches at the last rating of a phase. The first rating with
                # the label of the next phase comes one rating interval later.
                last = {ph: float(t.max()) for ph, (t, _) in phases.items() if t.size}
                motion_on = ((0.0, last["Phase1"]),)
                if "Phase2" in last:
                    motion_on += ((last["Rest1"], last["Phase2"]),)
                t0 = float(min(t_all.min(), 0.0))
                duration = float(t_all.max())
                yield Session(
                    dataset=self.info.id,
                    participant=pname,
                    session=cname,
                    ratings=Ratings(t=t_all, value=v_all, scale="misc"),
                    motion_on=motion_on,
                    duration=duration,
                    motion=reconstruct_motion(amplitude, motion_on, t0, duration),
                    condition={"amplitude": amplitude, "frequency": FREQ_HZ, "axis": "x"},
                    covariates=covariates,
                    stop_rating=6.0,
                    t0=t0,
                )
