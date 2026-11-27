"""In-car VR with vehicular translational gain and attenuation (Study 1).

Seventeen participants rode in the rear seat of a car on a public road while
wearing a VR headset and doing a reading comprehension task. Each participant
took part in three sessions, one per visual condition, at least 24 h apart and
in counterbalanced order. A session held four sections. In each section the car
drove the same straight 2.09 km road (speed limit 48 km/h, three traffic
lights) out or back once. Between sections the car stopped at a break point
for questionnaires. The visual speed of the VR background equalled the car
speed times a factor that was constant within a section:

* gain, sections 1 to 4: 1.5, 2.5, 4.5, 7
* attenuation, sections 1 to 4: 0.66, 0.4, 0.22, 0.14
* matched motion: 1 in all sections

Participants rated sickness continuously on the Misery Scale (MISC, 0 to 10)
with a visual scale shown under the task. The experiment ended when a
participant reached 7, and four of 21 recruited participants stopped early and
are not in the data. The files store the MISC value once per second.
``RATING_SUBSAMPLE_S`` keeps one value per 30 s because the paper gives no
discrete rating interval.

Verified facts come from the CHI 2024 paper (doi 10.1145/3613904.3642298) and
from the data. The speed unit is km/h: integrating Speed over a section gives
1.86 km on average, against 2.09 km for the route, whereas mph would give about
3 km. The condition numbers are not defined in the files. The two files that
carry a condition disagree on its coding: ``FinalJSONMS.csv`` and
``FINAL_Questionnaires.csv`` match on section durations for all 17 participants
only after swapping 2 and 3. This plug-in uses the coding of the questionnaire
file (1 gain, 2 attenuation, 3 matched). The labels are inferred from the
judged virtual speed in the questionnaires (rising over sections for 1, falling
for 2, close to the real speed for 3) and from the ratings, where attenuation
has the highest mean MISC as in the paper. ``FinalQuestions.csv`` follows the
questionnaire coding, judged from the correlation of answer counts with task
duration (r = 0.33, weak). Participants are identified by ``Participant`` in
``FinalJSONMS.csv``, ``PID`` in the questionnaires and ``ActualParticipant`` in
the questions file, which share the values 1 to 20 without 4, 11 and 15.
``ParticipantOld`` and ``Participant`` in the questions file are a dense
renumbering 1 to 17 of the same people and agree between the two files.

Time axis. ``Time`` restarts at 1 in every section. ``CarTime`` is continuous
within a section but jumps between sections by the break length (typically
about 330 s) and once resets backwards in three sessions. The session clock
here concatenates the four sections and inserts a break of the length found in
``CarTime``. If the jump is negative or above ``MAX_BREAK_S`` the constant
``BREAK_FALLBACK_S`` is used. This constant is an assumption (median of the
valid breaks). The motion is on only during the sections.

Motion. The files hold the longitudinal speed from the car on-board
diagnostics, quantised to integer km/h at 1 Hz. The speed is converted to m/s,
linearly interpolated to 10 Hz, low-pass filtered with a zero-phase Butterworth
filter (``CUTOFF_HZ``) and differentiated to the longitudinal acceleration.
The cut-off is set below the 0.5 Hz Nyquist frequency of the data. It removes
the quantisation steps of 0.28 m/s, which would otherwise appear as accelerations
at the sampling rate, and passes the stop-and-go speed changes at traffic
lights. The filter lowers the peak accelerations. No lateral acceleration or yaw rate was
recorded, so ``ay`` and ``wz`` are zero.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from msmodels import Motion
from scipy.signal import butter, sosfiltfilt

from ..dataset import Dataset, RemoteFile
from ..schema import DatasetInfo, Ratings, Session

KMH_TO_MS = 1.0 / 3.6
MOTION_FS = 10.0
CUTOFF_HZ = 0.25
FILTER_ORDER = 2
RATING_SUBSAMPLE_S = 30.0
STOP_RATING = 7.0  # paper: experiment ended at MISC 7
MAX_BREAK_S = 1200.0
BREAK_FALLBACK_S = 330.0  # assumption: median break length where CarTime is valid
# Condition coding of FINAL_Questionnaires.csv and FinalQuestions.csv (inferred labels).
LABELS = {1: "gain", 2: "attenuation", 3: "matched"}
# FinalJSONMS.csv coding -> questionnaire coding, found by matching section durations.
JSON_TO_Q = {1: 1, 2: 3, 3: 2}
# Visual speed factor per section (paper, section 3.1).
SECTION_FACTORS = {
    "gain": (1.5, 2.5, 4.5, 7.0),
    "attenuation": (0.66, 0.4, 0.22, 0.14),
    "matched": (1.0, 1.0, 1.0, 1.0),
}
_BASE = "https://zenodo.org/api/records/10138112/files"


def longitudinal_acceleration(speed_kmh: np.ndarray) -> np.ndarray:
    """Acceleration in m/s^2 at ``MOTION_FS`` from 1 Hz speed in km/h."""
    v = np.asarray(speed_kmh, dtype=float) * KMH_TO_MS
    t = np.arange(v.size)
    t_fine = np.arange((v.size - 1) * int(MOTION_FS) + 1) / MOTION_FS
    v_fine = np.interp(t_fine, t, v)
    sos = butter(FILTER_ORDER, CUTOFF_HZ, btype="low", fs=MOTION_FS, output="sos")
    return np.gradient(sosfiltfilt(sos, v_fine), 1.0 / MOTION_FS)


def _task_outcomes(answers: pd.DataFrame) -> dict[str, float]:
    """Reading task performance of one session.

    ``AnswerTime`` is a time stamp on a session clock that resets in places, not
    a duration. The answer interval is the mean positive difference between
    consecutive answers to the questions of one text.
    """
    correct = float(answers["Correct"].mean())
    gaps = answers["AnswerTime"].diff()[answers["QuestionNr"] > 1]
    gaps = gaps[gaps > 0]
    interval = float(gaps.mean()) if gaps.size else float("nan")
    return {"task_correct": correct, "task_answer_interval": interval}


class LudicrousSpeed(Dataset):
    info = DatasetInfo(
        id="ludicrous_speed",
        title="Ludicrous Speed: in-car VR with vehicular translational gain and attenuation",
        citation=(
            "Pohlmann, K. (2023). Ludicrous Speed. Zenodo. Paper: Pohlmann, K. M. T., "
            "Wilson, G., Li, G., McGill, M., and Brewster, S. A. (2024). From Slow-Mo to "
            "Ludicrous Speed. CHI 2024."
        ),
        url="https://zenodo.org/records/10138112",
        doi="10.5281/zenodo.10138112",
        paper_doi="10.1145/3613904.3642298",
        licence="CC-BY-4.0",
        level="motion",
        rating_scale="misc",
        n_participants=17,
        setting="car passenger with VR headset, straight urban road, visual speed gain/attenuation",
        notes=(
            "Longitudinal acceleration from 1 Hz OBD speed (integer km/h), interpolated to "
            "10 Hz, zero-phase low-pass 0.25 Hz, differentiated. Lateral acceleration and "
            "yaw rate were not recorded and are zero. MISC is stored per second and is "
            "subsampled to 30 s. Breaks between the four sections are inserted from "
            "CarTime with zero motion, with an assumed 330 s where CarTime is invalid. "
            "Condition numbers differ between FinalJSONMS.csv and the questionnaire file; "
            "the questionnaire coding is used and the labels are inferred."
        ),
    )
    files = (
        RemoteFile(
            "FinalJSONMS.csv",
            f"{_BASE}/FinalJSONMS.csv/content",
            "7dec201bc879519e819ad7ad2ed8f29d93c57ec9d2f48da79da4f0ec2ca799a0",
        ),
        RemoteFile(
            "FinalQuestions.csv",
            f"{_BASE}/FinalQuestions.csv/content",
            "52f61e5f590b638562efa95f069af8c794c69af8ddb4caf03ccfc57802bf1f03",
        ),
        RemoteFile(
            "FINAL_Questionnaires.csv",
            f"{_BASE}/FINAL_Questionnaires.csv/content",
            "2a99eff0b85fddcbd7a0c5280f5b5c65c74b4649b7d93151be46db0c2e5d06f7",
        ),
    )

    def load(self) -> Iterator[Session]:
        paths = self.fetch()
        data = pd.read_csv(paths["FinalJSONMS.csv"])
        quest = pd.read_csv(paths["FINAL_Questionnaires.csv"])
        answers = pd.read_csv(paths["FinalQuestions.csv"])
        if set(data["Participant"]) != set(quest["PID"]):
            raise ValueError("participant ids differ between data and questionnaires")
        data["QCondition"] = data["Condition"].map(JSON_TO_Q)
        person = quest.groupby("PID").first()
        tlx = quest.groupby(["PID", "Condition"])["NasaTLX_All"].mean()
        done = answers.groupby(["ActualParticipant", "Condition"])
        for (pid, qcond), rows in data.groupby(["Participant", "QCondition"]):
            label = LABELS[int(qcond)]
            sections = [g.sort_values("Time") for _, g in rows.groupby("Section")]
            offsets, motion_on, ax_parts, prev_end, prev_car = [], [], [], 0.0, None
            times, values = [], []
            for sec in sections:
                n = len(sec)
                if prev_car is None:
                    start = 0.0
                else:
                    gap = float(sec["CarTime"].iloc[0] - prev_car - 1)
                    valid = 0.0 <= gap <= MAX_BREAK_S
                    start = prev_end + (gap if valid else BREAK_FALLBACK_S)
                offsets.append(start)
                motion_on.append((start, start + n))
                ax_parts.append(longitudinal_acceleration(sec["Speed"].to_numpy()))
                clock = start + np.arange(n)
                keep = np.isclose(clock % RATING_SUBSAMPLE_S, 0.0)
                times.append(clock[keep])
                values.append(sec["MS"].to_numpy(dtype=float)[keep])
                prev_end, prev_car = start + n, float(sec["CarTime"].iloc[-1])
            duration = prev_end
            ax = np.zeros(round(duration * MOTION_FS) + 1)
            for start, part in zip(offsets, ax_parts, strict=True):
                i = round(start * MOTION_FS)
                ax[i : i + part.size] = part
            covariates = {
                "age": float(person.loc[pid, "Age"]),
                "mssq": float(person.loc[pid, "MSSQ"]),
                "gender": int(person.loc[pid, "Gender"]),
            }
            outcomes = {}
            if (pid, qcond) in done.groups:
                outcomes.update(_task_outcomes(done.get_group((pid, qcond))))
            if (pid, qcond) in tlx.index:
                outcomes["nasa_tlx"] = float(tlx.loc[(pid, qcond)])
            yield Session(
                dataset=self.info.id,
                participant=f"P{int(pid):02d}",
                session=label,
                ratings=Ratings(
                    t=np.concatenate(times), value=np.concatenate(values), scale="misc"
                ),
                motion_on=tuple(motion_on),
                duration=duration,
                motion=Motion.from_axes(
                    MOTION_FS,
                    ax=ax,
                    meta={"kind": "measured", "source": "OBD speed", "cutoff_hz": CUTOFF_HZ},
                ),
                condition={
                    "visual_condition": label,
                    "questionnaire_code": int(qcond),
                    "sections": SECTION_FACTORS[label],
                },
                covariates=covariates,
                outcomes=outcomes,
                stop_rating=STOP_RATING,
            )
