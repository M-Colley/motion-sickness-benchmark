"""Ship motion and illness ratings on the SA Agulhas II, winter cruise 2022.

The polar research vessel SA Agulhas II sailed from Cape Town to the Antarctic
marginal ice zone and back from 11 to 31 July 2022 with 83 passengers.
Sixty-three passengers kept a paper diary with one illness rating per day. A
subset also reported in the Mariner 4.0 phone app at any time. This plug-in
uses the app responses, because only they carry a time of day. The motion
input is the motion sickness dose value (MSDV) that the authors computed from
the measured vertical acceleration for every 5 min at 56 locations on board.

Sources: the repository record (doi 10.25413/sun.24331114.v2) with its
Readme.pdf, and the data paper of Taylor, Bekker and Kruger (2025), Data in
Brief 60, 111598, doi 10.1016/j.dib.2025.111598. The related article (doi
10.1016/j.apergo.2024.104316) and the dissertation of Taylor (2023,
Stellenbosch University) could not be read. The plug-in downloads the MSDV
table, the app responses, the diaries and the readme. The position vectors
and the 700 MB acceleration archive of the record served the checks below
and are not downloaded.

Stated by the authors
---------------------
* App items: "Are you motion sick?", "Did you vomit?" and a slider for the
  illness rating with the guideline 0 "I feel all right", 1 "I feel slightly
  unwell", 2 "I feel quite ill", 3 "I feel absolutely dreadful" (data paper,
  Fig. 3 and Fig. 9). Participants could respond at any time. The app reminded
  them three times a day at ship mealtimes (breakfast 07h30 to 08h30, lunch
  11h30 to 12h30, dinner 18h30 to 20h00). Ship time was UTC+2. App time stamps
  are epoch milliseconds in UTC (data paper, section 4.5; Readme, 5.1.1).
* Location: the participant taps an NFC tag or picks an entry of a drop-down
  list, which shows "My cabin" in the published screenshot (data paper,
  Fig. 3).
* Dose: ``MSDV = sqrt(T) * rms(a_w)`` per 5 min acceleration file, with
  ``T`` = 5 min and ``a_w`` the W_f-weighted z acceleration (ISO 2631-1). The
  acceleration at a tag follows from rigid body kinematics and an array of
  accelerometers, sampled at 2048 Hz and decimated to 10 Hz (data paper,
  sections 4.3 and 4.4, Eq. 2). The feature of this plug-in inverts the
  equation: ``a_w rms = MSDV / sqrt(300 s)``.
* Sample: 15 passengers used the app, and all of them also kept a diary (data
  paper, section 4.5).

Verified on the files
---------------------
* Participants. The archive holds motion sickness files of 16 participants
  (8, 18, 19, 24, 25, 30, 32, 34, 38, 39, 40, 42, 48, 59, 75, 86) and location
  files of 14 of them (42 and 86 have none). Participant 38 is absent from the
  diary. The other 15 share their identifier with a diary participant: the
  daily maximum of the app rating and the diary rating of the same identifier
  correlate with Spearman 0.67 over 182 participant-days, against a mean of
  0.25 after permuting the identifiers.
* Clock of the MSDV table. The acceleration archive names every 5 min file
  with its start time and every run folder with a time 2 h later than its
  first file (41 of 43 folders; the other two start with files copied from
  the preceding run). The MSDV time stamps follow the folder clock. A row
  stamped ``T`` describes the file that starts at ``T`` minus 2 h minus 5 s:
  the W_f-weighted r.m.s. of the bridge accelerometer, recomputed for 14 files
  around the departure and the arrival, is 0.94 to 1.11 times the value in the
  column of the tag above the bridge for this pairing, and 0.16 to 3.8 times
  for a pairing shifted by one file. The 5 s are ignored. The first file and
  the partial last file of every run have no MSDV row, so consecutive rows are
  10 to 26 min apart at 43 places.
* Tag names. The app names a location by a number and a text, for example
  "73. Business Centre - Tag 2". The MSDV columns are named by deck and
  running number, for example ``NFC_D04_010``. Counting all tags from the top
  deck down (``_DECKS``) turns the number into the column name. This rule
  yields each of the 56 column names once, and 44 of the 46 named locations in
  the app files get a column. The two steering gear rooms, which hold
  accelerometers, get none. In "Position Vectors.xlsx" the chain locker room
  is then the foremost tag, the stern thruster the aftmost, Monkey Island the
  highest and the shaft line the lowest, and tags of one room lie within 19 m
  of each other.
* Device and server time stamps. In 457 of the 1616 rows the device time stamp
  is more than 2 min later than the server time stamp, by up to 18.6 days. The
  server time stamp is never more than 25 s later. Participant 24 has 12
  responses within 2 s of device time whose server time stamps spread over 17
  days. The server time stamp is therefore taken as the time of the response.
  Rows that repeat a server time stamp of the same participant are dropped
  (54 rows). The hour of the responses on the server clock plus 2 h peaks at
  8, 12 and 19 h, the mealtimes.

Processing choices
------------------
* Responses of a participant that follow each other within 60 s form one
  response and the last one counts. This merges 81 responses, 9 of which carry
  a rating that differs from the one kept.
* A session is one ship-time calendar day of one participant with at least
  two responses inside the motion record (11 July 13:19 to 31 July 07:08 ship
  time). The session clock starts at 00:00 ship time and ends at the last
  response of the day. The exposure continues across midnight, so the features
  and the motion-on interval start 6 h earlier (``t0`` = -6 h) and a model
  enters the day with the motion of the preceding evening. Six hours is the
  window over which the authors accumulate their equivalent dose (Taylor,
  Bekker and Kruger, "Human digital twins to inform ship design", IMDC 2024).
  The state of a model restarts at 18:00 of the preceding day, and habituation
  over the voyage is outside the session. Of 696 response rows, 666 are
  unique, 585 remain after merging, 580 lie inside the motion record and 528
  fall into the 138 sessions.
* Motion-on intervals. The ship is taken as at sea from the first to the last
  5 min window in which the median over all locations exceeds 0.015 m/s^2
  (22:17 on 11 July to 23:24 on 30 July ship time). The largest value
  alongside in Cape Town is 0.011 m/s^2. Inside this interval the motion
  counts as on, also in the ice, where the vertical acceleration falls to the
  level in port.
* A gap in the MSDV table holds the last value. Before the record starts the
  features are zero.
* Simulation step. A session spans up to 30 h and the input has one value per
  5 min. The benchmark simulates this dataset on a 60 s step (``SIM_STEP_S``),
  which shortens a run of the 20 entrants from 8.3 h to about 11 min. The
  input is averaged over each step, and a fitted time constant cannot fall
  below 60 s. Against a 1 s step the mean RMSE of an entrant changes by at
  most 0.001 in both protocols. The exception is ``leaky_dose|aw_z_rms`` with
  0.004 in ``lopo``: its fit has two solutions, a time constant at the lower
  bound and one near 2 h, and the optimiser reaches different ones on the two
  steps.

Assumptions that could not be verified
--------------------------------------
* The file clock is UTC and the folder and MSDV clock is ship time, UTC+2
  (``MSDV_UTC_OFFSET_S``). The authors do not state the time zone of the MSDV
  table. A PC on South African time that writes one name in UTC and one in
  local time explains the 2 h between the two clocks.
* The tag numbering rule is inferred from the two naming schemes. The open
  files contain no table that links them.
* A participant stays at the last reported location until the next report.
  Reports are sparse (median 20 per participant over the voyage).
* Cabin positions are not published. For "My cabin", for the steering gear
  rooms, for a raw tag identifier that participant 8 logged, before the first
  report and for the two participants without location file, the feature
  falls back to the median over all 56 locations. ``aw_z_rms_ship`` is this
  median in every window, so the two features differ only where a tag
  location is known. ``condition["location_share"]`` is that share of the
  session.
* Medication against motion sickness was common (see ``covariates``) and no
  dose times are recorded.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from ..dataset import Dataset, RemoteFile
from ..schema import DatasetInfo, Features, Ratings, Session

SHIP_UTC_OFFSET_S = 7200.0  # data paper: ship time was UTC + 2 h
MSDV_UTC_OFFSET_S = SHIP_UTC_OFFSET_S  # assumption: the MSDV clock is ship time
WINDOW_S = 300.0  # data paper: one MSDV per 5 min file, T = 5 min
DAY_S = 86400.0
WARMUP_S = 6 * 3600.0  # motion history that a session carries before its clock starts
PORT_LEVEL = 0.015  # m/s^2, above the largest ship median recorded alongside (0.011)
BURST_S = 60.0  # responses closer than this are one response
MIN_RATINGS = 2
SIM_STEP_S = 60.0  # step of the benchmark simulation, a fifth of the input interval
# (deck, number of NFC tags, numbers of the SVRG tags) from the top deck down. The number
# in an app location name counts the tags in this order (inferred, see module docstring).
_DECKS = (
    (10, 1, ()),
    (9, 0, (1,)),
    (8, 0, (2,)),
    (7, 22, (3,)),
    (6, 21, ()),
    (5, 16, ()),
    (4, 11, (4, 5, 6, 7)),
    (3, 10, (8,)),
    (2, 0, (9, 10, 11, 12, 13, 14)),
    (1, 0, (15,)),
)
_MEMBER = re.compile(r"Participant (\d+) (Location|Motion Sickness)\.txt$")
_NUMBER = r"^(\d+)\.\s"
_YES_NO = {"Yes": True, "No": False}
_FILES = "https://ndownloader.figshare.com/files"


def tag_columns() -> dict[int, str]:
    """MSDV column name for the number that leads an app location name."""
    names: list[str] = []
    for deck, n_nfc, svrg in _DECKS:
        names += [f"NFC_D{deck:02d}_{i:03d}" for i in range(1, n_nfc + 1)]
        names += [f"SVRG_D{deck:02d}_{i:03d}" for i in svrg]
    return dict(enumerate(names, start=1))


def last_of_bursts(t: np.ndarray, gap: float = BURST_S) -> np.ndarray:
    """Mask that keeps the last of every run of sorted times closer than ``gap``."""
    keep = np.ones(t.size, dtype=bool)
    keep[:-1] = np.diff(t) >= gap
    return keep


def _read_msdv(path: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Window start times (epoch seconds, UTC) and weighted r.m.s. acceleration per tag."""
    with zipfile.ZipFile(path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".txt"))
        table = pd.read_csv(zf.open(member))
    table.columns = [c.strip() for c in table.columns]
    stamp = pd.to_datetime(table.pop("Time"), format="%d-%b-%Y %H:%M:%S")
    t = (stamp - pd.Timestamp(0)).dt.total_seconds().to_numpy() - MSDV_UTC_OFFSET_S
    return t, table / np.sqrt(WINDOW_S)


def _read_app(path: Path) -> tuple[dict[int, pd.DataFrame], dict[int, pd.DataFrame]]:
    """Responses and location reports per participant, on the server clock, without repeats."""
    ratings: dict[int, pd.DataFrame] = {}
    locations: dict[int, pd.DataFrame] = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            match = _MEMBER.search(name)
            if not match:
                continue
            pid, kind = int(match[1]), match[2]
            columns = ["device", "server", "location"]
            if kind == "Motion Sickness":
                columns = ["device", "server", "rating", "sick", "vomit"]
            rows = pd.read_csv(zf.open(name), header=None, names=columns)
            rows = rows.drop_duplicates("server").sort_values("server", ignore_index=True)
            rows["t"] = rows["server"] / 1000.0
            (ratings if kind == "Motion Sickness" else locations)[pid] = rows
    return ratings, locations


def _read_covariates(path: Path) -> dict[int, dict[str, object]]:
    """Age, sex, history of sickness on ships and medication from the diary booklet."""
    with zipfile.ZipFile(path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".xlsx"))
        table = pd.read_excel(
            io.BytesIO(zf.read(member)), sheet_name="Participant details", header=1
        )
    out = {}
    for _, row in table.dropna(subset=["Participant ID"]).iterrows():
        age = pd.to_numeric(row["Age"], errors="coerce")
        out[int(row["Participant ID"])] = {
            "age": None if pd.isna(age) else float(age),
            "sex": None if pd.isna(row["Sex"]) else str(row["Sex"]).lower(),
            "sick_on_ships": _YES_NO.get(row["On ships"]),
            "medication_before_voyage": _YES_NO.get(row["Medication taken prior to voyage"]),
        }
    return out


class AgulhasWinter2022(Dataset):
    info = DatasetInfo(
        id="agulhas_winter2022",
        title="Ship motion and illness ratings on the SA Agulhas II, winter cruise 2022",
        citation=(
            "Taylor, N. C., Bekker, A., and Kruger, K. (2023). Ship Motion Measurements and "
            "Human Responses Captured on the SA Agulhas II - Winter Cruise 2022 (version 2). "
            "SUNScholarData. Described in Data in Brief 60, 111598 (2025)."
        ),
        url=(
            "https://scholardata.sun.ac.za/articles/dataset/Ship_Motion_Measurements_and_"
            "Human_Responses_Captured_on_the_SA_Agulhas_II_-_Winter_Cruise_2022/24331114/2"
        ),
        doi="10.25413/sun.24331114.v2",
        paper_doi="10.1016/j.dib.2025.111598",
        licence="CC BY 4.0",
        level="features",
        rating_scale="illness_rating",
        n_participants=16,
        setting="polar research vessel, 20-day voyage in the Southern Ocean, ratings in an app",
        notes=(
            "W_f-weighted r.m.s. vertical acceleration per 5 min (MSDV / sqrt(300 s)) at the "
            "last reported NFC tag location, self-initiated illness ratings. One session per "
            "participant and ship-time calendar day with at least two ratings; each session "
            "carries the 6 h of motion before its midnight (t0 = -6 h). Verified on the files: "
            "an MSDV row describes the 5 min block that starts at its time stamp, and the "
            "server time stamp is the response time. Not verified: the MSDV clock is taken as "
            "ship time (UTC+2), the link between app location names and MSDV columns is "
            "inferred from the numbering, a location is held until the next report, and cabins "
            "and unknown locations use the median over all locations. Responses within 60 s "
            "are merged. Medication was common and its timing is unknown. The benchmark "
            "simulates the sessions on a 60 s step, so fitted time constants are at least "
            "60 s."
        ),
        sim_step=SIM_STEP_S,
    )
    files = (
        RemoteFile(
            "computed_msdv.zip",
            f"{_FILES}/42989989",
            "9abd4d955dc7534e96fc1d5fe2789f11f07587ca3b990299748b44d02d357934",
        ),
        RemoteFile(
            "mariner_app_responses.zip",
            f"{_FILES}/44306789",
            "fb2bb12470e6023c4b1434deb75c4fcf55dd6f80c3148c37c8479a4ecd4e9845",
        ),
        RemoteFile(
            "daily_diaries.zip",
            f"{_FILES}/42989977",
            "dcb984304bd124e4d152b0069c7e5f6390ce8bd1726a8401500d18723d7c564f",
        ),
        RemoteFile(
            "readme.pdf",
            f"{_FILES}/42989980",
            "753940a3bd6fcb2c5d9998215065eef13b934e5b35063fe79eaf8baf142bbefd",
        ),
    )

    def load(self) -> Iterator[Session]:
        paths = self.fetch()
        t_win, table = _read_msdv(paths["computed_msdv.zip"])
        aw = table.to_numpy(dtype=float)
        aw_ship = np.median(aw, axis=1)
        column_index = {name: i for i, name in enumerate(table.columns)}
        tags = tag_columns()
        moving = np.flatnonzero(aw_ship > PORT_LEVEL)
        at_sea = (float(t_win[moving[0]]), float(t_win[moving[-1]] + WINDOW_S))
        record = (t_win[0], t_win[-1] + WINDOW_S)

        ratings, locations = _read_app(paths["mariner_app_responses.zip"])
        covariates = _read_covariates(paths["daily_diaries.zip"])
        no_diary = dict.fromkeys(next(iter(covariates.values())))
        rows_all = np.arange(t_win.size)

        for pid in sorted(ratings):
            # Column of the location in effect at the start of every window, -1 if unknown.
            located = np.full(t_win.size, -1)
            if pid in locations:
                reports = locations[pid]
                number = reports["location"].str.extract(_NUMBER)[0].astype(float)
                column = np.array(
                    [-1 if pd.isna(n) else column_index.get(tags.get(int(n)), -1) for n in number]
                )
                last = np.searchsorted(reports["t"].to_numpy(), t_win, side="right") - 1
                located = np.where(last >= 0, column[np.clip(last, 0, None)], -1)
            aw_own = np.where(located >= 0, aw[rows_all, np.clip(located, 0, None)], aw_ship)

            answers = ratings[pid]
            answers = answers[last_of_bursts(answers["t"].to_numpy())]
            answers = answers[(answers["t"] >= record[0]) & (answers["t"] < record[1])]
            day = np.floor((answers["t"] + SHIP_UTC_OFFSET_S) / DAY_S).astype(int)
            for d, rows in answers.groupby(day.to_numpy()):
                if len(rows) < MIN_RATINGS:
                    continue
                date = str(np.datetime64(int(d), "D"))
                midnight = d * DAY_S - SHIP_UTC_OFFSET_S
                t_rating = rows["t"].to_numpy() - midnight
                duration = float(np.ceil(t_rating[-1]))
                t0 = -WARMUP_S
                first = max(int(np.searchsorted(t_win, midnight + t0, side="right")) - 1, 0)
                stop = int(np.searchsorted(t_win, midnight + duration, side="right"))
                sel = slice(first, stop)
                t_feature = np.maximum(t_win[sel] - midnight, t0)
                on = (max(at_sea[0] - midnight, t0), min(at_sea[1] - midnight, duration))
                yield Session(
                    dataset=self.info.id,
                    participant=f"P{pid:02d}",
                    session=date,
                    ratings=Ratings(
                        t=t_rating, value=rows["rating"].to_numpy(), scale="illness_rating"
                    ),
                    motion_on=(on,) if on[1] > on[0] else (),
                    duration=duration,
                    features={
                        "aw_z_rms": Features(
                            t=t_feature,
                            value=aw_own[sel],
                            name="MSDV_5min / sqrt(300 s) at the last reported tag location",
                            unit="m/s^2",
                        ),
                        "aw_z_rms_ship": Features(
                            t=t_feature,
                            value=aw_ship[sel],
                            name="median over all tag locations of MSDV_5min / sqrt(300 s)",
                            unit="m/s^2",
                        ),
                    },
                    condition={
                        "date": date,
                        "location_share": float(np.mean(located[sel] >= 0)),
                    },
                    covariates=dict(covariates.get(pid, no_diary)),
                    outcomes={"vomited": bool((rows["vomit"] == "Yes").any())},
                    t0=t0,
                )
