"""Anticipatory auditory and vibrotactile cues on a linear sled (Reuten et al.).

Twenty-four participants, four sessions each, on two days at least 24 h apart.
One day held the two auditory sessions and the other day the two vibrotactile
sessions. Each day held one anticipatory and one control session in random
order. Each session exposed the seated participant, in an enclosed cabin without
outside vision, to 54 fore-aft displacements on a linear sled. Each
displacement had a raised-cosine profile, a peak-to-peak amplitude of 9 m, a
peak acceleration of 2.6 m/s^2 and a duration of 9 s. Displacement onsets were
12 to 20 s apart (uniform distribution), and the initial direction was forward
or backward with equal probability. A session lasted 15 min at most.

The cue announced the initial direction of the next displacement. Anticipatory
sessions presented it 1 s before motion onset. Control sessions presented it 2
to 6.5 s after motion onset, independent of the direction. Audio cues were
spoken Dutch words, vibrotactile cues were patterns on six seat actuators.

Ratings use the Motion Illness Symptoms Classification (MISC, 0 to 10). The
paper states one rating per minute, so ``t0`` to ``t15`` are 16 ratings 60 s
apart, where ``t0`` is the pre-test rating before the first displacement. The
protocol aborts a session when the participant rates MISC 6 or higher or asks
to stop. Missing values after the last rating mark the end of the session.
The files give no displacement time stamps. The motion is therefore not
reconstructed, and the session is exposure only.

Sources: preregistration https://doi.org/10.17605/OSF.IO/8FZU7 and the paper
Reuten et al. (2024), Vibration 7(4), 1266-1278, doi 10.3390/vibration7040065,
which cites the OSF project https://osf.io/tz7ca/ as its data repository. The
road-vehicle study by the same group (Transportation Research Part F, 2024) is
a different study and not part of this dataset.

Assumptions: the exposure interval ends at the time of the last rating. A
session that ran the full 15 min ends at ``t15``. For an aborted session the
true stop time lies at or after the last rating.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from ..dataset import Dataset, RemoteFile
from ..schema import DatasetInfo, Ratings, Session

RATING_INTERVAL_S = 60.0  # paper: MISC every 1 min
STOP_RATING = 6.0  # paper: session aborted at MISC >= 6
# stem -> (cue modality, cue timing)
SESSIONS = {
    "AA": ("audio", "anticipatory"),
    "AC": ("audio", "control"),
    "VA": ("vibrotactile", "anticipatory"),
    "VC": ("vibrotactile", "control"),
}
_OSF = "https://osf.io/download"


class ReutenCues(Dataset):
    info = DatasetInfo(
        id="reuten_cues",
        title="Mitigating motion sickness by anticipatory cues (linear sled)",
        citation=(
            "Reuten, A. J. C., Bos, J. E., Martens, M. H., Rausch, J., and Smeets, J. B. J. "
            "(2024). Mitigating Motion Sickness by Anticipatory Cues. Vibration 7(4), "
            "1266-1278. Data: OSF project tz7ca."
        ),
        url="https://osf.io/tz7ca/",
        doi="10.17605/OSF.IO/TZ7CA",
        paper_doi="10.3390/vibration7040065",
        licence="none stated (public OSF project)",
        level="exposure",
        rating_scale="misc",
        n_participants=24,
        setting="linear sled, 54 fore-aft displacements of 9 m, anticipatory or control cue",
        notes=(
            "MISC every 60 s, session aborted at MISC 6 or higher. Ratings only: motion on "
            "is assumed to end at the last rating, so the stop time of an aborted session "
            "is not known. Level 'exposure' tests accumulator dynamics on a unit drive and "
            "not the motion profile. The cue conditions are stored in `condition`."
        ),
    )
    files = (
        RemoteFile(
            "AA.csv",
            f"{_OSF}/e62pm",
            "58126dd5468db4b532d63915006777177973535048a704386e7cbd975a0913ea",
        ),
        RemoteFile(
            "AC.csv",
            f"{_OSF}/rvc35",
            "f70997f37a9367e6665b99c5465b838ceffa89deb5556fe591024178ef28071e",
        ),
        RemoteFile(
            "VA.csv",
            f"{_OSF}/2zdva",
            "60e698d47421e41c62506a4c01936b093c7263c7934f699ad801eb30b1f65464",
        ),
        RemoteFile(
            "VC.csv",
            f"{_OSF}/xsarv",
            "cd322775628f3791e47a1385ebe2f04d86bb513513613752ded64ae49864e293",
        ),
        RemoteFile(
            "ReadMe.txt",
            f"{_OSF}/kv3h9",
            "2fe17b7619b37afc8fad0aebdf0f6cb939878cba29a7351d669dbd8d682439d3",
        ),
    )

    def load(self) -> Iterator[Session]:
        paths = self.fetch()
        for stem, (modality, timing) in SESSIONS.items():
            table = pd.read_csv(paths[f"{stem}.csv"])
            cols = [c for c in table.columns if c.startswith("t") and c[1:].isdigit()]
            cols.sort(key=lambda c: int(c[1:]))
            for _, row in table.iterrows():
                values = row[cols].to_numpy(dtype=float)
                valid = np.flatnonzero(np.isfinite(values))
                if valid.size == 0:
                    continue
                times = np.arange(len(cols)) * RATING_INTERVAL_S
                end = float(times[valid.max()])
                yield Session(
                    dataset=self.info.id,
                    participant=f"P{int(row['ID']):02d}",
                    session=stem,
                    ratings=Ratings(t=times, value=values, scale="misc"),
                    motion_on=((0.0, end),),
                    duration=end,
                    condition={
                        "cue_modality": modality,
                        "cue_timing": timing,
                        "order": int(row["Number"]),
                    },
                    stop_rating=STOP_RATING,
                )
