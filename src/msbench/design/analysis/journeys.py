"""Order of the journeys in a study folder.

The kit stores the date and the session id of a journey, and no period or sequence. The
analyses need both as fixed effects.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

KEYS = ["participant", "session"]
ID_TYPES = dict.fromkeys(KEYS, str)


def read_sessions(folder: Path) -> pd.DataFrame:
    """``sessions.csv`` with the period and the sequence of every journey.

    A session that was set up and never had an exposure is no journey.
    """
    sessions = pd.read_csv(folder / "sessions.csv", dtype=ID_TYPES)
    exposure = pd.read_csv(folder / "exposure.csv", dtype=ID_TYPES)
    return add_order(sessions.merge(exposure[KEYS].drop_duplicates(), on=KEYS))


def add_order(sessions: pd.DataFrame) -> pd.DataFrame:
    """Add the period, if the table has none, and the sequence.

    The period counts the journeys of a participant by date. Journeys of the same day follow
    the number at the end of their session id. A journey without data is not counted, so add
    the column if it took place. The sequence is the order of the conditions.
    """
    table = sessions.copy()
    if "period" not in table:
        table["period"] = _periods(table)
    ordered = table.sort_values("period").groupby("participant")["condition"]
    table["sequence"] = table["participant"].map(ordered.agg(" > ".join))
    return table


def _periods(table: pd.DataFrame) -> pd.Series:
    key = table[["participant"]].assign(date=pd.to_datetime(table["date"], format="ISO8601"))
    key[["name", "number"]] = table["session"].str.extract(r"^(.*?)(\d+)$")
    key["number"] = pd.to_numeric(key["number"])
    names = key.groupby(["participant", "date"])["name"].transform("nunique")
    unclear = key.duplicated(["participant", "date"], keep=False) & (
        key["number"].isna()
        | (names > 1)
        | key.duplicated(["participant", "date", "number"], keep=False)
    )
    unclear |= key.duplicated("participant", keep=False) & key["date"].isna()
    if unclear.any():
        people = ", ".join(sorted(key.loc[unclear, "participant"].unique()))
        raise ValueError(
            f"the dates and session ids give no order for the journeys of {people}; "
            "add the column period to sessions.csv"
        )
    ordered = key.sort_values(["participant", "date", "number"])
    return ordered.groupby("participant").cumcount() + 1
