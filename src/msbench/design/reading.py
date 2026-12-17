"""Reading outcomes from task events.

Event log columns (``task/<participant>__<session>.csv`` of the kit):
``t, event, page_id, q_id, choice, correct, words``. Events are
``page_shown``, ``page_done`` and ``answer``.

* Words per minute: words of the completed pages divided by the time spent on
  them.
* Accuracy: share of answered questions that were correct.
* Comprehension-weighted reading speed: words per minute times accuracy.
* Usable reading time (the proposal's productive travel time for reading): the time
  from exposure start until the accuracy of the last ``window`` answers falls below
  ``threshold``, or until symptoms stop the exposure. Without either event the time is
  censored at the exposure end.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_COLUMNS = ("t", "event", "page_id", "q_id", "choice", "correct", "words")


def summarise_task(
    events: pd.DataFrame,
    start: float,
    end: float,
    stopped: bool,
    threshold: float = 0.70,
    window: int = 5,
) -> dict[str, float]:
    """Reading outcomes of one exposure from its event log."""
    ev = events[(events["t"] >= start) & (events["t"] <= end)].sort_values("t", kind="stable")
    shown = ev[ev["event"] == "page_shown"].set_index("page_id")["t"]
    done = ev[ev["event"] == "page_done"].set_index("page_id")
    pages = done.index.intersection(shown.index)
    words = float(done.loc[pages, "words"].sum())
    minutes = float((done.loc[pages, "t"] - shown.loc[pages]).sum()) / 60.0
    answers = ev[ev["event"] == "answer"]
    correct = answers["correct"].astype(float).to_numpy()
    n_q = int(correct.size)
    accuracy = float(correct.mean()) if n_q else float("nan")
    wpm = words / minutes if minutes > 0 else float("nan")
    usable, event = end - start, bool(stopped)
    if n_q >= window:
        rolling = pd.Series(correct).rolling(window).mean().to_numpy()
        below = np.flatnonzero(rolling < threshold)
        if below.size:
            usable, event = float(answers["t"].iloc[below[0]]) - start, True
    return {
        "words": words,
        "reading_min": minutes,
        "wpm": wpm,
        "n_questions": n_q,
        "n_correct": int(correct.sum()),
        "accuracy": accuracy,
        "crs": wpm * accuracy if n_q else float("nan"),
        "usable_time_s": usable,
        "usable_event": int(event),
    }
