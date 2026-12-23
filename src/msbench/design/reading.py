"""Reading outcomes from task events.

Event log columns (``task/<participant>__<session>.csv`` of the kit):
``t, event, page_id, q_id, choice, correct, words, read_s``. Events are
``page_shown``, ``page_done`` and ``answer``. ``read_s`` holds the seconds that the
tablet counted for a completed page. The tablet does not count paused time. Logs of
older kit versions lack this column.

* Words per minute: words of the completed pages divided by the time spent on
  them, without pauses.
* Accuracy: share of answered questions that were correct.
* Comprehension-weighted reading speed: words per minute times accuracy.
* Usable reading time (the proposal's productive travel time for reading): the time
  from exposure start until the accuracy of the last ``window`` answers falls below
  ``threshold``, or until symptoms stop the exposure. Without either event the time is
  censored at the exposure end.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

EVENT_COLUMNS = ("t", "event", "page_id", "q_id", "choice", "correct", "words", "read_s")


def _completed_pages(
    ev: pd.DataFrame, pauses: Sequence[tuple[float, float]]
) -> tuple[list[float], list[float]]:
    """Words and reading seconds of every completed page.

    A page can come up twice, because the tablet app starts the text again after a restart.
    Each ``page_done`` therefore belongs to the last ``page_shown`` of its page.
    """
    counted = ev["read_s"].astype(float) if "read_s" in ev else pd.Series(np.nan, index=ev.index)
    shown: dict[str, float] = {}
    words, seconds = [], []
    columns = (ev["event"], ev["page_id"], ev["t"], ev["words"].astype(float), counted)
    for event, page, t, n_words, read_s in zip(*(c.tolist() for c in columns), strict=True):
        if event == "page_shown":
            shown[page] = t
        elif event == "page_done" and page in shown:
            begin = shown.pop(page)
            if np.isnan(read_s):
                paused = sum(max(min(t, stop) - max(begin, start), 0.0) for start, stop in pauses)
                read_s = t - begin - paused
            words.append(n_words)
            seconds.append(read_s)
    return words, seconds


def summarise_task(
    events: pd.DataFrame,
    start: float,
    end: float,
    stopped: bool,
    threshold: float = 0.70,
    window: int = 5,
    pauses: Sequence[tuple[float, float]] = (),
) -> dict[str, float]:
    """Reading outcomes of one exposure from its event log.

    ``pauses`` lists start and end of the pauses on the clock of the log. It is needed for
    pages without ``read_s``.
    """
    ev = events[(events["t"] >= start) & (events["t"] <= end)].sort_values("t", kind="stable")
    page_words, page_seconds = _completed_pages(ev, pauses)
    words = float(np.nansum(page_words))
    minutes = sum(page_seconds) / 60.0
    answers = (ev["event"] == "answer").to_numpy()
    correct = ev["correct"].to_numpy()[answers].astype(float)
    n_q = int(correct.size)
    accuracy = float(correct.mean()) if n_q else float("nan")
    wpm = words / minutes if minutes > 0 else float("nan")
    usable, event = end - start, bool(stopped)
    if n_q >= window:
        rolling = np.convolve(correct, np.ones(window), mode="valid") / window
        below = np.flatnonzero(rolling < threshold)
        if below.size:
            last = below[0] + window - 1  # the answer that completes the first low run
            usable, event = float(ev["t"].to_numpy()[answers][last]) - start, True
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


def chance_of_early_end(
    accuracy: float, n_questions: int, threshold: float = 0.70, window: int = 5
) -> float:
    """Probability that usable reading time ends although the reader never gets worse.

    A reader who answers every question correctly with probability ``accuracy`` still has
    runs of wrong answers. The function returns the exact probability that the share of
    correct answers falls below ``threshold`` in any run of ``window`` answers.
    """
    # P[state]: no window has failed so far, and the bits of state are the last answers.
    alive = {(): 1.0}
    for _ in range(n_questions):
        new: dict[tuple[int, ...], float] = {}
        for state, p in alive.items():
            for correct, q in ((1, accuracy), (0, 1.0 - accuracy)):
                last = (*state, correct)
                if len(last) == window and sum(last) / window < threshold:
                    continue
                key = last[-(window - 1) :] if window > 1 else ()
                new[key] = new.get(key, 0.0) + p * q
        alive = new
    return 1.0 - sum(alive.values())
