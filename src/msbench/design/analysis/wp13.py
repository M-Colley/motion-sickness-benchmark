"""Pre-registered analysis of H1 (WP1.3 training, WP1.4 test).

Forecasters, each fitted on the WP1.3 journeys and applied to held-out
passengers on the routes of the other site (the WP2.3 control journeys):

``conflict``      Oman two-path model on the acceleration envelope (gain and
                  both time constants fitted).
``leaky_dose``    leaky dose of the same drive (gain and time constant fitted).
``elapsed_time``  baseline (b): exposure time ``a * T^p`` with a personal gain.
``current_rating`` baseline (a): the current rating.

The model forecasts update a personal gain from the ratings of the running
journey and predict the rating ``warning_min`` ahead, anchored on the current
rating (``msbench.protocols``). An alarm is raised when the score crosses a
threshold upwards. A journey with an onset (first MISC of ``onset_misc`` or
more) counts as warned if an alarm falls between ``h1.alarm_window_min`` and
``warning_min`` before the onset. Every other alarm before the onset is a
false alarm. Each method's threshold is chosen on the training journeys as
the one with the highest share of warned onsets at no more than
``max_false_alarms_per_30min`` false alarms per 30 min of monitored time.

H1 holds if, on the test journeys, the conflict forecast warns of more onsets
than both baselines (exact one-sided McNemar test on the onset journeys, level
``h1.alpha_one_sided``) and keeps the false-alarm limit. Decision point Q6 keeps the
conflict model only if its 2-min forecast error is lower than that of the
leaky dose with a personal gain.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import msmodels as ms
import numpy as np
import pandas as pd
from msmodels.accumulators import LeakyDose
from scipy import stats

from ...datasets.folder import FolderDataset
from ...entrants import Entrant, ModelSource, published_entrants
from ...fitting import Design, fit_group
from ...population import individual_oman_entrant
from ...protocols import _forecast_session
from ..planning import Planning

GAIN_PRIOR_WEIGHT = 4.0
METHODS = ("conflict", "leaky_dose", "elapsed_time", "current_rating")


def entrants() -> dict[str, Entrant]:
    amplitude = ModelSource(stage=ms.drives.AccelerationEnvelope(axes="xyz", tau=5.0), name="amp")
    oman = individual_oman_entrant()
    exposure = next(e for e in published_entrants(fs=1.0) if e.name == "baseline_exposure_time")
    return {
        "conflict": oman,
        "leaky_dose": Entrant(
            "leaky_dose|amplitude",
            amplitude,
            LeakyDose(gain=0.01, tau=600.0),
            fit=("gain", "tau"),
            link="identity",
            fs=1.0,
        ),
        "elapsed_time": exposure,
    }


def fit_forecasters(train, n_spread: int = 7, n_starts: int = 3) -> dict:
    """Group fit of every model forecaster on the training journeys."""
    everything = np.ones(sum(s.ratings.n for s in train), bool)
    return {
        method: (e, fit_group(Design(e, train), everything, n_starts=n_starts, n_spread=n_spread))
        for method, e in entrants().items()
    }


def score_table(train, test, plan: Planning, fits: dict, horizon: float) -> pd.DataFrame:
    """Scores at every rating time of every journey, for training and test journeys."""
    rows = []
    for method, (entrant, fit) in fits.items():
        for split, sessions in (("train", train), ("test", test)):
            design = Design(entrant, sessions)
            pred = design.predict(fit)
            for k, s in enumerate(sessions):
                mine = design.row == k
                pairs = _forecast_session(
                    s, design.t[mine], design.obs[mine], pred[mine], (horizon,), GAIN_PRIOR_WEIGHT
                )
                for r in pairs:
                    rows.append(
                        {
                            "split": split,
                            "participant": s.participant,
                            "session": s.session,
                            "method": method,
                            "t": r["t_now"],
                            "obs_now": r["obs_now"],
                            "obs_ahead": r["obs"],
                            "score": r["pred_anchored"],
                        }
                    )
    base = pd.DataFrame(rows)
    current = base[base.method == "conflict"].copy()
    current["method"] = "current_rating"
    current["score"] = current["obs_now"]
    return pd.concat([base, current], ignore_index=True)


def onsets(sessions, plan: Planning) -> pd.DataFrame:
    rows = []
    for s in sessions:
        hit = np.flatnonzero(s.ratings.value >= plan.h1.onset_misc)
        rows.append(
            {
                "participant": s.participant,
                "session": s.session,
                "onset_t": float(s.ratings.t[hit[0]]) if hit.size else np.nan,
                "end_t": float(s.ratings.t.max()),
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Monitored:
    """Scores of one method on one journey up to the onset or the end of the journey."""

    participant: str
    session: str
    t: np.ndarray
    score: np.ndarray
    onset: float
    """Time of the first rating at the onset level, NaN without an onset."""
    stop: float


def monitored(scores: pd.DataFrame, onset: pd.DataFrame) -> list[Monitored]:
    """Scores of one method, split by journey and cut at the onset."""
    out = []
    merged = scores.merge(onset, on=["participant", "session"]).sort_values("t", kind="stable")
    for (pid, sid), g in merged.groupby(["participant", "session"], sort=True):
        t_on, end = float(g["onset_t"].iloc[0]), float(g["end_t"].iloc[0])
        stop = t_on if np.isfinite(t_on) else end
        keep = (g["t"] < stop).to_numpy()
        t, score = g["t"].to_numpy()[keep], g["score"].to_numpy()[keep]
        out.append(Monitored(pid, sid, t, score, t_on, stop))
    return out


def evaluate(journeys: list[Monitored], n_onsets: int, theta: float, plan: Planning) -> dict:
    """Warned onsets and false alarms of one method at threshold ``theta``."""
    warn_s = plan.h1.warning_min * 60.0
    window_s = plan.h1.alarm_window_min * 60.0
    hits, false_alarms, minutes, per_journey = 0, 0, 0.0, []
    for j in journeys:
        above = j.score >= theta
        times = j.t[above & ~np.concatenate([[False], above[:-1]])]
        has_onset = bool(np.isfinite(j.onset))
        if has_onset:
            warned = bool(np.any((times >= j.onset - window_s) & (times <= j.onset - warn_s)))
            false_alarms += int(np.sum(times < j.onset - window_s))
        else:
            warned = False
            false_alarms += int(times.size)
        hits += warned
        minutes += j.stop / 60.0
        per_journey.append(
            {
                "participant": j.participant,
                "session": j.session,
                "onset": has_onset,
                "warned": warned,
            }
        )
    return {
        "onsets": n_onsets,
        "warned": hits,
        "hit_rate": hits / n_onsets if n_onsets else np.nan,
        "false_alarms": false_alarms,
        "fa_per_30min": false_alarms / (minutes / 30.0) if minutes > 0 else np.nan,
        "journeys": per_journey,
    }


def choose_threshold(
    journeys: list[Monitored], levels: np.ndarray, n_onsets: int, plan: Planning
) -> float:
    """Highest share of warned onsets with at most the allowed false alarms per 30 min.

    ``levels`` holds the candidate thresholds.
    """
    best, best_theta = -1.0, np.inf
    # Ascending thresholds: among equal hit rates the highest threshold wins.
    for theta in np.unique(np.round(levels, 2)):
        res = evaluate(journeys, n_onsets, theta, plan)
        if res["fa_per_30min"] <= plan.h1.max_false_alarms_per_30min and res["hit_rate"] >= best:
            best, best_theta = res["hit_rate"], float(theta)
    return best_theta


def mcnemar_one_sided(a: pd.Series, b: pd.Series) -> float:
    """Exact one-sided McNemar p value for 'a warns more often than b'."""
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    n = only_a + only_b
    return float(stats.binomtest(only_a, n, 0.5, alternative="greater").pvalue) if n else 1.0


def analyse(train_folder: Path, test_folder: Path, plan: Planning, n_spread: int = 7):
    train = FolderDataset(train_folder).sessions
    test = [
        s for s in FolderDataset(test_folder).sessions if s.condition.get("condition") == "control"
    ]
    return analyse_sessions(train, test, plan, fit_forecasters(train, n_spread=n_spread))


def analyse_sessions(train, test, plan: Planning, fits: dict):
    """H1 decision, scores and onsets from the training and the held-out journeys."""
    scores = score_table(train, test, plan, fits, plan.h1.warning_min * 60.0)
    on = {"train": onsets(train, plan), "test": onsets(test, plan)}
    out: dict[str, float] = {"n_train": len(train), "n_test": len(test)}
    warned = {}
    n_onsets = {split: int(table["onset_t"].notna().sum()) for split, table in on.items()}
    for m in METHODS:
        mine = scores[scores.method == m]
        split = {k: monitored(mine[mine.split == k], on[k]) for k in on}
        levels = mine.loc[mine.split == "train", "score"].to_numpy()
        theta = choose_threshold(split["train"], levels, n_onsets["train"], plan)
        res = evaluate(split["test"], n_onsets["test"], theta, plan)
        out.update(
            {
                f"{m}_theta": theta,
                f"{m}_hit_rate": res["hit_rate"],
                f"{m}_fa_per_30min": res["fa_per_30min"],
            }
        )
        j = pd.DataFrame(res["journeys"])
        warned[m] = j[j.onset].set_index(["participant", "session"])["warned"]
    out["test_onsets"] = n_onsets["test"]
    for b in ("current_rating", "elapsed_time"):
        out[f"p_conflict_vs_{b}"] = mcnemar_one_sided(warned["conflict"], warned[b])
    out["h1"] = bool(
        all(
            out[f"p_conflict_vs_{b}"] < plan.h1.alpha_one_sided
            for b in ("current_rating", "elapsed_time")
        )
        and out["conflict_fa_per_30min"] <= plan.h1.max_false_alarms_per_30min
    )
    test_scores = scores[scores.split == "test"]
    for m in ("conflict", "leaky_dose"):
        g = test_scores[test_scores.method == m]
        out[f"{m}_mae_2min"] = float(np.mean(np.abs(g["score"] - g["obs_ahead"])))
    out["q9_keep_conflict"] = bool(out["conflict_mae_2min"] < out["leaky_dose_mae_2min"])
    return out, scores, pd.concat([v.assign(split=k) for k, v in on.items()])
