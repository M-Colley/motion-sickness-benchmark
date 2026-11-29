"""Evaluation protocols.

All protocols hold out one participant at a time, so every score describes a
person the model has not seen.

``lopo``
    Leave-one-participant-out. Group parameters are estimated on the other
    participants and the held-out participant is predicted with no personal
    information.
``personal``
    As ``lopo``, plus one personal gain estimated from the held-out
    participant's other sessions. The predicted session itself is never used.
``forecast``
    As ``lopo``, plus a personal gain that is updated from the ratings of the
    running session up to the present. The prediction target lies a fixed
    horizon ahead and inside the same motion or rest phase. Three forecasts
    are scored: the gain-scaled model trajectory, the same trajectory anchored
    on the current rating (current rating plus the predicted change), and
    persistence (the current rating).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics
from .entrants import Entrant
from .fitting import Design, GroupFit, fit_gain, fit_group
from .schema import Session


@dataclass
class ProtocolResult:
    """Scores per held-out participant, the underlying predictions, and the fold fits."""

    scores: pd.DataFrame
    predictions: pd.DataFrame
    fits: pd.DataFrame


def _score(obs: np.ndarray, pred: np.ndarray, train_mean: float) -> dict[str, float]:
    mse_ref = float(np.mean((obs - train_mean) ** 2))
    mse = float(np.mean((pred - obs) ** 2))
    return {
        "rmse": metrics.rmse(obs, pred),
        "mae": metrics.mae(obs, pred),
        "bias": metrics.bias(obs, pred),
        "r": metrics.pearson(obs, pred),
        "ccc": metrics.ccc(obs, pred),
        "skill": 1.0 - mse / mse_ref if mse_ref > 0 else float("nan"),
        "n": float(obs.size),
    }


def run_protocols(
    entrant: Entrant,
    sessions: list[Session],
    protocols: tuple[str, ...] = ("lopo", "personal", "forecast"),
    horizons: tuple[float, ...] = (120.0, 300.0, 600.0),
    gain_prior_weight: float = 4.0,
    onset_threshold: float = 4.0,
    n_starts: int = 3,
    seed: int = 0,
    n_spread: int = 7,
) -> dict[str, ProtocolResult]:
    """Run the requested protocols for one entrant on one dataset.

    The group fit of each fold is shared by all protocols. An empty result
    means the entrant does not apply: too few participants, or a drive that is
    zero for every session (for example a vertical-only model on horizontal
    motion).
    """
    sessions = [s for s in sessions if entrant.applies_to(s) and s.ratings.n >= 2]
    participants = sorted({s.participant for s in sessions})
    if len(participants) < 3:
        return {}
    design = Design(entrant, sessions)
    if design.is_degenerate:
        return {}

    # One group fit per held-out participant, and the full prediction under it.
    folds: dict[str, tuple[GroupFit, float, np.ndarray]] = {}
    for p in participants:
        train = design.participant != p
        fit = fit_group(design, train, n_starts=n_starts, seed=seed, n_spread=n_spread)
        folds[p] = (fit, float(design.obs[train].mean()), design.predict(fit))
    fits = pd.DataFrame(
        [
            {"participant": p, "sse": f.sse, "n_train": f.n, **f.as_row()}
            for p, (f, _, _) in folds.items()
        ]
    )

    session_names = np.array([s.session for s in sessions], dtype=object)[design.row]
    results: dict[str, ProtocolResult] = {}

    if "lopo" in protocols:
        score_rows, pred_frames = [], []
        for p in participants:
            _, train_mean, pred = folds[p]
            test = design.participant == p
            score_rows.append(
                {"participant": p, **_score(design.obs[test], pred[test], train_mean)}
            )
            pred_frames.append(
                pd.DataFrame(
                    {
                        "participant": p,
                        "session": session_names[test],
                        "t": design.t[test],
                        "obs": design.obs[test],
                        "pred": pred[test],
                    }
                )
            )
        results["lopo"] = ProtocolResult(pd.DataFrame(score_rows), pd.concat(pred_frames), fits)

    n_sessions = {p: int(np.sum(design.session_participant == p)) for p in participants}
    if "personal" in protocols and min(n_sessions.values()) >= 2:
        score_rows, pred_frames = [], []
        for p in participants:
            _, train_mean, pred = folds[p]
            mine = design.participant == p
            personal = np.full(design.obs.size, np.nan)
            gains = np.full(design.obs.size, np.nan)
            for row in np.flatnonzero(design.session_participant == p):
                target = design.row == row
                others = mine & ~target
                gain = fit_gain(pred[others], design.obs[others])
                personal[target] = gain * pred[target]
                gains[target] = gain
            score_rows.append(
                {"participant": p, **_score(design.obs[mine], personal[mine], train_mean)}
            )
            pred_frames.append(
                pd.DataFrame(
                    {
                        "participant": p,
                        "session": session_names[mine],
                        "t": design.t[mine],
                        "obs": design.obs[mine],
                        "pred": personal[mine],
                        "gain": gains[mine],
                    }
                )
            )
        results["personal"] = ProtocolResult(pd.DataFrame(score_rows), pd.concat(pred_frames), fits)

    if "forecast" in protocols:
        rows = []
        for p in participants:
            _, _, pred = folds[p]
            for row in np.flatnonzero(design.session_participant == p):
                target = design.row == row
                rows += _forecast_session(
                    sessions[row],
                    design.t[target],
                    design.obs[target],
                    pred[target],
                    horizons,
                    gain_prior_weight,
                )
        pairs = pd.DataFrame(rows)
        score_rows = []
        if not pairs.empty:
            for (p, h), g in pairs.groupby(["participant", "horizon"]):
                onset = g[g["obs_now"] < onset_threshold]
                event = onset["obs"] >= onset_threshold
                score_rows.append(
                    {
                        "participant": p,
                        "horizon": h,
                        "mae": metrics.mae(g["obs"], g["pred"]),
                        "rmse": metrics.rmse(g["obs"], g["pred"]),
                        "mae_persistence": metrics.mae(g["obs"], g["obs_now"]),
                        "rmse_persistence": metrics.rmse(g["obs"], g["obs_now"]),
                        "mae_group": metrics.mae(g["obs"], g["pred_group"]),
                        "mae_anchored": metrics.mae(g["obs"], g["pred_anchored"]),
                        "onset_auc": metrics.auc(event, onset["pred"]),
                        "onset_auc_anchored": metrics.auc(event, onset["pred_anchored"]),
                        "onset_auc_persistence": metrics.auc(event, onset["obs_now"]),
                        "n": float(len(g)),
                    }
                )
        results["forecast"] = ProtocolResult(pd.DataFrame(score_rows), pairs, fits)
    return results


def _phase_id(session: Session, t: np.ndarray) -> np.ndarray:
    """Index of the motion or rest phase that each time falls into."""
    edges = sorted({e for interval in session.motion_on for e in interval})
    return np.searchsorted(np.asarray(edges), t, side="right")


def _forecast_session(
    session: Session,
    t: np.ndarray,
    obs: np.ndarray,
    base: np.ndarray,
    horizons: tuple[float, ...],
    prior_weight: float,
) -> list[dict[str, float]]:
    """All (now, now + horizon) rating pairs of a session with causal gain updates."""
    phase = _phase_id(session, t)
    rows = []
    for i in range(t.size):
        if t[i] < 0:
            continue
        past = t <= t[i]
        gain = fit_gain(base[past], obs[past], prior_weight=prior_weight)
        for h in horizons:
            j = np.flatnonzero(np.isclose(t, t[i] + h, atol=1.0))
            if j.size == 0 or phase[j[0]] != phase[i]:
                continue
            j = int(j[0])
            rows.append(
                {
                    "participant": session.participant,
                    "session": session.session,
                    "t_now": float(t[i]),
                    "horizon": float(h),
                    "moving": bool(phase[i] % 2 == 1),
                    "obs_now": float(obs[i]),
                    "obs": float(obs[j]),
                    "pred": float(gain * base[j]),
                    "pred_anchored": float(obs[i] + gain * (base[j] - base[i])),
                    "pred_group": float(base[j]),
                    "gain": float(gain),
                }
            )
    return rows
