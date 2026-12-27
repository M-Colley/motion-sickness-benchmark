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
    Participants with a single session are not scored.
``forecast``
    As ``lopo``, plus a personal gain that is updated from the ratings of the
    running session up to the present. The prediction target lies a fixed
    horizon ahead. A pair of current and target rating counts if the motion
    does not switch on or off between them. A rating at the moment of a switch
    is thus a target of the phase before it and a start for the phase after
    it. Three forecasts are scored: the gain-scaled model trajectory, the same
    trajectory anchored on the current rating (current rating plus the
    predicted change), and persistence (the current rating).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics
from .entrants import Entrant
from .fitting import Design, fit_gain, fit_group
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
    folds: dict[str, tuple[float, np.ndarray]] = {}
    fit_rows = []
    for p in participants:
        train = design.participant != p
        fit = fit_group(design, train, n_starts=n_starts, seed=seed, n_spread=n_spread)
        folds[p] = (float(design.obs[train].mean()), design.predict(fit))
        fit_rows.append({"participant": p, "sse": fit.sse, "n_train": fit.n, **fit.as_row()})
    return score_folds(
        design,
        sessions,
        folds,
        pd.DataFrame(fit_rows),
        protocols=protocols,
        horizons=horizons,
        gain_prior_weight=gain_prior_weight,
        onset_threshold=onset_threshold,
    )


@dataclass(frozen=True)
class RatingTable:
    """Every rating of a list of sessions, stacked in session order.

    It carries the same rating arrays as ``Design``, without a drive signal, so
    that entrants which are no accumulator (for example the AutoML baseline) can
    be scored by ``score_folds``.
    """

    row: np.ndarray
    t: np.ndarray
    obs: np.ndarray
    participant: np.ndarray
    session_participant: np.ndarray

    @classmethod
    def from_sessions(cls, sessions: list[Session]) -> RatingTable:
        return cls(
            row=np.concatenate([np.full(s.ratings.n, i) for i, s in enumerate(sessions)]),
            t=np.concatenate([s.ratings.t for s in sessions]),
            obs=np.concatenate([s.ratings.value for s in sessions]),
            participant=np.concatenate(
                [np.full(s.ratings.n, s.participant, dtype=object) for s in sessions]
            ),
            session_participant=np.array([s.participant for s in sessions], dtype=object),
        )


def score_folds(
    table: Design | RatingTable,
    sessions: list[Session],
    folds: dict[str, tuple[float, np.ndarray]],
    fits: pd.DataFrame,
    protocols: tuple[str, ...] = ("lopo", "personal", "forecast"),
    horizons: tuple[float, ...] = (120.0, 300.0, 600.0),
    gain_prior_weight: float = 4.0,
    onset_threshold: float = 4.0,
) -> dict[str, ProtocolResult]:
    """Score the fold predictions of one entrant under every requested protocol.

    ``folds`` maps each held-out participant to the mean rating of the training
    participants and a prediction for every rating of ``table``. Only the rows of
    the held-out participant are read, so other rows may hold NaN.
    """
    participants = sorted(folds)
    session_names = np.array([s.session for s in sessions], dtype=object)[table.row]
    results: dict[str, ProtocolResult] = {}

    if "lopo" in protocols:
        score_rows, pred_frames = [], []
        for p in participants:
            train_mean, pred = folds[p]
            test = table.participant == p
            score_rows.append({"participant": p, **_score(table.obs[test], pred[test], train_mean)})
            pred_frames.append(
                pd.DataFrame(
                    {
                        "participant": p,
                        "session": session_names[test],
                        "t": table.t[test],
                        "obs": table.obs[test],
                        "pred": pred[test],
                    }
                )
            )
        results["lopo"] = ProtocolResult(pd.DataFrame(score_rows), pd.concat(pred_frames), fits)

    repeated = [p for p in participants if np.sum(table.session_participant == p) >= 2]
    if "personal" in protocols and repeated:
        score_rows, pred_frames = [], []
        for p in repeated:
            train_mean, pred = folds[p]
            mine = table.participant == p
            personal = np.full(table.obs.size, np.nan)
            gains = np.full(table.obs.size, np.nan)
            for row in np.flatnonzero(table.session_participant == p):
                target = table.row == row
                others = mine & ~target
                gain = fit_gain(pred[others], table.obs[others])
                personal[target] = gain * pred[target]
                gains[target] = gain
            score_rows.append(
                {"participant": p, **_score(table.obs[mine], personal[mine], train_mean)}
            )
            pred_frames.append(
                pd.DataFrame(
                    {
                        "participant": p,
                        "session": session_names[mine],
                        "t": table.t[mine],
                        "obs": table.obs[mine],
                        "pred": personal[mine],
                        "gain": gains[mine],
                    }
                )
            )
        results["personal"] = ProtocolResult(pd.DataFrame(score_rows), pd.concat(pred_frames), fits)

    if "forecast" in protocols:
        rows = []
        for p in participants:
            _, pred = folds[p]
            for row in np.flatnonzero(table.session_participant == p):
                target = table.row == row
                rows += _forecast_session(
                    sessions[row],
                    table.t[target],
                    table.obs[target],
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


def _phase_id(session: Session, t: np.ndarray, side: str) -> np.ndarray:
    """Index of the motion or rest phase that each time falls into.

    A time at a switch of the motion falls into the phase before it with
    ``side="left"`` and into the phase after it with ``side="right"``.
    Intervals that touch or overlap are one motion phase.
    """
    edges: list[float] = []
    for start, stop in sorted(session.motion_on):
        if edges and start <= edges[-1]:
            edges[-1] = max(edges[-1], stop)
        else:
            edges += [start, stop]
    return np.searchsorted(np.asarray(edges), t, side=side)


def _forecast_session(
    session: Session,
    t: np.ndarray,
    obs: np.ndarray,
    base: np.ndarray,
    horizons: tuple[float, ...],
    prior_weight: float,
) -> list[dict[str, float]]:
    """All (now, now + horizon) rating pairs of a session with causal gain updates."""
    phase_now = _phase_id(session, t, side="right")
    phase_target = _phase_id(session, t, side="left")
    rows = []
    for i in range(t.size):
        if t[i] < 0:
            continue
        past = slice(np.searchsorted(t, t[i], side="right"))
        gain = fit_gain(base[past], obs[past], prior_weight=prior_weight)
        for h in horizons:
            # The rating times are sorted, so a bisection finds the first one within the
            # tolerance of np.isclose with atol = 1 s.
            target = t[i] + h
            tol = 1.0 + 1e-5 * target
            j = np.searchsorted(t, target - tol)
            if j == t.size or t[j] > target + tol or phase_target[j] != phase_now[i]:
                continue
            rows.append(
                {
                    "participant": session.participant,
                    "session": session.session,
                    "t_now": float(t[i]),
                    "horizon": float(h),
                    "moving": bool(phase_now[i] % 2 == 1),
                    "obs_now": float(obs[i]),
                    "obs": float(obs[j]),
                    "pred": float(gain * base[j]),
                    "pred_anchored": float(obs[i] + gain * (base[j] - base[i])),
                    "pred_group": float(base[j]),
                    "gain": float(gain),
                }
            )
    return rows
