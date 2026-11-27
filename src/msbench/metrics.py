"""Error and agreement metrics."""

from __future__ import annotations

import numpy as np


def rmse(obs: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(obs)) ** 2)))


def mae(obs: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(obs))))


def bias(obs: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(pred) - np.asarray(obs)))


def pearson(obs: np.ndarray, pred: np.ndarray) -> float:
    obs, pred = np.asarray(obs, dtype=float), np.asarray(pred, dtype=float)
    if obs.size < 3 or np.std(obs) == 0.0 or np.std(pred) == 0.0:
        return float("nan")
    return float(np.corrcoef(obs, pred)[0, 1])


def ccc(obs: np.ndarray, pred: np.ndarray) -> float:
    """Lin's concordance correlation coefficient."""
    obs, pred = np.asarray(obs, dtype=float), np.asarray(pred, dtype=float)
    if obs.size < 3:
        return float("nan")
    cov = np.mean((obs - obs.mean()) * (pred - pred.mean()))
    denom = obs.var() + pred.var() + (obs.mean() - pred.mean()) ** 2
    return float(2.0 * cov / denom) if denom > 0 else float("nan")


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve by the rank-sum formula. NaN if one class is absent."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(scores.size)
    sorted_scores = scores[order]
    # average ranks for ties
    i = 0
    while i < scores.size:
        j = i
        while j + 1 < scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-participant values."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
