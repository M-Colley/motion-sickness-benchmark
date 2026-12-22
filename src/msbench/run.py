"""Benchmark orchestration: entrants x datasets x protocols, written to tidy CSV files."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .dataset import Dataset, get_dataset
from .entrants import Entrant, default_sources, published_entrants, structure_entrants
from .protocols import run_protocols

SCORE_COLUMNS = ("rmse", "mae", "bias", "r", "ccc", "skill")
FORECAST_COLUMNS = (
    "mae",
    "mae_anchored",
    "mae_group",
    "mae_persistence",
    "rmse",
    "rmse_persistence",
    "onset_auc",
    "onset_auc_anchored",
    "onset_auc_persistence",
)


def entrants_for(dataset: Dataset, tiers: tuple[str, ...]) -> list[Entrant]:
    """Entrants that can run on the dataset, by tier (``published``, ``structure``).

    The baselines and the fitted structures simulate on the step that the
    dataset declares in ``DatasetInfo.sim_step``.
    """
    sessions = dataset.sessions
    fs = 1.0 / dataset.info.sim_step
    out: list[Entrant] = []
    if "published" in tiers:
        out += published_entrants(dataset.info.rating_scale, fs=fs)
    if "structure" in tiers:
        out += structure_entrants(default_sources(sessions), fs=fs)
    return [e for e in out if any(e.applies_to(s) for s in sessions)]


REFERENCE = "baseline_clock"
TIERS = ("published", "structure", "automl")


def _interval(values: np.ndarray) -> tuple[float, float, float]:
    lo, hi = metrics.bootstrap_ci(values)
    return float(values.mean()), lo, hi


def paired_columns(
    scores: pd.DataFrame,
    group: list[str],
    col: str,
    identity: tuple[str, ...],
    reference: str | None = REFERENCE,
    reference_col: str | None = None,
) -> pd.DataFrame:
    """Paired comparisons of every entrant within each group (dataset, protocol, ...).

    A difference is taken per participant, over the participants that both entrants
    cover, so it has a far narrower interval than the comparison of two marginal
    intervals. Per entrant the result holds:

    ``d_ref``: mean difference in ``col`` to the ``reference`` entrant (or, with
    ``reference_col``, to that column of the same row), with a bootstrap interval
    over participants. ``d_best``: the same against the entrant with the lowest
    mean ``col`` among those that cover all participants of the group.
    ``same_as``: the first entrant (by mean ``col``, then name) whose
    per-participant ``identity`` scores are identical, so that the leaderboard can
    show entrants with the same predictions in one row.
    """
    rows = []
    for key, g in scores.groupby(group, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        wide = {
            c: g.pivot_table(index="participant", columns="entrant", values=c) for c in identity
        }
        main = g.pivot_table(index="participant", columns="entrant", values=col)
        # Mean errors over fewer participants are not comparable, so these entrants come last.
        n = main.count()
        order = sorted(main.columns, key=lambda e: (n[e] < n.max(), main[e].mean(), e))
        best = order[0]
        representative: dict[str, str] = {}
        for e in order:
            for r in dict.fromkeys(representative.values()):
                same = all(
                    wide[c][e].notna().equals(wide[c][r].notna())
                    and np.allclose(wide[c][e].dropna(), wide[c][r].dropna(), rtol=0, atol=1e-9)
                    for c in identity
                )
                if same:
                    representative[e] = r
                    break
            else:
                representative[e] = e
        for e in order:
            row = dict(zip(group, key, strict=True)) | {"entrant": e}
            if reference_col is not None:
                ref = g[g.entrant == e].set_index("participant")[reference_col]
                d = (main[e] - ref.reindex(main.index)).dropna().to_numpy()
            elif reference is not None and reference in main:
                d = (main[e] - main[reference]).dropna().to_numpy()
            else:
                d = np.array([])
            if d.size:
                row["d_ref"], row["d_ref_lo"], row["d_ref_hi"] = _interval(d)
            d = (main[e] - main[best]).dropna().to_numpy()
            row["d_best"], row["d_best_lo"], row["d_best_hi"] = _interval(d)
            row["same_as"] = "" if representative[e] == e else representative[e]
            rows.append(row)
    return pd.DataFrame(rows)


def summarise(scores: pd.DataFrame, columns: tuple[str, ...], by: list[str]) -> pd.DataFrame:
    """Mean over held-out participants with a bootstrap interval."""
    rows = []
    for key, g in scores.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key, strict=True))
        row["n_participants"] = g["participant"].nunique()
        for col in columns:
            if col not in g:
                continue
            row[col] = float(g[col].mean())
            row[f"{col}_lo"], row[f"{col}_hi"] = metrics.bootstrap_ci(g[col].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def run_benchmark(
    dataset_names: list[str],
    out_dir: Path,
    tiers: tuple[str, ...] = ("published", "structure"),
    protocols: tuple[str, ...] = ("lopo", "personal", "forecast"),
    only: list[str] | None = None,
    n_starts: int = 3,
    seed: int = 0,
    verbose: bool = True,
    n_spread: int = 7,
) -> dict[str, pd.DataFrame]:
    """Run the benchmark and write per-participant scores, summaries and fits."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores, forecasts, fits, predictions = [], [], [], []

    def collect(results: dict, meta: dict, t_start: float) -> None:
        for pname, res in results.items():
            if res.scores.empty:
                continue
            target = forecasts if pname == "forecast" else scores
            target.append(res.scores.assign(protocol=pname, **meta))
            if pname != "forecast":
                predictions.append(res.predictions.assign(protocol=pname, **meta))
        if results:
            first = next(iter(results.values()))
            fits.append(first.fits.assign(**meta))
        if verbose:
            lopo = results.get("lopo")
            msg = f"{lopo.scores['rmse'].mean():.3f}" if lopo is not None else "n/a"
            print(
                f"[{meta['dataset']}] {meta['entrant']:44s} lopo rmse {msg:>6s}  "
                f"({time.time() - t_start:5.1f} s)",
                flush=True,
            )

    for dname in dataset_names:
        dataset = get_dataset(dname)
        sessions = dataset.sessions
        for entrant in entrants_for(dataset, tiers):
            if only and not any(token in entrant.name for token in only):
                continue
            t_start = time.time()
            results = run_protocols(
                entrant,
                sessions,
                protocols=protocols,
                n_starts=n_starts,
                seed=seed,
                n_spread=n_spread,
            )
            meta = {
                "dataset": dname,
                "entrant": entrant.name,
                "family": entrant.family,
                "n_group_params": entrant.n_group_params,
            }
            collect(results, meta, t_start)
        if "automl" in tiers and (not only or any(token in "autogluon_tabular" for token in only)):
            from .automl import FAMILY, NAME, run_autogluon

            t_start = time.time()
            results = run_autogluon(dataset, protocols=protocols, seed=seed)
            # -1: the AutoML baseline is no parametric entrant, see automl.py
            collect(
                results,
                {"dataset": dname, "entrant": NAME, "family": FAMILY, "n_group_params": -1},
                t_start,
            )

    tables: dict[str, pd.DataFrame] = {}
    by = ["dataset", "protocol", "entrant", "family", "n_group_params"]
    if scores:
        tables["scores"] = pd.concat(scores, ignore_index=True)
        summary = summarise(tables["scores"], SCORE_COLUMNS, by)
        paired = paired_columns(
            tables["scores"], ["dataset", "protocol"], "rmse", ("rmse", "mae", "r")
        )
        tables["summary"] = summary.merge(
            paired, on=["dataset", "protocol", "entrant"]
        ).sort_values(["dataset", "protocol", "rmse"], ignore_index=True)
    if forecasts:
        tables["forecast_scores"] = pd.concat(forecasts, ignore_index=True)
        summary = summarise(tables["forecast_scores"], FORECAST_COLUMNS, [*by, "horizon"])
        paired = paired_columns(
            tables["forecast_scores"],
            ["dataset", "horizon"],
            "mae_anchored",
            ("mae_anchored", "mae"),
            reference=None,
            reference_col="mae_persistence",
        )
        tables["forecast_summary"] = summary.merge(
            paired, on=["dataset", "horizon", "entrant"]
        ).sort_values(["dataset", "horizon", "mae_anchored"], ignore_index=True)
    if fits:
        tables["fits"] = pd.concat(fits, ignore_index=True)
    if predictions:
        tables["predictions"] = pd.concat(predictions, ignore_index=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False, float_format="%.6g")
    return tables
