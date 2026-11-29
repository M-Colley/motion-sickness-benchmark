"""Benchmark orchestration: entrants x datasets x protocols, written to tidy CSV files."""

from __future__ import annotations

import time
from pathlib import Path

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
                    f"[{dname}] {entrant.name:44s} lopo rmse {msg:>6s}  "
                    f"({time.time() - t_start:5.1f} s)",
                    flush=True,
                )

    tables: dict[str, pd.DataFrame] = {}
    by = ["dataset", "protocol", "entrant", "family", "n_group_params"]
    if scores:
        tables["scores"] = pd.concat(scores, ignore_index=True)
        tables["summary"] = summarise(tables["scores"], SCORE_COLUMNS, by).sort_values(
            ["dataset", "protocol", "rmse"], ignore_index=True
        )
    if forecasts:
        tables["forecast_scores"] = pd.concat(forecasts, ignore_index=True)
        tables["forecast_summary"] = summarise(
            tables["forecast_scores"], FORECAST_COLUMNS, [*by, "horizon"]
        ).sort_values(["dataset", "horizon", "mae"], ignore_index=True)
    if fits:
        tables["fits"] = pd.concat(fits, ignore_index=True)
    if predictions:
        tables["predictions"] = pd.concat(predictions, ignore_index=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False, float_format="%.6g")
    return tables
