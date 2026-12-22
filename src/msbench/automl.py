"""AutoML baseline: AutoGluon-Tabular on the inputs that the fitted entrants receive.

The baseline tests whether a generic regressor predicts a held-out participant
better than the accumulator entrants when it gets the same information. Each
rating becomes one row of a table. The features describe the time course of every
drive source of the dataset up to the time of the rating: the sources of
``default_sources`` plus the clock. Per source they are the current value, the
integral since the start of the session, and two leaky integrals with time
constants of 60 s and 600 s. Participant identity, condition labels and
questionnaire scores are no features, because the accumulator entrants do not see
them either.

Every feature uses the input strictly before the time of the rating. Three
datasets stop the motion when a participant reports the stop rating, so the
rating taken at the moment of the stop always equals the stop rating. A feature
that included the input at that moment would show that the motion has just
stopped and would hand the outcome to the regressor. The accumulator entrants
are causal in the same sense: the state at the time of a rating does not depend
on the input at that time.

AutoGluon is fitted once per held-out participant with the ``medium_quality``
preset and without a time limit, so the set of trained models does not depend on
the speed of the machine. Inside each fold, a fifth of the training participants
(at least two) is held out as tuning data for early stopping and ensemble weights,
and the models are then refitted on all training participants. The fold
predictions enter ``score_folds`` like those of a group fit, so the personal and
forecast protocols apply the same personal gain as for every other entrant.

Needs the ``automl`` extra: ``pip install -e ".[automl]"``. AutoGluon 1.6
supports Python up to 3.13 and pandas below 2.4.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .dataset import Dataset
from .entrants import ClockSource, Source, default_sources
from .protocols import ProtocolResult, RatingTable, score_folds
from .schema import Session

NAME = "autogluon_tabular"
FAMILY = "automl"
TAUS = (60.0, 600.0)
PRESETS = "medium_quality"
TUNING_SHARE = 0.2


def leaky_integral(x: np.ndarray, fs: float, tau: float) -> np.ndarray:
    """Exact solution of ``dy/dt = x - y / tau`` at the grid times.

    ``x[n]`` is held over the step from grid time ``n`` to ``n + 1``, so ``y[n]``
    depends on ``x[:n]`` only.
    """
    a = np.exp(-1.0 / (fs * tau))
    y = lfilter([tau * (1.0 - a)], [1.0, -a], x)
    return np.concatenate([[0.0], y[:-1]])


def value_before(x: np.ndarray, grid: np.ndarray, t: np.ndarray, fs: float) -> np.ndarray:
    """Input of the step that ends at or after ``t`` and starts before it."""
    i = np.ceil((t - grid[0]) * fs - 1e-9).astype(int) - 1
    return x[np.clip(i, 0, x.size - 1)]


def feature_table(sessions: list[Session], sources: dict[str, Source], fs: float) -> pd.DataFrame:
    """One row per rating, in the row order of ``RatingTable.from_sessions``."""
    sources = {"clock": ClockSource(), **sources}
    frames = []
    for s in sessions:
        grid = s.time_grid(fs)
        cols: dict[str, np.ndarray] = {}
        for name, source in sources.items():
            if getattr(source, "feature", "") and source.feature not in s.features:
                for suffix in ("value", "integral", *(f"leaky{tau:g}" for tau in TAUS)):
                    cols[f"{name}:{suffix}"] = np.full(s.ratings.n, np.nan)
                continue
            x = source.signal(s, fs)
            if name != "clock":  # the clock input is always 1
                cols[f"{name}:value"] = value_before(x, grid, s.ratings.t, fs)
            series = {
                "integral": np.concatenate([[0.0], np.cumsum(x[:-1])]) / fs,
                **{f"leaky{tau:g}": leaky_integral(x, fs, tau) for tau in TAUS},
            }
            for suffix, values in series.items():
                cols[f"{name}:{suffix}"] = np.interp(s.ratings.t, grid, values)
        frames.append(pd.DataFrame(cols))
    return pd.concat(frames, ignore_index=True)


def _tuning_split(participants: list[str], seed: int, fold: int) -> list[str]:
    n = max(2, round(TUNING_SHARE * len(participants)))
    rng = np.random.default_rng([seed, fold])
    return sorted(rng.choice(participants, size=n, replace=False).tolist())


def _fit_fold(job: tuple) -> tuple[str, np.ndarray, dict]:
    """Train on all participants but one and predict the held-out participant."""
    held_out, train, tune, test, num_cpus, work = job
    from autogluon.tabular import TabularPredictor

    path = Path(tempfile.mkdtemp(prefix=f"ag_{held_out}_", dir=work))
    try:
        predictor = TabularPredictor(
            label="obs",
            problem_type="regression",
            eval_metric="root_mean_squared_error",
            path=str(path),
            verbosity=0,
        )
        predictor.fit(
            train,
            tuning_data=tune,
            presets=PRESETS,
            num_cpus=num_cpus,
            num_gpus=0,
            refit_full=True,
            set_best_to_refit_full=True,
        )
        pred = predictor.predict(test).to_numpy(dtype=float)
        info = {"best_model": predictor.model_best, "n_train": len(train) + len(tune)}
    finally:
        shutil.rmtree(path, ignore_errors=True)
    return held_out, pred, info


def run_autogluon(
    dataset: Dataset,
    protocols: tuple[str, ...] = ("lopo", "personal", "forecast"),
    seed: int = 0,
    workers: int | None = None,
) -> dict[str, ProtocolResult]:
    """Run the AutoGluon baseline under the protocols of ``run_protocols``."""
    sessions = [s for s in dataset.sessions if s.ratings.n >= 2]
    participants = sorted({s.participant for s in sessions})
    if len(participants) < 3:
        return {}
    fs = 1.0 / dataset.info.sim_step
    table = RatingTable.from_sessions(sessions)
    features = feature_table(sessions, default_sources(sessions), fs)
    data = features.assign(obs=table.obs)

    workers = workers or max(1, min(len(participants), (os.cpu_count() or 2) // 4))
    num_cpus = max(1, (os.cpu_count() or 2) // workers)
    work = tempfile.mkdtemp(prefix="msbench_automl_")
    jobs = []
    for fold, p in enumerate(participants):
        others = [q for q in participants if q != p]
        tune_ids = _tuning_split(others, seed, fold)
        is_tune = np.isin(table.participant, tune_ids)
        is_test = table.participant == p
        jobs.append(
            (p, data[~is_test & ~is_tune], data[is_tune], features[is_test], num_cpus, work)
        )
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            done = list(pool.map(_fit_fold, jobs))
    finally:
        shutil.rmtree(work, ignore_errors=True)

    folds, fit_rows = {}, []
    for p, pred_p, info in done:
        pred = np.full(table.obs.size, np.nan)
        pred[table.participant == p] = pred_p
        train_mean = float(table.obs[table.participant != p].mean())
        folds[p] = (train_mean, pred)
        fit_rows.append({"participant": p, **info})
    return score_folds(table, sessions, folds, pd.DataFrame(fit_rows), protocols=protocols)
