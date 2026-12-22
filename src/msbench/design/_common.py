"""Run records and table output shared by the design commands."""

from __future__ import annotations

import json
import platform
import warnings
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from ..provenance import source_commit

_PACKAGES = (
    "motion-sickness-benchmark",
    "motion-sickness-models",
    "numpy",
    "scipy",
    "pandas",
    "statsmodels",
    "matplotlib",
)


def git_commit() -> str | None:
    """Commit of the source code, with ``-dirty`` for local changes."""
    commit, dirty = source_commit("src")
    return f"{commit}-dirty" if dirty else commit


def versions() -> dict[str, str]:
    out = {}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def run_info(command: str, params: dict[str, Any], seed: int | None) -> dict[str, Any]:
    return {
        "command": command,
        "seed": seed,
        "parameters": params,
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": versions(),
    }


def write_run_info(out: Path, entries: dict[str, Any]) -> Path:
    """Merge ``entries`` into ``out/run_info.json`` (one record per command)."""
    path = out / "run_info.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    record.update(entries)
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    return path


def write_csv(frame: pd.DataFrame, path: Path, digits: int = 6) -> Path:
    """Write a table. Exchange files for the R replication use ``digits=12``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format=f"%.{digits}g", lineterminator="\n")
    return path


# L-BFGS of statsmodels 0.15.0 reports convergence below the REML optimum in some
# datasets and raises an error in others, because the score has the wrong sign for
# negative square roots of the variances. The development branch has the fix
# (statsmodels pull request 10700). This function can go with the first release
# after 0.15.0. Where the likelihood is flat, the default tolerances stop up to
# 2e-4 (relative) away from the optimum, so Powell and Nelder-Mead run with tight
# tolerances.
REML_METHODS = (
    ("lbfgs", {}),
    ("powell", {"xtol": 1e-10, "ftol": 1e-12}),
    ("nm", {"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000}),
)


def fit_reml(model):
    """REML fit of a statsmodels ``MixedLM`` with the highest log-likelihood over optimisers.

    Converged fits are preferred. If none converges, warn and use all fits.
    """
    fits = []
    for method, options in REML_METHODS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fits.append(model.fit(reml=True, method=[method], **options))
            except (ArithmeticError, ValueError):
                continue
    if not fits:
        raise RuntimeError("MixedLM REML failed with every optimiser")
    converged = [f for f in fits if f.converged]
    if not converged:
        warnings.warn("MixedLM REML did not converge", RuntimeWarning, stacklevel=2)
    return max(converged or fits, key=lambda f: f.llf)
