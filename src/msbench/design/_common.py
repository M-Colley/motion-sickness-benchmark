"""Run records and table output shared by the design commands."""

from __future__ import annotations

import json
import platform
import subprocess
import warnings
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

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
    """Commit of the checkout that holds this file, with ``-dirty`` for local changes."""
    root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--", "src"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("-dirty" if dirty else "")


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


# statsmodels MixedLM can stop short of the REML optimum on small data, with
# or without ``converged`` set. The R replication (lme4) found this for the
# WP2.3 and WP4.3 variance components: L-BFGS reported convergence at a lower
# REML log-likelihood, while Powell and Nelder-Mead reached the lme4 optimum.
# Where the likelihood is flat, the default tolerances stop up to 2e-4 (relative)
# away from the optimum, so Powell and Nelder-Mead run with tight tolerances.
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
