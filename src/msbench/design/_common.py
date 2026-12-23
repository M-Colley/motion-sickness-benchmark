"""Table output and the REML fit shared by the design commands."""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd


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
