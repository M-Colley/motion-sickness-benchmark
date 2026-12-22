"""Secondary analyses of the closed-loop journeys.

``python -m msbench.closedloop.experiment`` writes these tables together with
the journeys. ``python -m msbench.closedloop.analysis [folder]`` rebuilds them
from an existing ``journeys.csv``:

``paired.csv``
    Paired differences in cost per trial between policies on the same
    passengers, with bootstrap intervals.
``alpha.csv``
    Decay rates from the last fit of dbo-torch in each journey, which precedes
    the last trial.
``identification.csv``
    How well the mechanistic learner recovers each passenger's susceptibility
    gain and cue efficacy after a given number of trials.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .. import metrics

PAIRS = (
    ("dbo_level", "bo_level"),
    ("dbo_increment", "bo_increment"),
    ("bo_increment", "bo_level"),
    ("bo_level", "half"),
    ("dbo_level", "half"),
    ("bo_increment", "half"),
    ("dbo_increment", "half"),
    ("state_gp", "half"),
    ("state_gp", "bo_increment"),
    ("greybox_plan", "bo_increment"),
    ("greybox_plan", "half"),
    ("greybox_plan", "none"),
    ("greybox_design", "greybox_plan"),
)
CHECKPOINTS = (4, 6, 10, 20, 40)


def paired_differences(journeys: pd.DataFrame, pairs=PAIRS) -> pd.DataFrame:
    """Mean of (cost of a minus cost of b) per trial; positive means a is worse."""
    rows = []
    for scenario, g in journeys.groupby("scenario", sort=False):
        wide = g.pivot(index="passenger", columns="policy", values="cost_per_trial")
        for a, b in pairs:
            if a not in wide or b not in wide:
                continue
            d = (wide[a] - wide[b]).dropna().to_numpy()
            lo, hi = metrics.bootstrap_ci(d, seed=1)
            rows.append(
                {
                    "scenario": scenario,
                    "a": a,
                    "b": b,
                    "difference": float(d.mean()),
                    "lo": lo,
                    "hi": hi,
                    "share_a_worse": float((d > 0).mean()),
                    "n": int(d.size),
                }
            )
    return pd.DataFrame(rows)


def alpha_table(journeys: pd.DataFrame) -> pd.DataFrame:
    if "alpha_final" not in journeys:  # only the dbo-torch policies add this column
        return pd.DataFrame()
    rows = []
    dbo = journeys[journeys.policy.str.startswith("dbo") & journeys.alpha_final.notna()]
    for (scenario, policy), g in dbo.groupby(["scenario", "policy"], sort=False):
        a = g.alpha_final
        rows.append(
            {
                "scenario": scenario,
                "policy": policy,
                "alpha_median": float(a.median()),
                "alpha_q25": float(a.quantile(0.25)),
                "alpha_q75": float(a.quantile(0.75)),
                "share_below_0.99": float((a < 0.99).mean()),
            }
        )
    return pd.DataFrame(rows)


def identification_table(journeys: pd.DataFrame, responder: float = 0.3) -> pd.DataFrame:
    """Recovery of true passenger parameters by the mechanistic learner.

    ``r_efficacy`` and ``r_log_k1`` are correlations across passengers between
    the posterior mean after ``trials`` trials and the true value.
    ``auc_responder`` scores the posterior mean efficacy as a detector of
    passengers whose true efficacy exceeds ``responder``. ``rmse_prior`` is the
    error of ignoring the data and using the prior mean.
    """
    rows = []
    learners = journeys[journeys.policy.str.startswith("greybox")]
    for (scenario, policy), g in learners.groupby(["scenario", "policy"], sort=False):
        for n in CHECKPOINTS:
            col = f"post_efficacy_at_{n}"
            if col not in g or g[col].notna().sum() < 10:
                continue
            h = g.dropna(subset=[col])
            rows.append(
                {
                    "scenario": scenario,
                    "policy": policy,
                    "trials": n,
                    "n": len(h),
                    "r_efficacy": float(np.corrcoef(h[col], h.true_efficacy)[0, 1]),
                    "auc_responder": metrics.auc(h.true_efficacy > responder, h[col]),
                    "rmse_efficacy": float(np.sqrt(np.mean((h[col] - h.true_efficacy) ** 2))),
                    "rmse_prior": float(np.sqrt(np.mean((0.3 - h.true_efficacy) ** 2))),
                    "r_log_k1": float(
                        np.corrcoef(np.log(h[f"post_k1_at_{n}"]), np.log(h.true_k1))[0, 1]
                    ),
                }
            )
    return pd.DataFrame(rows)


def write_tables(out: Path, journeys: pd.DataFrame) -> None:
    """Write ``paired.csv``, ``alpha.csv`` and ``identification.csv`` next to the journeys."""
    for name, table in (
        ("paired", paired_differences(journeys)),
        ("alpha", alpha_table(journeys)),
        ("identification", identification_table(journeys)),
    ):
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.4g")
        print(f"{name}: {len(table)} rows")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "folder", nargs="?", default="results/closedloop", help="folder with journeys.csv"
    )
    args = parser.parse_args(argv)
    out = Path(args.folder)
    write_tables(out, pd.read_csv(out / "journeys.csv"))


if __name__ == "__main__":
    main()
