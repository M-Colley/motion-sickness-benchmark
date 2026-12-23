"""Pre-registered analysis of WP4.3 (H3).

Co-primary outcomes, each tested one-sided at ``alpha_one_sided``:

1. Journey-mean MISC, non-inferiority of the forecast-driven arm against the
   always-on arm with margin ``margin``: one-sample t test of the paired
   difference minus the margin, alternative "less".
2. Comprehension-weighted reading speed, superiority of the forecast-driven
   arm: paired t test, alternative "greater".

H3 holds if both tests reject. Each test uses the participants with its outcome
in both arms. Symptom-related stops count as outcomes: after
a stop, the remaining planned rating times carry the last rating. The planned
length of a journey is ``wp43.journey_min``.

Sensitivity: linear mixed models with arm, period, sequence and site as fixed
effects and a random intercept per participant (statsmodels ``MixedLM``,
REML) on all journeys with the outcome. Secondary: usable reading time (the proposal's productive
travel time for reading) as time to event, censored at the
exposure end, in a Cox model stratified by participant (statsmodels
``PHReg``) and Kaplan–Meier medians per arm (``SurvfuncRight``).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .._common import fit_reml
from ..planning import Planning
from .journeys import ID_TYPES, KEYS, read_sessions

CONTROL, TREATED = "always_on", "forecast_driven"


def journey_table(folder: Path, plan: Planning) -> pd.DataFrame:
    """One row per journey: arm, period, sequence, site, journey-mean MISC and reading outcomes."""
    return build_table(
        read_sessions(folder),
        pd.read_csv(folder / "ratings.csv", dtype=ID_TYPES),
        pd.read_csv(folder / "task_summary.csv", dtype=ID_TYPES),
        plan,
    )


def build_table(
    sessions: pd.DataFrame, ratings: pd.DataFrame, task: pd.DataFrame, plan: Planning
) -> pd.DataFrame:
    """Journey table from the tables of a study folder."""
    table = sessions.drop(columns="stopped", errors="ignore")
    table = table.merge(journey_means(sessions, ratings, plan), on=KEYS)
    table = table.merge(task, on=KEYS, how="left")
    return table.rename(columns={"condition": "arm"})


def journey_means(sessions: pd.DataFrame, ratings: pd.DataFrame, plan: Planning) -> pd.DataFrame:
    """Mean MISC over the planned rating times and the stop flag of every journey.

    A rating belongs to the nearest planned time, and a planned time takes its nearest
    rating. A planned time without a rating is left out. A journey stopped because of
    symptoms if the kit says so in ``stopped`` or if the last rating is ``stop_misc`` or
    more. Folders of older kit versions have no column ``stopped``.
    """
    step = plan.measures.rating_interval_s
    planned = int(60.0 * plan.wp43.journey_min // step)
    r = ratings.dropna(subset=["value"]).sort_values("t", kind="stable")
    r["slot"] = np.floor(r["t"] / step + 0.5)
    r["distance"] = (r["t"] - step * r["slot"]).abs()
    last = r.groupby(KEYS)[["slot", "value"]].last()
    r = r[r["slot"].between(1, planned)].sort_values("distance", kind="stable")
    rated = r.drop_duplicates([*KEYS, "slot"]).groupby(KEYS)["value"].agg(["sum", "size"])
    rated = rated.reindex(last.index, fill_value=0)
    stopped = last["value"] >= plan.safety.stop_misc
    if "stopped" in sessions:
        flag = sessions.set_index(KEYS)["stopped"].reindex(last.index)
        stopped |= flag.fillna(0).astype(bool)
    carried = stopped * (planned - last["slot"].clip(0, planned))
    misc = (rated["sum"] + carried * last["value"]) / (rated["size"] + carried)
    return pd.DataFrame({"misc": misc, "stopped": stopped}).reset_index()


def paired_differences(table: pd.DataFrame, outcome: str) -> np.ndarray:
    """Forecast-driven minus always-on for participants with the outcome in both arms."""
    wide = table.pivot(index="participant", columns="arm", values=outcome)
    return (wide[TREATED] - wide[CONTROL]).dropna().to_numpy()


def paired_tests(table: pd.DataFrame, plan: Planning) -> dict[str, float]:
    p = plan.wp43
    d_misc, d_crs = paired_differences(table, "misc"), paired_differences(table, "crs")
    ni = stats.ttest_1samp(d_misc - p.margin, 0.0, alternative="less")
    sup = stats.ttest_1samp(d_crs, 0.0, alternative="greater")
    return {
        "n_pairs": int(d_misc.size),
        "misc_diff_mean": float(d_misc.mean()),
        "misc_diff_sd": float(d_misc.std(ddof=1)),
        "ni_t": float(ni.statistic),
        "ni_p": float(ni.pvalue),
        "ni_reject": bool(ni.pvalue < p.alpha_one_sided),
        "n_pairs_crs": int(d_crs.size),
        "crs_diff_mean": float(d_crs.mean()),
        "crs_dz": float(d_crs.mean() / d_crs.std(ddof=1)),
        "sup_t": float(sup.statistic),
        "sup_p": float(sup.pvalue),
        "sup_reject": bool(sup.pvalue < p.alpha_one_sided),
        "h3": bool(ni.pvalue < p.alpha_one_sided and sup.pvalue < p.alpha_one_sided),
    }


def mixed_models(table: pd.DataFrame, plan: Planning) -> dict[str, float]:
    import statsmodels.formula.api as smf

    p = plan.wp43
    frame = table.copy()
    frame["arm"] = pd.Categorical(frame["arm"], categories=list(p.arms))
    out = {}
    for outcome, null, side in (("misc", p.margin, "less"), ("crs", 0.0, "greater")):
        known = frame.dropna(subset=[outcome])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smf.mixedlm(
                f"{outcome} ~ C(arm) + C(period) + C(sequence) + C(site)",
                known,
                groups=known["participant"],
            )
        fit = fit_reml(model)
        name = f"C(arm)[T.{TREATED}]"
        est, se = float(fit.params[name]), float(fit.bse[name])
        z = (est - null) / se
        pval = float(stats.norm.cdf(z) if side == "less" else stats.norm.sf(z))
        out.update(
            {
                f"lmm_{outcome}_est": est,
                f"lmm_{outcome}_se": se,
                f"lmm_{outcome}_p": pval,
                f"lmm_{outcome}_reject": bool(pval < p.alpha_one_sided),
                f"lmm_{outcome}_var_person": float(fit.cov_re.iloc[0, 0]),
                f"lmm_{outcome}_var_resid": float(fit.scale),
            }
        )
    return out


def km_median(time: np.ndarray, event: np.ndarray) -> float:
    """First event time with a Kaplan-Meier estimate below one half, NaN if there is none.

    The estimate is a rounded product, so a value of exactly one half needs a tolerance.
    """
    from statsmodels.duration.survfunc import SurvfuncRight

    curve = SurvfuncRight(time, event)
    below = np.flatnonzero(curve.surv_prob < 0.5 - 1e-9)
    return float(curve.surv_times[below[0]]) if below.size else float("nan")


def usable_time(table: pd.DataFrame) -> dict[str, float]:
    from statsmodels.duration.hazard_regression import PHReg

    frame = table.dropna(subset=["usable_time_s"]).copy()
    frame["treated"] = (frame["arm"] == TREATED).astype(float)
    frame["reactive"] = (frame["arm"] == "reactive").astype(float)
    fit = PHReg(
        frame["usable_time_s"].to_numpy(),
        frame[["treated", "reactive"]].to_numpy(),
        status=frame["usable_event"].to_numpy(),
        strata=frame["participant"].to_numpy(),
        ties="breslow",
    ).fit()
    out = {
        "cox_log_hr_treated": float(fit.params[0]),
        "cox_se_treated": float(fit.bse[0]),
        "cox_p_treated": float(fit.pvalues[0]),
        "cox_log_hr_reactive": float(fit.params[1]),
    }
    for arm, g in frame.groupby("arm"):
        out[f"km_median_s_{arm}"] = km_median(
            g["usable_time_s"].to_numpy(), g["usable_event"].to_numpy()
        )
    return out


def analyse(folder: Path, plan: Planning) -> dict[str, float]:
    table = journey_table(folder, plan)
    return {
        "n_participants": int(table["participant"].nunique()),
        "n_journeys": len(table),
        "n_stopped": int(table["stopped"].sum()),
        **paired_tests(table, plan),
        **mixed_models(table, plan),
        **usable_time(table),
    }
