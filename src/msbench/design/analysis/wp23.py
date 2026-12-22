"""Pre-registered analysis of WP2.3 (H2, gate G1).

1. Build-up rate per journey. The Oman two-path model with the population
   parameters of the individual fits gives the expected MISC trajectory of
   the journey's recorded motion. A personal gain scales it to the journey's
   ratings (``msbench.fitting.fit_gain``, least squares with a pseudo-observation
   of gain 1 of weight ``GAIN_PRIOR_WEIGHT``, as in the forecast protocol). The
   pseudo-observation keeps the gain positive for journeys without symptoms.
   The log gain is the journey's log build-up rate relative to the population.
2. Variance components. The method of moments of ``msbench.design.g1`` and a
   linear mixed model (statsmodels ``MixedLM``, REML) with condition, period
   and site as fixed effects, a random intercept per participant and a
   person-by-cue variance component shared by the two cues.
3. G1 decision with the thresholds of ``g1_thresholds.csv``: pass if the
   person-by-cue variance exceeds ``t_pass``; "no worthwhile benefit" if the
   bootstrap bound of the expected benefit of a personal cue choice lies below
   ``benefit_cutoff``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ...datasets.folder import FolderDataset
from ...fitting import fit_gain
from ...population import individual_oman_entrant
from .. import g1
from .._common import fit_reml
from ..planning import Planning
from ..simulate import population_model
from .journeys import ID_TYPES, KEYS, read_sessions

GAIN_PRIOR_WEIGHT = 4.0
CONDITIONS = {"control": g1.CONTROL, "vibrotactile": g1.CUE_A, "visual": g1.CUE_B}


def journey_rates(folder: Path) -> pd.DataFrame:
    """Log build-up rate of every journey."""
    pop = population_model()
    entrant = individual_oman_entrant(pop.p)
    theta = {"k1": float(np.exp(pop.log_k1[0])), "tau1": pop.tau1, "tau2": pop.tau2}
    period = read_sessions(folder).set_index(KEYS)["period"]
    rows = []
    for s in FolderDataset(folder).sessions:
        base = entrant.raw_at(s, s.ratings.t, theta)
        gain = fit_gain(base, s.ratings.value, prior_weight=GAIN_PRIOR_WEIGHT)
        rows.append(
            {
                "participant": s.participant,
                "session": s.session,
                "condition": s.condition["condition"],
                "period": int(period.loc[(s.participant, s.session)]),
                "site": s.condition["site"],
                "log_rate": float(np.log(gain)),
                "max_rating": float(s.ratings.value.max()),
            }
        )
    return pd.DataFrame(rows)


def to_arrays(table: pd.DataFrame, journeys: int) -> tuple[np.ndarray, np.ndarray]:
    """Journey table to ``y`` and ``cond`` of shape (1, n, journeys); missing journeys are NaN."""
    people = sorted(table["participant"].unique())
    y = np.full((1, len(people), journeys), np.nan)
    cond = np.zeros((1, len(people), journeys), dtype=int)
    index = {p: i for i, p in enumerate(people)}
    for r in table.itertuples():
        i, j = index[r.participant], int(r.period) - 1
        y[0, i, j] = r.log_rate
        cond[0, i, j] = CONDITIONS[r.condition]
    # A missing journey keeps a condition so that every row has the full design.
    for i in range(len(people)):
        have = list(cond[0, i][~np.isnan(y[0, i])])
        need = (
            [g1.CONTROL] + [g1.CUE_A] * ((journeys - 1) // 2) + [g1.CUE_B] * ((journeys - 1) // 2)
        )
        for c in have:
            need.remove(c)
        for j in np.flatnonzero(np.isnan(y[0, i])):
            cond[0, i, j] = need.pop()
    return y, cond


def reml(table: pd.DataFrame) -> dict[str, float]:
    import statsmodels.formula.api as smf

    frame = table.copy()
    frame["is_a"] = (frame["condition"] == "vibrotactile").astype(float)
    frame["is_b"] = (frame["condition"] == "visual").astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.mixedlm(
            "log_rate ~ C(condition) + C(period) + C(site)",
            frame,
            groups=frame["participant"],
            re_formula="1",
            vc_formula={"pc": "0 + is_a + is_b"},
        )
    fit = fit_reml(model)
    return {
        "reml_var_pc": float(fit.vcomp[0]),
        "reml_var_person": float(fit.cov_re.iloc[0, 0]),
        "reml_var_day": float(fit.scale),
    }


def g1_decision(
    table: pd.DataFrame, plan: Planning, thresholds: pd.DataFrame, seed: int, boots: int = 2000
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    w = plan.wp23
    y, cond = to_arrays(table, w.journeys)
    mom = g1.moments(y, cond)
    sel = thresholds[
        (thresholds.design == "proposed") & np.isclose(thresholds.sd_day, w.sd_day_log_rate)
    ]
    if sel.empty or "benefit_cutoff" not in sel:
        raise ValueError("g1_thresholds.csv lacks this design, run `msbench design g1` again")
    t_pass, cutoff = float(sel["t_pass"].iloc[0]), float(sel["benefit_cutoff"].iloc[0])
    base = g1.bootstrap_base(boots, y.shape[1], np.random.default_rng(seed))
    ub = float(g1.benefit_upper_bound(mom, base)[0])
    var_pc = float(mom.var_pc[0])
    return {
        "mom_var_pc": var_pc,
        "mom_var_day": float(mom.var_day[0]),
        "mom_delta": float(mom.delta[0]),
        "t_pass": t_pass,
        "g1_pass": bool(var_pc > t_pass),
        "benefit_hat": float(g1.expected_benefit(mom.delta[0], np.sqrt(max(var_pc, 0.0)))),
        "benefit_upper_bound": ub,
        "benefit_cutoff": cutoff,
        "no_worthwhile_benefit": bool(ub < cutoff),
    }, base


def analyse(
    folder: Path, plan: Planning, thresholds: pd.DataFrame, seed: int
) -> tuple[dict[str, float], pd.DataFrame, dict[str, np.ndarray]]:
    table = journey_rates(folder)
    decision, base = g1_decision(table, plan, thresholds, seed)
    out = {
        "n_participants": int(table["participant"].nunique()),
        "n_journeys": len(table),
        "share_without_symptoms": float((table["max_rating"] == 0).mean()),
        **decision,
        **reml(table),
    }
    truth = folder / "truth.csv"
    if truth.exists():
        t = pd.read_csv(truth, dtype=ID_TYPES).merge(table, on=KEYS)
        out["r_log_rate_truth"] = float(np.corrcoef(t["log_rate_x"], t["log_rate_y"])[0, 1])
    return out, table, base
