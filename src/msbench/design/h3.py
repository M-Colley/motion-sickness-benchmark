"""Power of the WP4.3 co-primary tests (H3).

H3 needs two one-sided paired tests at level ``alpha_one_sided`` each:

* non-inferiority of the controller on journey-mean MISC: H0 is a mean
  difference (controller minus always-on) of at least ``margin``, and the
  true difference is the comfort cost of the controller;
* superiority of the controller on comprehension-weighted reading speed with
  a standardised paired effect ``dz``.

The analytic power uses the noncentral t distribution (``scipy.stats.nct``)
and a normal approximation. The simulation draws the three-arm crossover with
six Williams sequences, person random effects and period effects, analyses
every replicate with the pre-registered paired tests, and repeats the arm
contrast in a linear model with person, period and arm terms. With complete
data that model gives the same arm estimate as the mixed model with a random
person intercept; ``mixedlm_check`` confirms this with statsmodels ``MixedLM``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ._common import fit_reml
from .planning import Planning

ARMS = ("always_on", "reactive", "forecast_driven")


def power_ni(
    n: int, sd: float, margin: float, cost: float, alpha: float, method: str = "t"
) -> float:
    """Power of the one-sided paired non-inferiority t test.

    H0: mean difference >= margin. H1: mean difference < margin. The true mean
    difference is ``cost``.
    """
    ncp = (margin - cost) / sd * np.sqrt(n)
    if method == "normal":
        return float(stats.norm.cdf(ncp - stats.norm.ppf(1.0 - alpha)))
    df = n - 1
    crit = stats.t.ppf(1.0 - alpha, df)
    return float(stats.nct.sf(crit, df, ncp))


def power_sup(n: int, dz: float, alpha: float, method: str = "t") -> float:
    """Power of the one-sided paired superiority t test with standardised effect ``dz``."""
    return power_ni(n, 1.0, dz, 0.0, alpha, method)


def joint_power_normal(ncp1: float, ncp2: float, rho_stat: float, alpha: float) -> float:
    """P(both one-sided z tests reject) for test statistics with correlation ``rho_stat``."""
    z = stats.norm.ppf(1.0 - alpha)
    cov = [[1.0, rho_stat], [rho_stat, 1.0]]
    # P(Z1 > z - ncp1, Z2 > z - ncp2) = P(-Z1 < ncp1 - z, -Z2 < ncp2 - z)
    return float(stats.multivariate_normal(mean=[0.0, 0.0], cov=cov).cdf([ncp1 - z, ncp2 - z]))


def n_required(power_fn, target: float, n_min: int = 3, n_max: int = 100_000) -> int:
    """Smallest n with ``power_fn(n) >= target`` (integer search on a monotone function)."""
    if power_fn(n_max) < target:
        raise ValueError("target power not reached below n_max")
    lo, hi = n_min, n_max
    while lo < hi:
        mid = (lo + hi) // 2
        if power_fn(mid) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _grid_values(lo: float, hi: float, step: float) -> np.ndarray:
    values = np.arange(lo, hi + step / 2, step)
    return np.unique(np.round(np.concatenate([values, [lo, hi]]), 4))


def analytic_grid(plan: Planning) -> pd.DataFrame:
    """Analytic power over SD, margin and comfort cost at the planned n."""
    p = plan.wp43
    rows = []
    sds = np.unique(np.round([*_grid_values(*p.sd_paired_misc_range, 0.05), p.sd_paired_misc], 4))
    margins = _grid_values(*p.margin_range, 0.05)
    costs = np.unique(np.round([*_grid_values(*p.comfort_cost_range, 0.05), p.comfort_cost], 4))
    sup_t = power_sup(p.n, p.dz_reading, p.alpha_one_sided)
    for sd, margin, cost in itertools.product(sds, margins, costs):
        ni_t = power_ni(p.n, sd, margin, cost, p.alpha_one_sided)
        ni_z = power_ni(p.n, sd, margin, cost, p.alpha_one_sided, "normal")
        row = {
            "n": p.n,
            "sd": sd,
            "margin": margin,
            "cost": cost,
            "implied_cue_benefit": 2.0 * margin,
            "power_ni_t": ni_t,
            "power_ni_normal": ni_z,
            "power_sup_t": sup_t,
            "power_joint_independent_t": ni_t * sup_t,
        }
        ncp_ni = (margin - cost) / sd * np.sqrt(p.n)
        ncp_sup = p.dz_reading * np.sqrt(p.n)
        for rho in p.rho_outcomes:
            # The NI statistic falls with the MISC difference, the superiority
            # statistic rises with the reading difference: their correlation is -rho.
            row[f"power_joint_normal_rho{rho:g}"] = joint_power_normal(
                ncp_ni, ncp_sup, -rho, p.alpha_one_sided
            )
        rows.append(row)
    return pd.DataFrame(rows)


def n_required_table(plan: Planning) -> pd.DataFrame:
    """n for the target power of the NI test, by margin, at the planned SD and cost."""
    p = plan.wp43
    rows = []
    for margin in _grid_values(*p.margin_range, 0.05):
        for sd in sorted({p.sd_paired_misc, *p.sd_paired_misc_range}):
            for method in ("t", "normal"):
                n = n_required(
                    lambda k, sd=sd, margin=margin, method=method: power_ni(
                        k, sd, margin, p.comfort_cost, p.alpha_one_sided, method
                    ),
                    p.power_target,
                )
                rows.append(
                    {
                        "margin": margin,
                        "sd": sd,
                        "cost": p.comfort_cost,
                        "method": method,
                        "target_power": p.power_target,
                        "n_required": n,
                        "implied_cue_benefit": 2.0 * margin,
                    }
                )
    return pd.DataFrame(rows)


def williams_sequences(n_arms: int = 3) -> list[tuple[int, ...]]:
    """Williams design: every arm follows every other arm equally often.

    For an odd number of arms the design needs ``2 * n_arms`` sequences, the
    rows of a cyclic Latin square and of its mirror image. For three arms these
    are the six permutations.
    """
    base = [0] + [(k + 1) // 2 if k % 2 else n_arms - k // 2 for k in range(1, n_arms)]
    square = [tuple((b + r) % n_arms for b in base) for r in range(n_arms)]
    if n_arms % 2:
        square += [tuple(reversed(s)) for s in square]
    return square


@dataclass(frozen=True)
class CrossoverDesign:
    """Fixed allocation of participants to Williams sequences, arms by period."""

    n: int
    sequences: tuple[tuple[int, ...], ...]

    @property
    def sequence_of(self) -> np.ndarray:
        return np.arange(self.n) % len(self.sequences)

    @property
    def arm(self) -> np.ndarray:
        """Arm index of participant i in period j, shape (n, periods)."""
        return np.array([self.sequences[s] for s in self.sequence_of])


def simulate_outcomes(
    plan: Planning,
    n_reps: int,
    rng: np.random.Generator,
    sd: float | None = None,
    cost: float | None = None,
    rho: float = 0.0,
    n: int | None = None,
) -> dict[str, np.ndarray]:
    """Journey-mean MISC and standardised reading speed, shape (reps, n, 3 periods)."""
    p = plan.wp43
    n = n or p.n
    sd = p.sd_paired_misc if sd is None else sd
    cost = p.comfort_cost if cost is None else cost
    design = CrossoverDesign(n, tuple(williams_sequences(3)))
    arm = design.arm
    misc_effect = np.array([0.0, p.reactive_minus_always_on, cost])[arm]
    read_effect = np.array([0.0, 0.0, p.dz_reading])[arm]
    sw = 1.0 / np.sqrt(2.0)  # within-person SD that gives a paired-difference SD of 1
    cov = np.array([[1.0, rho], [rho, 1.0]])
    e = rng.multivariate_normal([0.0, 0.0], cov, size=(n_reps, n, 3)) * sw
    person = rng.normal(0.0, p.sd_person_misc, size=(n_reps, n, 1))
    person_r = rng.normal(0.0, 1.0, size=(n_reps, n, 1))
    period = np.asarray(p.period_effects_misc)[None, None, :]
    misc = misc_effect + period + person + sd * e[..., 0]
    reading = read_effect + person_r + e[..., 1]
    return {"misc": misc, "reading": reading, "arm": arm, "sequence": design.sequence_of}


def by_arm(values: np.ndarray, arm: np.ndarray, k: int) -> np.ndarray:
    """Outcome of arm ``k`` for every replicate and participant, shape (reps, n)."""
    return np.take_along_axis(values, np.argmax(arm == k, axis=1)[None, :, None], axis=2)[..., 0]


def paired_tests(sim: dict[str, np.ndarray], margin: float, alpha: float) -> dict[str, np.ndarray]:
    """Pre-registered one-sided paired t tests per replicate."""
    arm = sim["arm"]
    d_misc = by_arm(sim["misc"], arm, 2) - by_arm(sim["misc"], arm, 0)
    d_read = by_arm(sim["reading"], arm, 2) - by_arm(sim["reading"], arm, 0)
    n = d_misc.shape[1]
    crit = stats.t.ppf(1.0 - alpha, n - 1)
    se_m = d_misc.std(axis=1, ddof=1) / np.sqrt(n)
    se_r = d_read.std(axis=1, ddof=1) / np.sqrt(n)
    t_ni = (d_misc.mean(axis=1) - margin) / se_m
    t_sup = d_read.mean(axis=1) / se_r
    return {"t_ni": t_ni, "t_sup": t_sup, "ni": t_ni < -crit, "sup": t_sup > crit}


def _within_design(arm: np.ndarray) -> np.ndarray:
    """Design matrix with person, period and arm terms (reference: arm 0, period 0)."""
    n, k = arm.shape
    person = np.kron(np.eye(n), np.ones((k, 1)))
    period = np.tile(np.eye(k)[:, 1:], (n, 1))
    arms = np.eye(k)[arm.ravel()][:, 1:]
    return np.hstack([person, period, arms])


def linear_model_tests(
    sim: dict[str, np.ndarray], margin: float, alpha: float
) -> dict[str, np.ndarray]:
    """Arm contrast from the model with person, period and arm terms, every replicate at once."""
    X = _within_design(sim["arm"])
    xtx_inv = np.linalg.inv(X.T @ X)
    df = X.shape[0] - X.shape[1]
    crit = stats.t.ppf(1.0 - alpha, df)
    out = {}
    for name in ("misc", "reading"):
        Y = sim[name].reshape(sim[name].shape[0], -1).T  # (obs, reps)
        beta = xtx_inv @ X.T @ Y
        resid = Y - X @ beta
        s2 = (resid**2).sum(axis=0) / df
        se = np.sqrt(s2 * xtx_inv[-1, -1])
        out[name] = (beta[-1], se)
    est_m, se_m = out["misc"]
    est_r, se_r = out["reading"]
    return {
        "est_misc": est_m,
        "se_misc": se_m,
        "ni": (est_m - margin) / se_m < -crit,
        "sup": est_r / se_r > crit,
    }


def long_frame(sim: dict[str, np.ndarray], rep: int) -> pd.DataFrame:
    """One replicate in long format: participant, sequence, period, arm, site, misc, reading."""
    n = sim["misc"].shape[1]
    rows = []
    for i in range(n):
        for j in range(3):
            rows.append(
                {
                    "participant": f"P{i + 1:03d}",
                    "sequence": int(sim["sequence"][i]) + 1,
                    "period": j + 1,
                    "arm": ARMS[int(sim["arm"][i, j])],
                    # first half UCL, second half Glasgow: every sequence at both sites
                    "site": "UCL" if i < n // 2 else "Glasgow",
                    "misc": float(sim["misc"][rep, i, j]),
                    "reading": float(sim["reading"][rep, i, j]),
                }
            )
    return pd.DataFrame(rows)


def mixedlm_check(sim: dict[str, np.ndarray], n_check: int, margin: float) -> pd.DataFrame:
    """Arm contrast of statsmodels ``MixedLM`` (random person intercept) on ``n_check`` replicates.

    The model has period, sequence, site and arm as fixed effects. Its estimate
    is compared with ``linear_model_tests`` on the same replicates.
    """
    import warnings

    import statsmodels.formula.api as smf

    fast = linear_model_tests(sim, margin, 0.025)
    rows = []
    for r in range(n_check):
        frame = long_frame(sim, r)
        frame["arm"] = pd.Categorical(frame["arm"], categories=ARMS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smf.mixedlm(
                "misc ~ C(arm) + C(period) + C(sequence) + C(site)",
                frame,
                groups=frame["participant"],
            )
        fit = fit_reml(model)
        name = "C(arm)[T.forecast_driven]"
        rows.append(
            {
                "rep": r,
                "est_mixedlm": float(fit.params[name]),
                "se_mixedlm": float(fit.bse[name]),
                "est_linear": float(fast["est_misc"][r]),
                "se_linear": float(fast["se_misc"][r]),
            }
        )
    return pd.DataFrame(rows)


def simulated_power(plan: Planning, n_reps: int, seed: int, n_check: int) -> pd.DataFrame:
    """Simulated power of both analyses at the reference cells, for every rho."""
    p = plan.wp43
    cells = [
        (p.sd_paired_misc, p.margin, p.comfort_cost),
        (p.sd_paired_misc_range[1], p.margin, p.comfort_cost),
        (p.sd_paired_misc, p.margin, p.comfort_cost_range[1]),
    ]
    rows = []
    rng = np.random.default_rng(seed)
    for sd, margin, cost in cells:
        for rho in p.rho_outcomes:
            sim = simulate_outcomes(plan, n_reps, rng, sd=sd, cost=cost, rho=rho)
            paired = paired_tests(sim, margin, p.alpha_one_sided)
            lm = linear_model_tests(sim, margin, p.alpha_one_sided)
            check = mixedlm_check(sim, n_check, margin) if n_check else None
            row = {
                "sd": sd,
                "margin": margin,
                "cost": cost,
                "rho": rho,
                "n": p.n,
                "reps": n_reps,
                "power_ni_sim": paired["ni"].mean(),
                "power_sup_sim": paired["sup"].mean(),
                "power_joint_sim": (paired["ni"] & paired["sup"]).mean(),
                "power_ni_analytic_t": power_ni(p.n, sd, margin, cost, p.alpha_one_sided),
                "power_ni_lm_sim": lm["ni"].mean(),
                "power_joint_lm_sim": (lm["ni"] & lm["sup"]).mean(),
                "mc_se": float(np.sqrt(0.25 / n_reps)),
            }
            if check is not None:
                row["mixedlm_max_abs_diff_est"] = float(
                    (check.est_mixedlm - check.est_linear).abs().max()
                )
                row["mixedlm_max_rel_diff_se"] = float(
                    ((check.se_mixedlm - check.se_linear) / check.se_linear).abs().max()
                )
                row["mixedlm_reps"] = n_check
            rows.append(row)
    return pd.DataFrame(rows)


def key_values(plan: Planning) -> dict[str, float]:
    """The H3 values of Section 4.2 of the plan, computed from the planning values."""
    p = plan.wp43
    a = p.alpha_one_sided
    out = {
        "power_ni_t": power_ni(p.n, p.sd_paired_misc, p.margin, p.comfort_cost, a),
        "power_ni_normal": power_ni(p.n, p.sd_paired_misc, p.margin, p.comfort_cost, a, "normal"),
        "power_ni_high_sd_t": power_ni(p.n, p.sd_paired_misc_range[1], p.margin, p.comfort_cost, a),
        "power_ni_high_sd_normal": power_ni(
            p.n, p.sd_paired_misc_range[1], p.margin, p.comfort_cost, a, "normal"
        ),
        "power_sup_t": power_sup(p.n, p.dz_reading, a),
        "power_ni_high_cost_t": power_ni(
            p.n, p.sd_paired_misc, p.margin, p.comfort_cost_range[1], a
        ),
    }
    out["power_joint_independent_t"] = out["power_ni_t"] * out["power_sup_t"]
    for margin in (0.4, 0.3, 0.2):
        out[f"n_required_margin{margin:g}"] = n_required(
            lambda k, m=margin: power_ni(k, p.sd_paired_misc, m, p.comfort_cost, a),
            p.power_target,
        )
    return out
