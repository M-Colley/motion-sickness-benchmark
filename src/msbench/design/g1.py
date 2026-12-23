"""Calibration and power of gate G1 of WP2.3.

Data-generating model for the log build-up rate of participant ``i`` on
journey ``j``::

    y[i, j] = mu[c(j)] + b[i] + u[i, c(j)] + period[j] + e[i, j]

``c(j)`` is the condition of the journey: control, cue A or cue B. ``b`` is
the between-person effect with the SD of ``p * log(k1)`` over the individual
Oman fits, ``u`` the person-by-cue effect of each cue (SD ``sd_pc``,
independent between the two cues), ``period`` a linear habituation trend and
``e`` the day-to-day variation (SD ``sd_day``). Cue B has a log rate that is
lower than cue A by the population difference ``delta``. Every participant
has one control journey and ``r`` journeys per cue in random order, and each
journey is missing at random with probability ``missing_rate``.

The design ``proposed`` has log rates without error, as the proposal assumes. The
study estimates each rate from about 30 integer ratings. In the design
``registered_fit``, the rates therefore pass through the rating model and the
registered fit (``analysis.wp23.FittedRates``). The WP2.3 analysis uses the
thresholds of this design.

Estimator. The method of moments uses the per-person difference of the cue
means ``d_i = mean_A - mean_B``. Its variance is ``2 sd_pc^2 + sd_day^2 (1 /
r_iA + 1 / r_iB)``. The pooled within-cell variance estimates ``sd_day^2``.
Period effects are removed first from the residuals around the person by
condition means. ``reml_check`` compares the estimate with statsmodels
``MixedLM`` (REML) on the same replicates.

Decision rules (plan, Section 5, B1.3, with a calibrated cut-off):

* pass: the estimated person-by-cue variance exceeds ``T_pass``, the 95th
  percentile of the estimate under ``sd_pc = 0``;
* no worthwhile benefit: the upper bound of the expected benefit of a personal
  cue choice ``G`` lies below a cut-off. The bound is the 95th percentile of
  ``G`` over a parametric bootstrap of the per-person differences and the
  within-cell variance.

The bound is below the true ``G`` in more than 5 % of the studies: ``G`` is
largest at ``delta = 0``, so every error of the estimated ``delta`` lowers it.
With ``smallest_worthwhile`` as cut-off, the second rule would be wrong in 8 to
28 % of the studies with ``G = smallest_worthwhile`` (14 to 43 % with fitted
rates). Both rules are therefore calibrated by simulation, so that each is wrong
with a probability of at most ``false_pass_max`` for every ``delta`` in [0, 0.12].

``G = E[max(d, 0)] - max(delta, 0)`` with ``d ~ N(delta, 2 sd_pc^2)`` is the
expected reduction in log rate when every person uses their own better cue
instead of the cue that is better in the population.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace

import numpy as np
import pandas as pd
from scipy import interpolate, optimize, stats

from ..population import population_model
from ._common import fit_reml
from .planning import Planning

CONTROL, CUE_A, CUE_B = 0, 1, 2

INTERIM_SD_DAY = (0.1, 0.3, 0.45, 0.6, 0.75, 0.9, 1.1, 1.4, 1.8)
"""True day-to-day SDs for which ``achieved_power`` simulates the design."""


@dataclass(frozen=True)
class Design:
    n: int
    replicates: int
    sd_day: float
    sd_pc: float
    delta: float
    missing_rate: float
    sd_between: float
    cue_effect: float
    period_slope: float
    fit: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None = None
    """Turns true log rates into the rates that the analysis estimates. None: free of error."""

    @property
    def journeys(self) -> int:
        return 1 + 2 * self.replicates


def between_person_sd(plan: Planning) -> float:
    """SD of the log build-up rate between persons.

    The Oman output is ``(u_s + k1 u_f) ** p``, so a person with gain ``k1``
    builds up at a rate proportional to ``k1 ** p`` when the fast path
    dominates. ``p`` times the SD of ``log(k1)`` in the population model is the
    between-person SD of the log rate.
    """
    if plan.wp23.sd_between_person_override >= 0:
        return plan.wp23.sd_between_person_override
    pop = population_model()
    return pop.p * pop.log_k1[1]


def base_design(plan: Planning, **changes) -> Design:
    w = plan.wp23
    d = Design(
        n=w.n,
        replicates=w.replicates_per_cue,
        sd_day=w.sd_day_log_rate,
        sd_pc=w.sd_person_by_cue_design,
        delta=0.0,
        missing_rate=w.missing_rate,
        sd_between=between_person_sd(plan),
        cue_effect=w.cue_effect_log_rate,
        period_slope=w.period_slope_log_rate,
    )
    return replace(d, **changes)


def simulate(design: Design, reps: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Replicate datasets: ``y`` (reps, n, journeys) with NaN for missing, and ``cond``."""
    d = design
    base = np.array([CONTROL] + [CUE_A] * d.replicates + [CUE_B] * d.replicates)
    order = rng.permuted(np.broadcast_to(base, (reps, d.n, d.journeys)), axis=2)
    mu = np.array([0.0, d.cue_effect, d.cue_effect - d.delta])
    b = rng.normal(0.0, d.sd_between, size=(reps, d.n, 1))
    u = np.zeros((reps, d.n, 3))
    u[..., 1:] = rng.normal(0.0, d.sd_pc, size=(reps, d.n, 2))
    period = d.period_slope * np.arange(d.journeys)
    e = rng.normal(0.0, d.sd_day, size=(reps, d.n, d.journeys))
    y = mu[order] + b + np.take_along_axis(u, order, axis=2) + period + e
    if d.fit is not None:
        y = d.fit(y, rng)
    y[rng.random(y.shape) < d.missing_rate] = np.nan
    return {"y": y, "cond": order}


def _cell_means(y: np.ndarray, cond: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and count per person and condition, shape (reps, n, 3)."""
    ok = ~np.isnan(y)
    yz = np.where(ok, y, 0.0)
    sums = np.stack([np.sum(yz * (cond == c), axis=2) for c in range(3)], axis=2)
    counts = np.stack([np.sum(ok & (cond == c), axis=2) for c in range(3)], axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums / counts, counts


def remove_period(y: np.ndarray, cond: np.ndarray) -> np.ndarray:
    """Subtract the period means of the residuals around the person by condition means."""
    means, _ = _cell_means(y, cond)
    resid = y - np.take_along_axis(means, cond, axis=2)
    period = np.nanmean(resid, axis=1, keepdims=True)
    return y - period


@dataclass(frozen=True)
class Moments:
    """Method-of-moments estimates per replicate."""

    var_pc: np.ndarray
    """Person-by-cue variance, not truncated at zero."""
    delta: np.ndarray
    var_day: np.ndarray
    df_day: np.ndarray
    d: np.ndarray
    """Per-person difference mean_A - mean_B, NaN where a cue has no journey."""
    inv_counts: np.ndarray
    """1 / r_iA + 1 / r_iB per person."""

    def take(self, rows: slice) -> Moments:
        return Moments(*(getattr(self, f.name)[rows] for f in fields(self)))


def moments(y: np.ndarray, cond: np.ndarray) -> Moments:
    """Method-of-moments estimate of the person-by-cue variance for every replicate."""
    y = remove_period(y, cond)
    means, counts = _cell_means(y, cond)
    resid = y - np.take_along_axis(means, cond, axis=2)
    cue = cond != CONTROL
    ss = np.nansum(np.where(cue, resid, 0.0) ** 2, axis=(1, 2))
    # Degrees of freedom of the cue cells, less the period effects removed before.
    df = np.sum(np.clip(counts[..., 1:] - 1, 0, None), axis=(1, 2)).astype(float)
    df -= y.shape[2] - 1
    var_day = ss / df
    both = (counts[..., CUE_A] > 0) & (counts[..., CUE_B] > 0)
    d = np.where(both, means[..., CUE_A] - means[..., CUE_B], np.nan)
    with np.errstate(divide="ignore"):
        inv = np.where(both, 1.0 / counts[..., CUE_A] + 1.0 / counts[..., CUE_B], np.nan)
    var_d = np.nanvar(d, axis=1, ddof=1)
    var_pc = (var_d - var_day * np.nanmean(inv, axis=1)) / 2.0
    return Moments(var_pc, np.nanmean(d, axis=1), var_day, df, d, inv)


def expected_benefit(delta: np.ndarray | float, sd_pc: np.ndarray | float) -> np.ndarray:
    """G = E[max(d, 0)] - max(delta, 0) with d ~ N(delta, 2 sd_pc^2)."""
    m = np.abs(np.asarray(delta, dtype=float))
    s = np.sqrt(2.0) * np.asarray(sd_pc, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(s > 0, m / np.where(s > 0, s, 1.0), np.inf)
        out = m * stats.norm.cdf(z) + s * stats.norm.pdf(z) - m
    return np.where(s > 0, out, 0.0)


def bootstrap_base(boots: int, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Standard normal draws for the per-person differences and uniform draws for the variance."""
    return {"z": rng.standard_normal((boots, n)), "u": rng.random(boots)}


def benefit_upper_bound(
    mom: Moments, base: dict[str, np.ndarray], level: float = 0.95
) -> np.ndarray:
    """Parametric-bootstrap upper bound of G for every replicate.

    Every bootstrap draw regenerates the per-person differences from the fitted
    mean, person-by-cue variance (truncated at zero) and day-to-day variance, and
    the within-cell variance from its scaled chi-square distribution. The bound is
    a deterministic function of the data and of ``base``.
    """
    valid = ~np.isnan(mom.inv_counts)
    inv = np.where(valid, mom.inv_counts, 0.0)
    n = valid.sum(axis=1)[:, None]
    var_i = 2.0 * np.clip(mom.var_pc, 0.0, None)[:, None] + mom.var_day[:, None] * inv
    var_i = np.where(valid, var_i, 0.0)
    # The sums over the persons are matrix products of their SDs with the draws.
    z = base["z"][:, : inv.shape[1]]
    total = np.sqrt(var_i) @ z.T
    var_d = (var_i @ (z**2).T - total**2 / n) / (n - 1)
    df, row = np.unique(mom.df_day, return_inverse=True)
    vday_star = stats.chi2.ppf(base["u"], df[:, None])[row] * (mom.var_day / mom.df_day)[:, None]
    mean_inv = inv.sum(axis=1)[:, None] / n
    vpc_star = np.clip((var_d - vday_star * mean_inv) / 2.0, 0.0, None)
    g_star = expected_benefit(mom.delta[:, None] + total / n, np.sqrt(vpc_star))
    return np.quantile(g_star, level, axis=1)


def simulated_bounds(
    mom: Moments, boots: int, rng: np.random.Generator, chunk: int = 50
) -> np.ndarray:
    """``benefit_upper_bound`` of many simulated studies with new draws for every chunk.

    One set of draws for all studies would add an error that no number of studies reduces.
    """
    n = mom.d.shape[1]
    return np.concatenate(
        [
            benefit_upper_bound(mom.take(slice(k, k + chunk)), bootstrap_base(boots, n, rng))
            for k in range(0, mom.var_pc.size, chunk)
        ]
    )


def delta_grid(plan: Planning, step: float = 0.02) -> np.ndarray:
    lo, hi = plan.wp23.pop_diff_log_rate_range
    return np.round(np.arange(lo, hi + step / 2, step), 4)


def estimates(design: Design, reps: int, rng: np.random.Generator, chunk: int = 250) -> Moments:
    """Method-of-moments estimates of ``reps`` simulated studies. The chunks limit the memory."""
    parts = []
    for start in range(0, reps, chunk):
        sim = simulate(design, min(chunk, reps - start), rng)
        parts.append(moments(sim["y"], sim["cond"]))
    return Moments(*(np.concatenate([getattr(m, f.name) for m in parts]) for f in fields(Moments)))


def calibrate(
    plan: Planning, design: Design, reps: int, rng: np.random.Generator
) -> tuple[float, pd.DataFrame]:
    """T_pass: the (1 - false_pass_max) quantile of var_pc under sd_pc = 0.

    Without a ``fit``, the estimate does not depend on delta, and the replicates of all
    deltas enter one quantile. The largest of the quantiles per delta would be too high by
    its Monte Carlo error. A ``fit`` is not linear, so its estimate depends on delta, and
    the largest quantile is the threshold. ``t_pass_se`` is the Monte Carlo error.
    """
    q = 1.0 - plan.wp23.false_pass_max
    grid = delta_grid(plan)
    null = [replace(design, sd_pc=0.0, delta=float(delta)) for delta in grid]
    var_pc = np.array([estimates(d, reps, rng).var_pc for d in null])
    table = pd.DataFrame({"delta": grid, "quantile": np.quantile(var_pc, q, axis=1)})
    sample = var_pc.ravel() if design.fit is None else var_pc[table["quantile"].idxmax()]
    # Half the distance of the quantiles one binomial standard error below and above q.
    step = np.sqrt(q * (1.0 - q) / sample.size)
    below, t_pass, above = np.quantile(sample, [q - step, q, q + step])
    table["t_pass"], table["t_pass_se"] = t_pass, (above - below) / 2.0
    return float(t_pass), table


def calibrate_cutoff(
    plan: Planning, design: Design, reps: int, boots: int, rng: np.random.Generator
) -> tuple[float, pd.DataFrame]:
    """Cut-off of the bootstrap bound for the decision "no worthwhile benefit".

    For every delta, the person-by-cue SD is chosen so that the true G equals
    ``smallest_worthwhile``. A bound below the cut-off is then a wrong decision. The smallest
    ``false_pass_max`` quantile of the bound over delta keeps its probability at or below
    ``false_pass_max``.
    """
    w = plan.wp23
    rows = []
    for delta in delta_grid(plan):
        sd_pc = optimize.brentq(
            lambda s, d=delta: float(expected_benefit(d, s)) - w.smallest_worthwhile, 0.0, 10.0
        )
        mom = estimates(replace(design, sd_pc=sd_pc, delta=float(delta)), reps, rng)
        bound = simulated_bounds(mom, boots, rng)
        rows.append({"delta": delta, "bound_quantile": np.quantile(bound, w.false_pass_max)})
    table = pd.DataFrame(rows)
    table["benefit_cutoff"] = table["bound_quantile"].min()
    return float(table["benefit_cutoff"].iloc[0]), table


def decisions(
    plan: Planning,
    design: Design,
    t_pass: float,
    cutoff: float,
    reps: int,
    boot_reps: int,
    boots: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Pass power, no-benefit power and the n-of-1 share for one cell."""
    mom = estimates(design, reps, rng)
    passed = mom.var_pc > t_pass
    ub = simulated_bounds(mom.take(slice(boot_reps)), boots, rng)
    no_benefit = ub < cutoff
    return {
        "p_pass": float(passed.mean()),
        "p_no_benefit": float(no_benefit.mean()),
        "p_pass_and_no_benefit": float((passed[:boot_reps] & no_benefit).mean()),
        "mean_var_pc_hat": float(mom.var_pc.mean()),
        "mean_sd_day_hat": float(np.sqrt(mom.var_day).mean()),
        "true_G": float(expected_benefit(design.delta, design.sd_pc)),
        **nof1_share(plan, design, rng, min(reps, 4000)),
        "reps": reps,
        "boot_reps": boot_reps,
    }


def nof1_share(
    plan: Planning, design: Design, rng: np.random.Generator, reps: int
) -> dict[str, float]:
    """Share of the oracle benefit that a choice after the first replicates captures (D3.3).

    Each person uses the cue whose first ``nof1_replicates`` journeys had the
    lower mean log rate. Persons with no journey of a cue among them use the
    cue that is better in the population. The realised benefit of person i is
    ``d_i`` if they choose cue B, else 0, minus the benefit of the population's
    better cue. The oracle benefit is ``max(d_i, 0)`` minus the same term.
    """
    k = plan.wp23.nof1_replicates
    d = design
    # Period effects cancel in the comparison of the two cue means of one person, so only
    # the cue cells are drawn. Person effects cancel too, except in a fit that is not linear.
    u = rng.normal(0.0, d.sd_pc, size=(reps, d.n, 2))
    d_true = d.delta + u[..., 0] - u[..., 1]
    e = rng.normal(0.0, d.sd_day, size=(reps, d.n, 2, k))
    rates = np.array([[d.cue_effect], [d.cue_effect - d.delta]]) + u[..., None] + e
    if d.fit is not None:
        rates = d.fit(rates + rng.normal(0.0, d.sd_between, size=(reps, d.n, 1, 1)), rng)
    missing = rng.random((reps, d.n, 2, k)) < d.missing_rate
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a cue with all journeys missing
        means = np.nanmean(np.where(missing, np.nan, rates), axis=3)
    mean_a, mean_b = means[..., 0], means[..., 1]
    population_b = d.delta >= 0
    choose_b = np.where(np.isnan(mean_a) | np.isnan(mean_b), population_b, mean_b < mean_a)
    floor = max(d.delta, 0.0)
    realised = np.where(choose_b, d_true, 0.0) - floor
    oracle = np.maximum(d_true, 0.0) - floor
    mean_oracle = float(oracle.mean())
    return {
        "nof1_benefit": float(realised.mean()),
        "oracle_benefit": mean_oracle,
        "nof1_share": float(realised.mean() / mean_oracle) if mean_oracle > 1e-9 else np.nan,
    }


def sd_pc_grid(plan: Planning, step: float = 0.1) -> list[float]:
    """SD_pc values of the power table: 0, the planned range and the design value."""
    lo, hi = plan.wp23.sd_person_by_cue_range
    values = [0.0, *np.arange(lo, hi + step / 2, step), hi, plan.wp23.sd_person_by_cue_design]
    return np.unique(np.round(values, 4)).tolist()


def power_table(
    plan: Planning,
    reps: int,
    boot_reps: int,
    boots: int,
    seed: int,
    designs: dict[str, Design] | None = None,
    sd_pcs: Sequence[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Thresholds and decision probabilities for each design, SD_day, SD_pc and delta."""
    rng = np.random.default_rng(seed)
    w = plan.wp23
    if designs is None:
        designs = {"proposed": base_design(plan)}
    thresholds, rows = [], []
    for label, design in designs.items():
        for sd_day in sorted({w.sd_day_log_rate, w.sd_day_alternative}):
            dsg = replace(design, sd_day=sd_day)
            t_pass, cal = calibrate(plan, dsg, reps, rng)
            cutoff, cal_bound = calibrate_cutoff(plan, dsg, boot_reps, boots, rng)
            cal = cal.merge(cal_bound, on="delta")
            cal.insert(0, "sd_day", sd_day)
            cal.insert(0, "design", label)
            thresholds.append(cal)
            for sd_pc in sd_pc_grid(plan) if sd_pcs is None else sd_pcs:
                for delta in (0.0, w.pop_diff_log_rate_range[1] / 2, w.pop_diff_log_rate_range[1]):
                    cell = replace(dsg, sd_pc=sd_pc, delta=float(delta))
                    res = decisions(plan, cell, t_pass, cutoff, reps, boot_reps, boots, rng)
                    rows.append(
                        {
                            "design": label,
                            "n": cell.n,
                            "replicates": cell.replicates,
                            "sd_day": sd_day,
                            "sd_pc": sd_pc,
                            "delta": float(delta),
                            "t_pass": t_pass,
                            "benefit_cutoff": cutoff,
                            **res,
                        }
                    )
    return pd.concat(thresholds, ignore_index=True), pd.DataFrame(rows)


def alternative_designs(plan: Planning) -> dict[str, Design]:
    w = plan.wp23
    return {
        "proposed": base_design(plan),
        f"replicates{w.replicates_alternative}": base_design(
            plan, replicates=w.replicates_alternative
        ),
        f"n{w.n_alternative}": base_design(plan, n=w.n_alternative),
    }


def achieved_power(
    sd_day_hat: Sequence[float],
    plan: Planning,
    fit: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None = None,
    n: int | None = None,
    reps: int = 1000,
    seed: int = 0,
    n_draws: int = 9,
) -> pd.DataFrame:
    """Pass power of the final analysis implied by interim estimates of the day-to-day SD.

    Fitted rates vary less from day to day than the true rates: with the registered ``fit``,
    a true SD of 0.6 gives a mean estimate of 0.49. The full design is therefore simulated at
    the design SD_pc for a grid of true SDs, each with its own ``T_pass``. The power at an
    estimate is interpolated between the mean estimates of this grid, and ``sd_day`` is the
    true SD that belongs to the estimate.

    ``assurance`` averages the power over the sampling distribution of the estimate,
    ``sd_day_hat * sqrt(df / chi2_df)`` with the within-cell degrees of freedom of ``n``
    participants (default ``wp23.interim_n``), at ``n_draws`` quantiles.
    """
    n = n or plan.wp23.interim_n
    design = base_design(plan, fit=fit)
    rows = []
    for sd_day in INTERIM_SD_DAY:
        rng = np.random.default_rng(seed)  # equal draws for every SD give a smooth curve
        at_sd = replace(design, sd_day=sd_day)
        t_pass, _ = calibrate(plan, at_sd, reps, rng)
        mom = estimates(at_sd, reps, rng)
        rows.append((np.sqrt(mom.var_day.mean()), (mom.var_pc > t_pass).mean()))
    mean_hat, power = np.array(rows).T
    curve = interpolate.PchipInterpolator(mean_hat, power)

    hat = np.asarray(sd_day_hat, dtype=float)
    df = n * 2 * (design.replicates - 1) * (1.0 - plan.wp23.missing_rate)
    quantiles = stats.chi2.ppf((np.arange(n_draws) + 0.5) / n_draws, df)
    draws = hat[:, None] * np.sqrt(df / quantiles)
    return pd.DataFrame(
        {
            "sd_day_hat": hat,
            "sd_day": np.interp(hat, mean_hat, INTERIM_SD_DAY),
            "n_interim": n,
            "power_at_estimate": curve(np.clip(hat, mean_hat[0], mean_hat[-1])),
            "assurance": curve(np.clip(draws, mean_hat[0], mean_hat[-1])).mean(axis=1),
        }
    )


def reml_check(
    plan: Planning, reps: int, seed: int, sd_pc: float = 0.3, delta: float = 0.06
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Method-of-moments and REML estimates of the person-by-cue variance on the same replicates."""
    import statsmodels.formula.api as smf

    rng = np.random.default_rng(seed)
    design = base_design(plan, sd_pc=sd_pc, delta=delta)
    sim = simulate(design, reps, rng)
    mom = moments(sim["y"], sim["cond"])
    rows = []
    for r in range(reps):
        frame = long_frame(sim, r)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smf.mixedlm(
                "y ~ C(cond) + C(period)",
                frame,
                groups=frame["participant"],
                re_formula="1",
                vc_formula={"pc": "0 + is_a + is_b"},
            )
        fit = fit_reml(model)
        rows.append(
            {
                "rep": r,
                "var_pc_mom": float(mom.var_pc[r]),
                "var_pc_reml": float(fit.vcomp[0]),
                "var_person_reml": float(fit.cov_re.iloc[0, 0]),
                "var_day_reml": float(fit.scale),
                "var_day_mom": float(mom.var_day[r]),
            }
        )
    return pd.DataFrame(rows), sim


def long_frame(sim: dict[str, np.ndarray], rep: int) -> pd.DataFrame:
    """One replicate in long format without the missing journeys."""
    y, cond = sim["y"][rep], sim["cond"][rep]
    n, k = y.shape
    frame = pd.DataFrame(
        {
            "participant": np.repeat([f"P{i + 1:03d}" for i in range(n)], k),
            "period": np.tile(np.arange(1, k + 1), n),
            "cond": np.array(["control", "A", "B"])[cond.ravel()],
            "y": y.ravel(),
        }
    )
    frame["is_a"] = (frame["cond"] == "A").astype(float)
    frame["is_b"] = (frame["cond"] == "B").astype(float)
    return frame.dropna(subset=["y"]).reset_index(drop=True)


def key_values(power: pd.DataFrame, plan: Planning) -> dict[str, float]:
    """The G1 values of Section 4.2: pass power at the design SD_pc and no-benefit power at 0."""
    w = plan.wp23
    sel = power[(power.design == "proposed") & (power.delta == 0.0)]

    def get(sd_day: float, sd_pc: float, col: str) -> float:
        row = sel[np.isclose(sel.sd_day, sd_day) & np.isclose(sel.sd_pc, sd_pc)]
        return float(row[col].iloc[0])

    hi, lo, spc = w.sd_day_log_rate, w.sd_day_alternative, w.sd_person_by_cue_design
    return {
        "pass_power": get(hi, spc, "p_pass"),
        "no_benefit_power": get(hi, 0.0, "p_no_benefit"),
        "pass_power_low_sd": get(lo, spc, "p_pass"),
        "no_benefit_power_low_sd": get(lo, 0.0, "p_no_benefit"),
    }
