"""Simulated arms of a crossover trial: one cue, nine ways of using it.

The virtual passengers, journeys and calibration are those of
``msbench.closedloop.crossmodel``. Every arm uses cue family A:

``none``        no cue.
``full``        the cue always on at full intensity.
``tuned``       the cue always on at the population-optimal constant intensity.
``reactive``    full intensity from the first rating of 4 on.
``controller``  forecast-driven intensity: the population prior over persons and
                days (``crossmodel.Belief``), updated within the journey from the
                ratings, planned over the route preview. It minimises predicted
                sickness plus ``--d-prior`` times the squared intensity.
``no_preview``  as controller, with the provocation of the last trial in place of
                the route preview.
``on_off``      as controller, with the cue either off or at full intensity.
``matched``     the cue always on at the constant intensity that has the same
                disruption cost as the controller had on the same journey. The
                difference between both arms is the value of the timing.
``risk_rule``   the rule of WP3.2: the lowest intensity that keeps the forecast
                probability of MISC above ``s_crit`` at or below ``epsilon`` over
                the rest of the journey (``[controller]`` in ``planning.toml``).

Per arm the output gives the journey-mean sickness level (rating points at the
end of each two-minute trial, the stopping level after a stop), the mean cue
intensity (dose), the disruption cost ``d * x**2`` (rating-equivalent units),
the share of journeys that reached the stopping level, the share of the benefit
of the always-on cue that the arm keeps, and paired differences between arms.
``full_misc_reduction`` is this benefit relative to the level without a cue.

Run ``python -m msbench.closedloop.crossmodel_arms --help``.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..design.planning import load_planning
from ..population import usable_fit_table
from ..provenance import run_info, write_run_info
from .crossmodel import (
    AMPLITUDE,
    GRID,
    MU_E,
    ROUTES,
    STOP,
    Belief,
    Constant,
    Controller,
    calibrate_cell,
    sample_day,
    sample_truth,
)

ARMS = ("none", "full", "tuned", "reactive", "controller", "no_preview", "on_off", "matched",
        "risk_rule")  # fmt: skip
MEASURES = ("misc", "dose", "disruption", "stopped")
PAIRS = (
    ("controller", "none"),
    ("controller", "full"),
    ("controller", "tuned"),
    ("controller", "reactive"),
    ("controller", "matched"),
    ("controller", "no_preview"),
    ("on_off", "full"),
    ("risk_rule", "none"),
    ("risk_rule", "full"),
)


class Reactive:
    """Full intensity from the first rating at or above ``threshold`` on."""

    def __init__(self, threshold: float = 4.0):
        self.threshold, self.on = threshold, False

    def suggest(self, k, preview):
        return (0, 1.0 if self.on else 0.0)

    def observe(self, f, x, amp, rating, dis_rating):
        self.on = self.on or rating >= self.threshold


class NoPreview(Controller):
    """Controller that expects the provocation of the last trial for the rest of the journey."""

    last = float(np.mean(AMPLITUDE))

    def suggest(self, k, preview):
        return super().suggest(k, np.full(len(preview), self.last))

    def observe(self, f, x, amp, rating, dis_rating):
        self.last = amp
        super().observe(f, x, amp, rating, dis_rating)


class RiskRule(Controller):
    """Lowest intensity that bounds the forecast risk of strong symptoms (WP3.2).

    A candidate intensity is held for the rest of the journey. Its risk is the share
    of the belief whose predicted MISC exceeds ``s_crit`` at the end of any coming
    trial. If no intensity keeps the risk at or below ``epsilon``, the cue runs at full
    intensity. The proposal then also pauses the task, which this arm does not model.
    """

    def __init__(self, belief: Belief, family: int, eff: float, s_crit: float, epsilon: float):
        super().__init__(belief, family, eff)
        self.s_crit, self.epsilon = s_crit, epsilon

    def suggest(self, k, preview):
        b = self.b
        factor = np.maximum(1.0 - self.eff * GRID, 0.0)[:, None]
        zs, zf, k1 = b.zs[None], b.zf[None], np.exp(b.logk1)[None]
        above = np.zeros((GRID.size, b.n), dtype=bool)
        for amp in preview:
            drive = np.broadcast_to(factor * amp, above.shape)
            misc, zs, zf = b._trial(drive, zs, zf, k1)
            above |= misc > self.s_crit
        safe = np.flatnonzero(above @ b.w <= self.epsilon)
        return self.f, float(GRID[safe[0]]) if safe.size else 1.0


def run_detail(truth, day, policy) -> dict:
    """Journey-mean sickness, mean intensity, disruption cost, and whether the journey stopped."""
    state, n = None, day.amp.size
    trace, xs, stopped = [], [], False
    for k in range(n):
        f, x = policy.suggest(k, day.amp[k:])
        misc, state = truth.trial(f, x, float(day.amp[k]), state, day.day)
        xs.append(x)
        if misc >= STOP:
            stopped = True
            trace += [STOP] * (n - k)
            xs += [0.0] * (n - k - 1)
            break
        trace.append(misc)
        rating = float(np.clip(np.rint(misc + day.rating_noise[k]), 0.0, 10.0))
        policy.observe(f, x, float(day.amp[k]), rating, 0.0)
    xs = np.asarray(xs)
    return {
        "misc": float(np.mean(trace)),
        "dose": float(xs.mean()),
        "disruption": float(truth.disruption * np.mean(xs**2)),
        "stopped": stopped,
    }


def simulate_arms(args) -> list[dict]:
    (seed, gen, sigma_pc, sigma_day, fit, prior, tau1, tau2, x_pop, r, n_trials, n_part, d_w,
     route, s_crit, epsilon) = args  # fmt: skip
    rng = np.random.default_rng(seed)
    truth = sample_truth(gen, fit, sigma_pc, rng)
    days = [sample_day(rng, n_trials, sigma_day, route) for _ in range(2)]
    eff = r * MU_E[0]
    rows = []
    for j, day in enumerate(days):

        def belief(seed=seed + 7 + j):
            return Belief(np.random.default_rng(seed), n_part, prior, tau1, tau2, scale_e=r,
                          d_prior=d_w, sigma_day=sigma_day)  # fmt: skip

        switch = belief()
        switch.now = switch.later = np.array([0.0, 1.0])
        policies = {
            "none": Constant(0, 0.0),
            "full": Constant(0, 1.0),
            "tuned": Constant(0, x_pop),
            "reactive": Reactive(),
            "controller": Controller(belief(), 0, eff),
            "no_preview": NoPreview(belief(), 0, eff),
            "on_off": Controller(switch, 0, eff),
            "risk_rule": RiskRule(belief(), 0, eff, s_crit, epsilon),
        }
        found = {arm: run_detail(truth, day, policy) for arm, policy in policies.items()}
        x_same = float(np.sqrt(found["controller"]["disruption"] / truth.disruption))
        found["matched"] = run_detail(truth, day, Constant(0, x_same))
        head = {"seed": seed, "generator": gen, "sigma_pc": sigma_pc, "sigma_day": sigma_day}
        rows += [{**head, "journey": j, "arm": arm, **found[arm]} for arm in ARMS]
    return rows


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["generator", "sigma_pc", "sigma_day"]
    per = frame.groupby([*keys, "seed", "arm"])[list(MEASURES)].mean()
    wide = per.unstack("arm")
    rows = []
    for key, g in wide.groupby(level=keys):
        out = dict(zip(keys, key, strict=True))
        out["n"] = len(g)
        for arm in ARMS:
            for m in MEASURES:
                out[f"{arm}_{m}"] = float(g[(m, arm)].mean())
        benefit = out["none_misc"] - out["full_misc"]
        out["full_misc_reduction"] = benefit / out["none_misc"]
        for arm in ARMS[2:]:
            out[f"{arm}_benefit_kept"] = (out["none_misc"] - out[f"{arm}_misc"]) / benefit
            out[f"{arm}_cue_saved"] = 1.0 - out[f"{arm}_dose"] / out["full_dose"]
        for a, b in PAIRS:
            for m in ("misc", "dose", "disruption"):
                d = (g[(m, a)] - g[(m, b)]).to_numpy()
                se = d.std(ddof=1) / np.sqrt(d.size)
                name = f"{a}_minus_{b}_{m}"
                out[name] = float(d.mean())
                out[f"{name}_lo"] = float(d.mean() - 1.96 * se)
                out[f"{name}_hi"] = float(d.mean() + 1.96 * se)
                out[f"{name}_sd"] = float(d.std(ddof=1))
        rows.append(out)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    gens = ["oman", "leaky_dose", "svc_hill_lag2", "oman_hill"]
    ap.add_argument("--generators", nargs="+", default=gens)
    ap.add_argument("--sigma-pc", nargs="+", type=float, default=[0.1])
    ap.add_argument("--sigma-day", nargs="+", type=float, default=[0.3])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--particles", type=int, default=400)
    ap.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    ap.add_argument("--out", type=Path, default=Path("results/crossmodel_arms"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--route", choices=ROUTES, default="default")
    ap.add_argument(
        "--d-prior",
        type=float,
        default=0.85,
        help="disruption weight of the controller (population mean 0.85)",
    )
    a = ap.parse_args(argv)

    t0 = time.time()
    fits = usable_fit_table()
    log_k1 = np.log(fits.k1.to_numpy())
    prior = (float(log_k1.mean()), float(log_k1.std(ddof=1)))
    tau1, tau2 = float(fits.tau1.median()), float(fits.tau2.median())
    rule = load_planning().controller
    rng = np.random.default_rng(a.seed)
    cells = [(g, spc, sd) for g in a.generators for spc in a.sigma_pc for sd in a.sigma_day]
    cal_args = [(*c, fits, prior, tau1, tau2, a.trials, a.route) for c in cells]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        calib = list(pool.map(calibrate_cell, cal_args))
        jobs = []
        for ci, ((g, spc, sd), (x_pop, r)) in enumerate(zip(cells, calib, strict=True)):
            for i in range(a.n):
                fit = fits.iloc[int(rng.integers(len(fits)))]
                seed = a.seed * 1_000_000 + ci * max(a.n, 10_000) + i
                jobs.append((seed, g, spc, sd, fit, prior, tau1, tau2, x_pop, r, a.trials,
                             a.particles, a.d_prior, a.route, rule.s_crit_misc,
                             rule.epsilon))  # fmt: skip
        rows = [row for chunk in pool.map(simulate_arms, jobs, chunksize=4) for row in chunk]
    frame = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(a.out / "journeys.csv", index=False, float_format="%.6g")
    summary = summarise(frame)
    summary.to_csv(a.out / "summary.csv", index=False, float_format="%.4g")
    cell_info = {
        f"{c[0]}/{c[1]}/{c[2]}": {
            "population_intensity": round(x, 3),
            "efficacy_scale": round(rr, 3),
        }
        for c, (x, rr) in zip(cells, calib, strict=True)
    }
    params = {k: v for k, v in vars(a).items() if k not in ("out", "seed", "workers")}
    info = run_info("msbench.closedloop.crossmodel_arms", params, a.seed) | {
        "cells": cell_info,
        "risk_rule": {"s_crit": rule.s_crit_misc, "epsilon": rule.epsilon},
        "minutes": round((time.time() - t0) / 60.0, 1),
    }
    write_run_info(a.out, {"crossmodel_arms": info})
    print(summary.round(3).T.to_string())


if __name__ == "__main__":
    main()
