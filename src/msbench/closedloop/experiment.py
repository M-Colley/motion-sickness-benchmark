"""Closed-loop comparison of cue selection policies on virtual passengers.

Run ``python -m msbench.closedloop.experiment --help``. Every policy meets the
same passengers, journeys and noise draws. Costs are noise-free totals over
the journey in rating-equivalent units (sickness level at the end of each
trial plus disruption cost), so lower is better.

Reference values per passenger and journey:

``ref_none``, ``ref_full``
    No cue and full-intensity cue throughout.
``ref_clairvoyant``
    Lowest total cost over all constant intensities and all linear ramps,
    found by simulating the true passenger. It is a lower bound that no
    learner without knowledge of the passenger can be expected to reach.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from .. import metrics
from ..entrants import TIME_UNIT
from ..population import individual_oman_entrant, usable_fit_table
from .environment import CueEnv, Journey, Passenger, sample_journey, sample_passengers

_BASE = dict(
    n_trials=20, efficacy_mean=0.3, gating=0.0, disruption=(0.2, 1.5), amplitude=(0.8, 2.0)
)
SCENARIOS = {
    # Provoking journey, cue of moderate efficacy and low to moderate disruption.
    "base": _BASE,
    # Disruption of the same order as the comfort benefit: "do nothing" is near-optimal.
    "marginal": {**_BASE, "disruption": (0.5, 2.5), "amplitude": (0.5, 1.5)},
    # More effective cue.
    "strong": {**_BASE, "efficacy_mean": 0.5},
    # Efficacy decays as sickness builds up (late intervention is weaker).
    "gated": {**_BASE, "gating": 3.0},
    # Twice the number of trials.
    "long": {**_BASE, "n_trials": 40},
}
POLICY_NAMES = (
    "none",
    "full",
    "half",
    "random",
    "bo_level",
    "dbo_level",
    "bo_increment",
    "dbo_increment",
    "state_gp",
    "greybox",
    "greybox_no_transfer",
    "greybox_plan",
    "greybox_design",
    "greybox_probe",
)
# Available by name and left out of the default set. The context policies need
# dbo-torch 0.3.0 or newer, "risk_bounded" is the WP3.2 chance-constrained
# controller. results/closedloop holds no runs of
# them, so the published tables keep matching the default command.
OPTIONAL_POLICY_NAMES = ("dbo_context", "bo_context", "risk_bounded")


def make_policy(
    name: str,
    prior_log_k1: tuple[float, float],
    tau1: float,
    tau2: float,
    prior_disruption: float = 0.85,
):
    """Policy by name. The other arguments are population values for the mechanistic learners."""
    from . import policies as P

    population = dict(
        tau1=tau1, tau2=tau2, prior_log_k1=prior_log_k1, prior_disruption=prior_disruption
    )

    if name == "none":
        return P.FixedPolicy(0.0, name=name)
    if name == "full":
        return P.FixedPolicy(1.0, name=name)
    if name == "half":
        return P.FixedPolicy(0.5, name=name)
    if name == "random":
        return P.RandomPolicy(name=name)
    if name in ("bo_level", "dbo_level", "bo_increment", "dbo_increment"):
        kind, target = name.split("_")
        return P.DBOPolicy(stationary=kind == "bo", target=target, name=name)
    if name == "risk_bounded":
        return P.RiskBoundedPolicy(**population, name=name)
    if name in OPTIONAL_POLICY_NAMES:
        # "bo_context" pins alpha = 1 and keeps the context.
        return P.DBOContextPolicy(stationary=name == "bo_context", name=name)
    if name == "state_gp":
        return P.StateGPPolicy(name=name)
    if name in ("greybox", "greybox_no_transfer"):
        return P.GreyBoxPolicy(**population, transfer=name == "greybox", name=name)
    if name in ("greybox_plan", "greybox_design", "greybox_probe"):
        # Plans to the end of the journey and averages eight parameter draws.
        # "design" spends six trials on an on-off contrast first; "probe"
        # keeps the on-off contrast for the whole journey (estimation only).
        design = {"greybox_plan": 0, "greybox_design": 6, "greybox_probe": 10_000}[name]
        return P.GreyBoxPolicy(
            **population, horizon=None, n_draws=8, design_trials=design, name=name
        )
    raise KeyError(name)


def reference_costs(env: CueEnv) -> dict[str, float]:
    n = env.journey.n_trials
    grid = np.linspace(0.0, 1.0, 21)
    constant = [env.rollout(np.full(n, x))[0] for x in grid]
    best_x = float(grid[int(np.argmin(constant))])
    ramps = [
        env.rollout(np.linspace(a, b, n))[0]
        for a in np.linspace(0.0, 1.0, 6)
        for b in np.linspace(0.0, 1.0, 6)
    ]
    return {
        "ref_none": constant[0],
        "ref_full": constant[-1],
        "ref_best_constant": float(min(constant)),
        "ref_best_constant_x": best_x,
        "ref_clairvoyant": float(min(min(constant), min(ramps))),
    }


def run_journey(policy, passenger: Passenger, journey: Journey, seed: int) -> dict[str, float]:
    env = CueEnv(passenger, journey, seed=seed)
    policy.reset(journey.n_trials, seed)
    total, xs, miscs = 0.0, [], []
    while not env.done:
        ctx = env.context()
        result = env.step(policy.suggest(ctx))
        policy.observe(ctx, result)
        total += result.true_cost
        xs.append(result.x)
        miscs.append(result.true_misc)
    total += env.stop_at * (journey.n_trials - len(xs))
    out = {
        "total_cost": total,
        "final_misc": miscs[-1],
        "peak_misc": max(miscs),
        "mean_x": float(np.mean(xs)),
        "late_x": float(np.mean(xs[-5:])),
        "stopped": float(env.stopped),
        "n_trials_run": float(len(xs)),
    }
    alphas = getattr(policy, "alphas", None)
    if alphas:
        out["alpha_final"] = alphas[-1]
    if hasattr(policy, "posterior_mean"):
        out.update({f"post_{k}": v for k, v in policy.posterior_mean().items()})
        for n in (4, 6, 10, 20, 40):
            if len(policy.trace) >= n:
                out[f"post_efficacy_at_{n}"] = policy.trace[n - 1]["efficacy"]
                out[f"post_k1_at_{n}"] = policy.trace[n - 1]["k1"]
    return out


def _work(args) -> list[dict]:
    index, passenger, journey, names, population = args
    import torch

    torch.set_num_threads(1)
    refs = reference_costs(CueEnv(passenger, journey, seed=index))
    rows = []
    for name in names:
        policy = make_policy(name, *population)
        t0 = time.time()
        res = run_journey(policy, passenger, journey, seed=index)
        rows.append(
            {
                "passenger": index,
                "policy": name,
                **res,
                **refs,
                "seconds": time.time() - t0,
                **{f"true_{k}": v for k, v in asdict(passenger).items()},
            }
        )
    return rows


def usable_fits(fits: pd.DataFrame, margin: float = 0.01) -> pd.DataFrame:
    """Individual fits with every fitted parameter away from its search bounds.

    The bounds are those of ``individual_oman_entrant``: the declared bounds of
    the msmodels parameters, a time constant no shorter than the step, and a
    time constant declared ``below`` another one no longer than it. A value
    counts as at a bound when it lies within ``margin`` of its search range
    from that bound, on the scale of the fit (log10 for log-scaled parameters).
    """
    entrant = individual_oman_entrant()
    specs = {s.name: s for s in entrant.accumulator.param_specs()}

    def scaled(name: str, values) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        return np.log10(values) if specs[name].log else values

    ok = np.ones(len(fits), dtype=bool)
    for name in entrant.fit:
        s = specs[name]
        floor = max(s.bounds[0], 1.0 / entrant.fs) if s.unit == TIME_UNIT else s.bounds[0]
        lo, hi = scaled(name, [floor, s.bounds[1]])
        tol = margin * (hi - lo)
        value = scaled(name, fits[name])
        ok &= (value > lo + tol) & (value < hi - tol)
        up = getattr(s, "below", None)
        if up in entrant.fit:
            ok &= scaled(up, fits[up]) - value > tol
    return fits[ok].reset_index(drop=True)


def run_experiment(
    scenario: str = "base",
    n_passengers: int = 40,
    policies: tuple[str, ...] = POLICY_NAMES,
    seed: int = 0,
    workers: int | None = None,
) -> pd.DataFrame:
    cfg = SCENARIOS[scenario]
    fits = usable_fit_table()
    rng = np.random.default_rng(seed)
    passengers = sample_passengers(
        fits,
        n_passengers,
        rng,
        efficacy_mean=cfg["efficacy_mean"],
        gating=cfg["gating"],
        disruption=cfg["disruption"],
    )
    journeys = [
        sample_journey(cfg["n_trials"], rng, *cfg["amplitude"]) for _ in range(n_passengers)
    ]
    log_k1 = np.log(fits.k1.to_numpy())
    prior = (float(log_k1.mean()), float(log_k1.std(ddof=1)))
    tau1, tau2 = float(fits.tau1.median()), float(fits.tau2.median())
    # Like the gain, the disruption starts at its mean in the population of the scenario.
    population = (prior, tau1, tau2, float(np.mean(cfg["disruption"])))
    jobs = [
        (seed * 10_000 + i, passengers[i], journeys[i], policies, population)
        for i in range(n_passengers)
    ]
    workers = workers or max((os.cpu_count() or 2) - 2, 1)
    if workers == 1:
        chunks = [_work(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks = list(pool.map(_work, jobs))
    frame = pd.DataFrame([row for chunk in chunks for row in chunk])
    frame.insert(0, "scenario", scenario)
    frame["regret"] = frame["total_cost"] - frame["ref_clairvoyant"]
    n_trials = cfg["n_trials"]
    frame["regret_per_trial"] = frame["regret"] / n_trials
    frame["cost_per_trial"] = frame["total_cost"] / n_trials
    return frame


def run_info(scenarios, n_passengers: int, policies, seed: int) -> dict:
    """Settings and package versions behind a result folder.

    The optimiser policies follow the installed versions of PyTorch, BoTorch
    and dbo-torch to the last digit, so a result table is only reproducible
    together with this record.
    """
    modules = {
        "motion-sickness-benchmark": "msbench",
        "motion-sickness-models": "msmodels",
        "dbo-torch": "dbo_torch",
        "botorch": "botorch",
        "gpytorch": "gpytorch",
        "torch": "torch",
        "numpy": "numpy",
        "scipy": "scipy",
        "pandas": "pandas",
    }
    packages = {}
    for name, module in modules.items():
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        # The imported module is what ran. Its version wins over the package
        # metadata, which an interrupted upgrade can leave behind.
        try:
            version = getattr(importlib.import_module(module), "__version__", None)
        except ImportError:
            version = None
        packages[name] = version or dist.version
        direct = dist.read_text("direct_url.json")
        commit = json.loads(direct).get("vcs_info", {}).get("commit_id") if direct else None
        if commit:
            packages[name] += f" (commit {commit[:7]})"
    return {
        "scenarios": list(scenarios),
        "passengers_per_scenario": n_passengers,
        "policies": list(policies),
        "seed": seed,
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": packages,
    }


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, policy), g in frame.groupby(["scenario", "policy"], sort=False):
        row = {"scenario": scenario, "policy": policy, "n": len(g)}
        for col in ("cost_per_trial", "regret_per_trial", "final_misc", "mean_x"):
            row[col] = float(g[col].mean())
            row[f"{col}_lo"], row[f"{col}_hi"] = metrics.bootstrap_ci(g[col].to_numpy())
        row["stopped"] = float(g["stopped"].mean())
        gap = g["ref_none"] - g["ref_clairvoyant"]
        row["gap_closed"] = float((g["ref_none"] - g["total_cost"]).sum() / gap.sum())
        row["worse_than_none"] = float((g["total_cost"] > g["ref_none"] + 1e-9).mean())
        if "alpha_final" in g and g["alpha_final"].notna().any():
            row["alpha_median"] = float(g["alpha_final"].median())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["scenario", "regret_per_trial"], ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="*", default=["base"], choices=list(SCENARIOS))
    parser.add_argument("--n", type=int, default=40, help="virtual passengers per scenario")
    parser.add_argument(
        "--policies",
        nargs="*",
        default=list(POLICY_NAMES),
        help="default: "
        + " ".join(POLICY_NAMES)
        + "; by name only: "
        + " ".join(OPTIONAL_POLICY_NAMES),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", default="results/closedloop")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for scenario in args.scenarios:
        t0 = time.time()
        frame = run_experiment(scenario, args.n, tuple(args.policies), args.seed, args.workers)
        frames.append(frame)
        print(f"scenario {scenario}: {len(frame)} journeys in {time.time() - t0:.0f} s", flush=True)
    journeys = pd.concat(frames, ignore_index=True)
    # Run times differ between runs. They go to run_info.json, so that journeys.csv
    # is identical whenever the code and the package versions are.
    cpu_minutes = (journeys.groupby("policy", sort=False)["seconds"].sum() / 60).round(1).to_dict()
    journeys = journeys.drop(columns="seconds")
    journeys.to_csv(out / "journeys.csv", index=False, float_format="%.6g")
    summary = summarise(journeys)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.6g")
    # The record comes before the secondary tables, which can be rebuilt from journeys.csv.
    info = run_info(args.scenarios, args.n, args.policies, args.seed)
    info["cpu_minutes_by_policy"] = cpu_minutes
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    from .analysis import write_tables

    write_tables(out, journeys)
    cols = ["scenario", "policy", "cost_per_trial", "regret_per_trial", "gap_closed",
            "final_misc", "mean_x", "stopped", "worse_than_none"]  # fmt: skip
    print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
