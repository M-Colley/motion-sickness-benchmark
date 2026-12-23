"""``msbench design {h3,g1,h1,load,macros,simulate-data,prereg-check,crosscheck,replicate,all}``."""

from __future__ import annotations

import argparse
import os
import sys
import time
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..provenance import run_info, write_run_info
from ._common import write_csv
from .planning import Planning, load_planning

STEPS = ("h3", "g1", "h1", "load", "macros", "simulate-data", "prereg-check", "crosscheck",
         "replicate", "all")  # fmt: skip
REPO = Path(__file__).resolve().parents[3]

# Replicates per mode. The quick mode keeps `msbench design all --quick` under 5 minutes in CI.
SETTINGS = {
    "quick": {"h3_reps": 2000, "h3_mixedlm": 5, "h3_export": 200, "g1_reps": 1000,
              "g1_boot_reps": 200, "g1_boots": 200, "g1_reml": 20, "g1_interim_reps": 50},
    "full": {"h3_reps": 20000, "h3_mixedlm": 10, "h3_export": 500, "g1_reps": 20000,
             "g1_boot_reps": 4000, "g1_boots": 1000, "g1_reml": 200, "g1_interim_reps": 1000},
}  # fmt: skip


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("design", help="design analysis and pre-registration checks (CALM-RIDE)")
    p.add_argument("step", choices=STEPS)
    p.add_argument("--quick", action="store_true", help="fewer replicates (CI)")
    p.add_argument("--out", default=None, help="results/design, or data/sim/<study>")
    p.add_argument("--data", default="data/sim", help="folder of the simulated datasets")
    p.add_argument("--study", choices=("wp13", "wp23", "wp43"), help="for simulate-data")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--planning", default=None, help="planning.toml to use instead of the default")
    p.add_argument("--rscript", default=None, help="Rscript executable for crosscheck")
    p.add_argument("--reps", type=int, default=200, help="simulated studies per cell (replicate)")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="for replicate")
    p.add_argument(
        "--routes", default="results/routes", help='planned routes, "none" to skip them (replicate)'
    )
    p.add_argument("--trial-n", type=int, help="participants of WP4.3, if not planned (replicate)")
    p.add_argument("--test-n", type=int, help="cue-free test journeys of H1 (replicate)")
    p.add_argument(
        "--preview-s",
        type=float,
        help="preview of the forecast-driven arm, if not planned (replicate)",
    )
    p.add_argument(
        "--studies",
        nargs="+",
        choices=("trial_alternating", "forecast", "trial_planned"),
        help="simulated studies to run, all by default (replicate)",
    )
    p.add_argument(
        "--log-rate-shift",
        type=float,
        default=0.0,
        help="shift of the mean log build-up rate, negative for fewer sick passengers (replicate)",
    )
    p.set_defaults(func=main)


def _mode(args) -> dict[str, int]:
    return SETTINGS["quick" if args.quick else "full"]


def step_h3(plan: Planning, out: Path, args) -> None:
    from . import h3

    s = _mode(args)
    write_csv(h3.analytic_grid(plan), out / "h3_grid.csv")
    write_csv(h3.n_required_table(plan), out / "h3_n_required.csv")
    write_csv(
        h3.simulated_power(plan, s["h3_reps"], args.seed, s["h3_mixedlm"]),
        out / "h3_simulated.csv",
    )
    from .figure import power_vs_margin

    power_vs_margin(plan, out / "power_vs_margin.pdf")
    # Shared replicates for the R replication: reference cell, correlated outcomes.
    p = plan.wp43
    rng = np.random.default_rng(args.seed + 1)
    sim = h3.simulate_outcomes(plan, s["h3_export"], rng, rho=max(p.rho_outcomes))
    frames = [h3.long_frame(sim, r).assign(rep=r) for r in range(s["h3_export"])]
    write_csv(pd.concat(frames, ignore_index=True), out / "crosscheck/data/h3_reps.csv", digits=12)
    tests = h3.paired_tests(sim, p.margin, p.alpha_one_sided)
    reps = np.arange(s["h3_export"])
    write_csv(
        pd.DataFrame({"rep": reps, "t_ni": tests["t_ni"], "t_sup": tests["t_sup"]}),
        out / "crosscheck/python/h3_reps_stats.csv",
    )
    write_csv(
        pd.DataFrame(
            {
                "quantity": ["power_ni", "power_sup", "power_joint"],
                "value": [
                    tests["ni"].mean(),
                    tests["sup"].mean(),
                    (tests["ni"] & tests["sup"]).mean(),
                ],
            }
        ),
        out / "crosscheck/python/h3_reps_power.csv",
    )
    for name in ("h3_grid", "h3_n_required"):
        write_csv(pd.read_csv(out / f"{name}.csv"), out / f"crosscheck/python/{name}.csv")
    write_run_info(out, {"h3": run_info("design h3", s, args.seed)})


def step_g1(plan: Planning, out: Path, args) -> None:
    from . import g1
    from .analysis import wp23

    s = _mode(args)
    designs = g1.alternative_designs(plan)
    designs[wp23.DESIGN] = g1.base_design(plan, fit=wp23.FittedRates(plan, args.seed))
    thresholds, power = g1.power_table(
        plan, s["g1_reps"], s["g1_boot_reps"], s["g1_boots"], args.seed, designs=designs
    )
    write_csv(thresholds, out / "g1_thresholds.csv")
    write_csv(power[power.design.isin(["proposed", wp23.DESIGN])], out / "g1_power.csv")
    write_csv(power, out / "g1_alternatives.csv")
    proposed = thresholds[thresholds.design == "proposed"].drop_duplicates("sd_day")
    write_csv(proposed[["sd_day", "t_pass", "t_pass_se"]], out / "crosscheck/python/g1_t_pass.csv")
    check, sim = g1.reml_check(plan, s["g1_reml"], args.seed + 2)
    mom = g1.moments(sim["y"], sim["cond"])
    check["delta_mom"] = mom.delta
    write_csv(check, out / "g1_reml_check.csv")
    frames = [g1.long_frame(sim, r).assign(rep=r) for r in range(s["g1_reml"])]
    write_csv(pd.concat(frames, ignore_index=True), out / "crosscheck/data/g1_reps.csv", digits=12)
    write_csv(check, out / "crosscheck/python/g1_reps.csv")
    interim = g1.achieved_power(
        (plan.wp23.sd_day_alternative, plan.wp23.sd_day_log_rate, 0.6),
        plan,
        designs[wp23.DESIGN].fit,
        reps=s["g1_interim_reps"],
        seed=args.seed,
    )
    write_csv(interim, out / "g1_interim.csv")
    write_run_info(out, {"g1": run_info("design g1", s, args.seed)})


def step_h1(plan: Planning, out: Path, args) -> None:
    from . import h1

    write_csv(h1.precision_table(plan), out / "h1_precision.csv")
    write_csv(h1.false_alarm_table(plan), out / "h1_false_alarms.csv")
    for name in ("h1_precision", "h1_false_alarms"):
        write_csv(pd.read_csv(out / f"{name}.csv"), out / f"crosscheck/python/{name}.csv")
    write_run_info(out, {"h1": run_info("design h1", {}, None)})


def step_load(plan: Planning, out: Path, args) -> None:
    from . import load

    write_csv(load.load_table(plan), out / "load.csv")
    write_csv(load.peak_table(plan), out / "load_peaks.csv")
    write_csv(load.site_peaks(plan), out / "load_sites.csv")
    write_csv(load.site_quarter_table(plan), out / "load_quarters.csv")
    write_csv(load.load_table(plan), out / "crosscheck/python/load.csv")
    write_run_info(out, {"load": run_info("design load", {}, None)})


def collect_values(plan: Planning, out: Path) -> dict[str, float]:
    from . import g1, h1, h3, load

    values = {f"h3.{k}": v for k, v in h3.key_values(plan).items()}
    values |= {f"h1.{k}": v for k, v in h1.key_values(plan).items()}
    values |= {f"load.{k}": v for k, v in load.totals(plan).items()}
    values |= {
        f"load.{r.quantity}": r.value
        for r in load.load_table(plan).itertuples()
        if r.quantity.startswith("peak_")
    }
    values |= {
        "plan.schedule.months": 3 * plan.schedule.quarters,
        "plan.schedule.quarters": plan.schedule.quarters,
    }
    power_path = out / "g1_power.csv"
    if power_path.exists():
        values |= {f"g1.{k}": v for k, v in g1.key_values(pd.read_csv(power_path), plan).items()}
    p = plan.wp43
    values |= {
        "plan.wp43.n": p.n,
        "plan.wp43.margin": p.margin,
        "plan.wp43.comfort_cost": p.comfort_cost,
        "plan.wp43.sd_paired_misc": p.sd_paired_misc,
        "plan.wp43.sd_paired_high": p.sd_paired_misc_range[1],
    }
    return values


def step_macros(plan: Planning, out: Path, args) -> bool:
    from .macros import write_numbers_tex

    values = collect_values(plan, out)
    write_numbers_tex(values, out / "numbers.tex")
    with open(Path(__file__).with_name("expected.toml"), "rb") as fh:
        expected = tomllib.load(fh)["values"]
    rows = []
    for key, (target, tol) in expected.items():
        got = values.get(key, float("nan"))
        rows.append(
            {
                "quantity": key,
                "expected": target,
                "tolerance": tol,
                "obtained": got,
                "difference": got - target,
                "reproduced": bool(abs(got - target) <= tol + 1e-9),
            }
        )
    table = pd.DataFrame(rows)
    write_csv(table, out / "reproduction.csv")
    failed = table[~table.reproduced]
    if not failed.empty:
        print("Not reproduced within tolerance:\n" + failed.to_string(index=False))
    return failed.empty


def step_simulate(plan: Planning, args) -> None:
    from .simulate import STUDIES, simulate_study

    studies = [args.study] if args.study else list(STUDIES)
    for study in studies:
        out = Path(args.out) if (args.out and args.study) else Path(args.data) / study
        print(simulate_study(study, plan, out, args.seed, quick=args.quick))


def step_prereg(plan: Planning, out: Path, args) -> bool:
    from .check import prereg_check

    outcome = prereg_check(plan, out, Path(args.data), args.seed, args.quick)
    for study, ok in outcome.items():
        print(f"prereg-check {study}: {'PASS' if ok else 'FAIL'}")
    write_run_info(out, {"prereg_check": run_info("design prereg-check", outcome, args.seed)})
    return all(outcome.values())


def step_crosscheck(out: Path, args) -> bool:
    from .crosscheck import compare, run_r, write_report

    run_r(out, args.rscript, REPO)
    table = compare(out)
    ok = write_report(table, out / "crosscheck" / "crosscheck.md")
    print(table.to_string(index=False))
    return ok


def step_replicate(plan: Planning, out: Path, args) -> None:
    from .replicate import run

    if args.trial_n:
        plan = replace(plan, wp43=replace(plan.wp43, n=args.trial_n))
    if args.test_n:  # one control journey per participant of WP2.3
        plan = replace(plan, wp23=replace(plan.wp23, n=args.test_n))
    if args.preview_s is not None:
        plan = replace(plan, controller=replace(plan.controller, preview_s=args.preview_s))
    summary, frames = run(
        plan,
        args.reps,
        args.seed,
        args.workers,
        None if args.routes == "none" else Path(args.routes),
        quick=args.quick,
        log_rate_shift=args.log_rate_shift,
        studies=args.studies,
    )
    write_csv(summary, out / "replicates_summary.csv")
    for name, frame in frames.items():
        write_csv(frame, out / f"replicates_{name}.csv")
    params = {
        "reps": args.reps,
        "quick": args.quick,
        "studies": list(frames),
        "trial_n": plan.wp43.n,
        "test_n": plan.wp23.n,
        "log_rate_shift": args.log_rate_shift,
        "preview_s": plan.controller.preview_s,
    }
    write_run_info(out, {"replicate": run_info("design replicate", params, args.seed)})
    decisions = summary[summary.quantity.str.contains("reject|^h1$|^h3$")]
    print(decisions.round(3).to_string(index=False))


def main(args: argparse.Namespace) -> None:
    plan = load_planning(Path(args.planning) if args.planning else None)
    if args.step == "simulate-data":
        step_simulate(plan, args)
        return
    out = Path(args.out or "results/design")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ok = True
    if args.step in ("h3", "all"):
        step_h3(plan, out, args)
    if args.step in ("g1", "all"):
        step_g1(plan, out, args)
    if args.step in ("h1", "all"):
        step_h1(plan, out, args)
    if args.step in ("load", "all"):
        step_load(plan, out, args)
    if args.step in ("macros", "all", "g1"):
        step_macros(plan, out, args)
    if args.step in ("prereg-check", "all"):
        ok &= step_prereg(plan, out, args)
    if args.step == "crosscheck":
        ok &= step_crosscheck(out, args)
    if args.step == "replicate":  # 200 studies per cell take about 30 min on two cores
        step_replicate(plan, out, args)
    print(f"design {args.step}: {time.time() - t0:.0f} s, outputs in {out}")
    if not ok:
        sys.exit(1)
