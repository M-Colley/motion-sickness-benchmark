"""Rerun the commands behind the committed folders in ``results/``.

    python scripts/rerun_results.py --list
    python scripts/rerun_results.py --jobs 3 --workers 4
    python scripts/rerun_results.py --only routes crossmodel

Later stages read the tables of earlier ones, so a stage starts when all runs of the stage
before it have ended without an error. The output of a run goes to ``.cache/rerun/<run>.log``.
The AutoGluon baseline needs Python 3.12 or 3.13, the optimiser policies need PyTorch, and the
crosscheck needs Rscript. ``--python`` gives a run its own interpreter, for example
``--python prediction=.venv-automl/bin/python``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ".cache/rerun"  # relative, because some run records name the input folder


@dataclass(frozen=True)
class Run:
    """Commands that run one after the other: modules with arguments, or ``copy FROM TO``."""

    name: str
    stage: int
    commands: tuple[str, ...]


def _arms(route: str, weight: str) -> Run:
    name = f"crossmodel_arms_{route}_d{weight}"
    options = f"--n 500 --route {route} --d-prior {weight} --out results/{name}"
    return Run(name, 2, (f"msbench.closedloop.crossmodel_arms {options} --workers WORKERS",))


def _two_studies(name: str, options: str) -> Run:
    out = f"--out results/design/two_studies/{name} --workers WORKERS"
    return Run(f"two_studies_{name}", 2, (f"msbench.cli design replicate {options} {out}",))


def _validation(route: str) -> Run:
    drive = f"{WORK}/drive_{route}"
    synthetic = f"msbench.cli routes synthetic --route {route} --out {drive}"
    validate = f"msbench.cli routes validate --route {route} --drive {drive}"
    return Run(f"routes_validation_{route}", 2, (synthetic, validate))


RUNS = (
    Run(
        "prediction",
        1,
        (
            "msbench.cli run --tiers published structure automl --workers WORKERS"
            " --out results/prediction",
        ),
    ),
    Run("population", 1, ("msbench.cli population",)),
    Run(
        "routes",
        1,
        (
            "msbench.cli routes build",
            f"msbench.cli routes build --config routes/config_no_stops.toml --out {WORK}/no_stops",
            f"copy {WORK}/no_stops/summary.csv results/routes/summary_no_stops.csv",
        ),
    ),
    Run(
        "closedloop",
        2,
        (
            "msbench.closedloop.experiment --n 48 --workers WORKERS"
            " --scenarios base marginal strong gated long",
        ),
    ),
    Run(
        "crossmodel",
        2,
        ("msbench.closedloop.crossmodel --n 500 --sigma-day 0.3 --workers WORKERS",),
    ),
    *(_validation(route) for route in ("G1", "G2", "G3", "L1", "L2", "L3")),
    *(_arms(route, w) for route in ("default", "mixed", "planned") for w in ("0.4", "0.85")),
    # one run, because all three commands update results/design/run_info.json
    Run(
        "design",
        2,
        (
            "msbench.cli design all --out results/design",
            "msbench.cli design crosscheck --out results/design",
            "msbench.cli design replicate --reps 200 --out results/design --workers WORKERS",
        ),
    ),
    *(
        _two_studies(
            f"rate_{shift}", f"--trial-n 84 --test-n 84 --log-rate-shift {shift} --routes none"
        )
        for shift in ("0", "-0.3", "-0.6")
    ),
    *(
        _two_studies(f"preview_{s}", f"--trial-n 84 --studies trial_alternating --preview-s {s}")
        for s in ("100", "160")
    ),
    Run("figures", 3, ("msbench.cli figures", "msbench.cli figures vision")),
)


def execute(run: Run, python: str, workers: int) -> bool:
    """Run all commands of ``run`` and stop at the first one that fails."""
    log = ROOT / WORK / f"{run.name}.log"
    paths = [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
    env = {"SOURCE_DATE_EPOCH": "0"} | os.environ  # equal figures give equal PDF files
    env |= {"PYTHONPATH": os.pathsep.join(filter(None, paths)), "PYTHONUTF8": "1"}
    threads = ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]
    if run.name != "prediction":  # the learners of AutoGluon use OpenMP threads
        threads.append("OMP_NUM_THREADS")
    env |= dict.fromkeys(threads, "1")  # the runs use processes
    start = time.time()
    with log.open("w", encoding="utf-8") as out:
        for command in run.commands:
            args = [str(workers) if a == "WORKERS" else a for a in command.split()]
            print("$", *args, file=out, flush=True)
            if args[0] == "copy":
                shutil.copyfile(ROOT / args[1], ROOT / args[2])
                continue
            done = subprocess.run(
                [python, "-m", *args], cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT
            )
            if done.returncode:
                print(f"{run.name}: FAILED, see {log}", flush=True)
                return False
    print(f"{run.name}: done in {(time.time() - start) / 60:.1f} min", flush=True)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--list", action="store_true", help="print the commands and stop")
    ap.add_argument("--only", nargs="+", default=[""], help="keep runs whose name starts with this")
    ap.add_argument("--jobs", type=int, default=2, help="runs at the same time")
    ap.add_argument("--workers", type=int, default=4, help="processes of one run")
    ap.add_argument("--python", nargs="+", default=[], metavar="RUN=PATH", help="interpreters")
    a = ap.parse_args()
    runs = [r for r in RUNS if r.name.startswith(tuple(a.only))]
    if a.list:
        for r in runs:
            print(f"[{r.stage}] {r.name}", *r.commands, sep="\n      ")
        return
    python = dict(p.split("=", 1) for p in a.python)
    (ROOT / WORK).mkdir(parents=True, exist_ok=True)
    for stage in sorted({r.stage for r in runs}):
        now = [r for r in runs if r.stage == stage]
        with ThreadPoolExecutor(a.jobs) as pool:
            ok = list(
                pool.map(lambda r: execute(r, python.get(r.name, sys.executable), a.workers), now)
            )
        if not all(ok):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
