"""``msbench design prereg-check``: run every pre-registered analysis on its simulated dataset.

Each study gets ``prereg_check/<study>.md`` with the analysis output, the
checks below and their outcome, and the exchange tables for the R
replication in ``crosscheck/``.

Checks: the analysis runs; every pre-registered quantity is present and
finite; the study design of the dataset matches the planning values (scaled
down in quick mode); and the estimates recover the simulation truth where the
simulation defines one.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import write_csv
from .planning import Planning
from .simulate import QUICK_N, dataset_stamp, simulate_study

STUDY_FILE = {"wp13": "WP1.3", "wp23": "WP2.3", "wp43": "WP4.3"}


def _ensure_data(study: str, plan: Planning, data: Path, seed: int, quick: bool) -> Path:
    folder = data / study
    manifest = folder / "dataset.toml"
    notes = f'notes = "{dataset_stamp(plan, seed, quick)}"'
    if not manifest.exists() or notes not in manifest.read_text(encoding="utf-8").splitlines():
        simulate_study(study, plan, folder, seed, quick=quick)
    return folder


def _finite(values: dict, keys: list[str]) -> list[str]:
    bad = []
    for k in keys:
        v = values.get(k)
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            bad.append(k)
    return bad


def _write_md(path: Path, study: str, results: dict, checks: list[tuple[str, bool, str]]) -> bool:
    ok = all(c[1] for c in checks)
    lines = [
        f"# Pre-registration check: {STUDY_FILE[study]}",
        "",
        f"Outcome: **{'PASS' if ok else 'FAIL'}**",
        "",
        "| check | outcome | detail |",
        "|---|---|---|",
        *[
            f"| {name} | {'pass' if passed else 'FAIL'} | {detail} |"
            for name, passed, detail in checks
        ],
        "",
        "## Analysis output",
        "",
        "| quantity | value |",
        "|---|---|",
    ]
    for k, v in results.items():
        lines.append(f"| {k} | {v:.4g} |" if isinstance(v, float) else f"| {k} | {v} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return ok


def _clean(results: dict) -> dict:
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in results.items()}


def check_wp43(plan: Planning, data: Path, out: Path, seed: int, quick: bool) -> bool:
    from .analysis import wp43

    folder = _ensure_data("wp43", plan, data, seed, quick)
    table = wp43.journey_table(folder, plan)
    res = _clean(wp43.analyse(folder, plan))
    n = QUICK_N["wp43"] if quick else plan.wp43.n
    keys = ["ni_t", "ni_p", "sup_t", "sup_p", "lmm_misc_est", "lmm_crs_est", "cox_log_hr_treated"]
    bad = _finite(res, keys)
    checks = [
        ("analysis runs", True, ""),
        ("quantities finite", not bad, ", ".join(bad) or "all finite"),
        ("participants", res["n_participants"] == n, f"{res['n_participants']} of {n}"),
        (
            "three journeys each, except the one that the simulation leaves out",
            res["n_journeys"] == 3 * n - 1,
            f"{res['n_journeys']} journeys",
        ),
        ("all participants in the paired tests", res["n_pairs"] == n, f"{res['n_pairs']} pairs"),
        (  # equal without the missing journey
            "paired difference within half a standard error of the mixed model estimate",
            abs(res["misc_diff_mean"] - res["lmm_misc_est"]) < 0.5 * res["lmm_misc_se"],
            f"{res['misc_diff_mean']:.4f} vs {res['lmm_misc_est']:.4f}",
        ),
    ]
    for name in ("sessions", "exposure", "ratings", "task_summary"):
        shutil.copyfile(folder / f"{name}.csv", out / f"crosscheck/data/wp43_{name}.csv")
    write_csv(table, out / "crosscheck/python/wp43_journeys.csv", digits=12)
    _write_py(out, "wp43", res)
    return _write_md(out / "prereg_check/wp43.md", "wp43", res, checks)


def check_wp23(
    plan: Planning, data: Path, out: Path, seed: int, quick: bool, thresholds: pd.DataFrame
) -> bool:
    from .analysis import wp23

    folder = _ensure_data("wp23", plan, data, seed, quick)
    res, table, base = wp23.analyse(folder, plan, thresholds, seed)
    res = _clean(res)
    keys = ["mom_var_pc", "mom_var_day", "reml_var_pc", "reml_var_day", "benefit_upper_bound"]
    bad = _finite(res, keys)
    checks = [
        ("analysis runs", True, ""),
        ("quantities finite", not bad, ", ".join(bad) or "all finite"),
        (
            "build-up rate recovers the truth (r > 0.8)",
            res.get("r_log_rate_truth", 0.0) > 0.8,
            f"r = {res.get('r_log_rate_truth', float('nan')):.3f}",
        ),
        (
            "day-to-day SD near the simulated 0.44 (0.25 to 0.65)",
            0.25 < np.sqrt(res["mom_var_day"]) < 0.65,
            f"{np.sqrt(res['mom_var_day']):.3f}",
        ),
    ]
    write_csv(table, out / "crosscheck/data/wp23_journeys.csv", digits=12)
    write_csv(pd.DataFrame(base["z"]), out / "crosscheck/data/wp23_bootstrap_z.csv", digits=12)
    write_csv(
        pd.DataFrame({"u": base["u"]}), out / "crosscheck/data/wp23_bootstrap_u.csv", digits=12
    )
    _write_py(out, "wp23", res)
    return _write_md(out / "prereg_check/wp23.md", "wp23", res, checks)


def check_wp13(plan: Planning, data: Path, out: Path, seed: int, quick: bool) -> bool:
    from .analysis import wp13

    train = _ensure_data("wp13", plan, data, seed, quick)
    test = _ensure_data("wp23", plan, data, seed, quick)
    res, scores, onsets = wp13.analyse(train, test, plan, n_spread=0 if quick else 7)
    res = _clean(res)
    keys = [f"{m}_hit_rate" for m in wp13.METHODS] + ["conflict_mae_2min", "leaky_dose_mae_2min"]
    bad = _finite(res, keys)
    fa_ok = all(
        res[f"{m}_fa_per_30min"] <= 2 * plan.h1.max_false_alarms_per_30min for m in wp13.METHODS
    )
    checks = [
        ("analysis runs", True, ""),
        ("quantities finite", not bad, ", ".join(bad) or "all finite"),
        ("test journeys are held-out control journeys", res["n_test"] > 0, f"{res['n_test']}"),
        ("onsets in the test set", res["test_onsets"] > 0, f"{res['test_onsets']}"),
        ("false-alarm rates within twice the limit on test data", fa_ok, ""),
    ]
    write_csv(scores, out / "crosscheck/data/wp13_scores.csv", digits=12)
    write_csv(onsets, out / "crosscheck/data/wp13_onsets.csv", digits=12)
    _write_py(out, "wp13", res)
    return _write_md(out / "prereg_check/wp13.md", "wp13", res, checks)


def _write_py(out: Path, name: str, res: dict) -> None:
    rows = [
        {"quantity": k, "value": float(v)}
        for k, v in res.items()
        if isinstance(v, int | float | bool | np.bool_)
    ]
    write_csv(pd.DataFrame(rows), out / f"crosscheck/python/{name}.csv")


def prereg_check(plan: Planning, out: Path, data: Path, seed: int, quick: bool) -> dict[str, bool]:
    thresholds_path = out / "g1_thresholds.csv"
    if not thresholds_path.exists():
        raise FileNotFoundError(f"{thresholds_path} is missing; run `msbench design g1` first")
    thresholds = pd.read_csv(thresholds_path)
    (out / "crosscheck/data").mkdir(parents=True, exist_ok=True)
    (out / "crosscheck/data/planning.json").write_text(
        json.dumps(plan.as_dict(), indent=2, default=list) + "\n"
    )
    return {
        "wp43": check_wp43(plan, data, out, seed, quick),
        "wp23": check_wp23(plan, data, out, seed, quick, thresholds),
        "wp13": check_wp13(plan, data, out, seed, quick),
    }
