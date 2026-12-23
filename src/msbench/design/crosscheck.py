"""``msbench design crosscheck``: compare the Python results with the R replication.

The two implementations exchange data, never seeds. Python writes simulated
datasets and intermediate tables to ``<out>/crosscheck/data`` and its results to
``<out>/crosscheck/python``. ``design-r/crosscheck.R`` reads the same data and
writes its results with the same file and column names to ``<out>/crosscheck/r``.
This module compares the two. ``design-r/README.md`` lists what R does not repeat.

Tolerances (plan, B1.10): analytic values agree to three decimals (absolute
difference at most 5e-4); deterministic estimates and summaries over shared
data agree within 1e-4 relative, with an absolute floor of 1e-6 for values
at zero. The threshold ``t_pass`` comes from separate simulations in the two
languages, so it agrees within four standard errors of the difference.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ANALYTIC = 5e-4
RELATIVE = 1e-4
FLOOR = 1e-6
STANDARD_ERRORS = 4.0

# file: (key columns, value columns, kind)
TABLES: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {
    "h3_grid": (
        ("sd", "margin", "cost"),
        ("power_ni_t", "power_ni_normal", "power_sup_t"),
        "analytic",
    ),
    "h3_n_required": (("margin", "sd", "method"), ("n_required",), "analytic"),
    "h1_precision": (
        ("set", "hit_rate", "icc"),
        ("half_width_normal", "half_width_wilson"),
        "analytic",
    ),
    "h1_false_alarms": (("set", "rate_per_journey"), ("rate_lo", "rate_hi"), "analytic"),
    "load": (("quantity",), ("value",), "analytic"),
    "h3_reps_stats": (("rep",), ("t_ni", "t_sup"), "relative"),
    "h3_reps_power": (("quantity",), ("value",), "relative"),
    "g1_reps": (
        ("rep",),
        ("var_pc_mom", "var_day_mom", "delta_mom", "var_pc_reml", "var_day_reml"),
        "relative",
    ),
    "g1_t_pass": (("sd_day",), ("t_pass",), "monte_carlo"),
    "wp43_journeys": (
        ("participant", "session", "arm", "sequence"),
        ("period", "misc", "stopped", "crs"),
        "relative",
    ),
    "wp43": (("quantity",), ("value",), "relative"),
    "wp23": (("quantity",), ("value",), "relative"),
    "wp13": (("quantity",), ("value",), "relative"),
}
# Quantities that need the simulation truth, which the R replication does not read.
PYTHON_ONLY = {"r_log_rate_truth"}


def run_r(out: Path, rscript: str | None, repo: Path) -> None:
    exe = rscript or shutil.which("Rscript")
    if exe is None:
        raise FileNotFoundError("Rscript not found; install R or pass --rscript")
    script = repo / "design-r" / "crosscheck.R"
    subprocess.run([exe, str(script), str(out.resolve())], check=True, cwd=repo / "design-r")


def _agree(a: np.ndarray, b: np.ndarray, kind: str, se: np.ndarray | float = 0.0) -> np.ndarray:
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.abs(a - b)
    if kind == "analytic":
        ok = diff <= ANALYTIC
    elif kind == "monte_carlo":
        ok = diff <= STANDARD_ERRORS * se
    else:
        ok = diff <= np.maximum(RELATIVE * np.maximum(np.abs(a), np.abs(b)), FLOOR)
    return ok | both_nan


def compare(out: Path) -> pd.DataFrame:
    """One row per compared value column and table: number of values, failures, worst difference."""
    rows = []
    for name, (keys, cols, kind) in TABLES.items():
        py_path = out / "crosscheck" / "python" / f"{name}.csv"
        r_path = out / "crosscheck" / "r" / f"{name}.csv"
        if not py_path.exists() or not r_path.exists():
            missing = "python" if not py_path.exists() else "R"
            rows.append(
                {"table": name, "column": "", "n": 0, "failed": -1, "worst": np.nan,
                 "detail": f"missing {missing}"}
            )  # fmt: skip
            continue
        py, rr = pd.read_csv(py_path), pd.read_csv(r_path)
        if "quantity" in keys:
            py = py[~py["quantity"].isin(PYTHON_ONLY)]
        for k in keys:
            if py[k].dtype.kind == "f" or rr[k].dtype.kind == "f":
                py[k], rr[k] = py[k].round(6), rr[k].round(6)
            else:
                py[k], rr[k] = py[k].astype(str), rr[k].astype(str)
        merged = py.merge(rr, on=list(keys), how="outer", suffixes=("_py", "_r"), indicator=True)
        unmatched = int((merged["_merge"] != "both").sum())
        for c in cols:
            a = pd.to_numeric(merged[f"{c}_py"], errors="coerce").to_numpy(float)
            b = pd.to_numeric(merged[f"{c}_r"], errors="coerce").to_numpy(float)
            se = np.hypot(merged.get(f"{c}_se_py", 0.0), merged.get(f"{c}_se_r", 0.0))
            ok = _agree(a, b, kind, se)
            worst = np.nanmax(np.abs(a - b)) if np.isfinite(a - b).any() else np.nan
            failing = merged.loc[~ok, list(keys)].astype(str)
            bad = failing.apply("/".join, axis=1).head(5).tolist() if len(failing) else []
            rows.append(
                {
                    "table": name,
                    "column": c,
                    "n": len(merged),
                    "failed": int((~ok).sum()),
                    "worst": worst,
                    "detail": "; ".join(bad)
                    + (f" ({unmatched} unmatched keys)" if unmatched else ""),
                }
            )
    return pd.DataFrame(rows)


def write_report(table: pd.DataFrame, path: Path) -> bool:
    ok = bool((table["failed"] == 0).all())
    lines = [
        "# Crosscheck of the Python and R implementations",
        "",
        f"Outcome: **{'PASS' if ok else 'FAIL'}**",
        "",
        f"Analytic values: absolute difference at most {ANALYTIC:g}. Other values: relative "
        f"difference at most {RELATIVE:g} (absolute floor {FLOOR:g}). `g1_t_pass` comes from "
        f"separate simulations: difference at most {STANDARD_ERRORS:g} standard errors.",
        "",
        "| table | column | values | failed | largest difference | failing keys |",
        "|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        lines.append(
            f"| {r.table} | {r.column} | {r.n} | {r.failed} | {r.worst:.3g} | {r.detail} |"
        )
    path.write_text("\n".join(lines) + "\n")
    return ok
