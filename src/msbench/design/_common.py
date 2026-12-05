"""Run records and table output shared by the design commands."""

from __future__ import annotations

import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

_PACKAGES = (
    "motion-sickness-benchmark",
    "motion-sickness-models",
    "numpy",
    "scipy",
    "pandas",
    "statsmodels",
    "matplotlib",
)


def git_commit() -> str | None:
    """Commit of the checkout that holds this file, with ``-dirty`` for local changes."""
    root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--", "src"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("-dirty" if dirty else "")


def versions() -> dict[str, str]:
    out = {}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def run_info(command: str, params: dict[str, Any], seed: int | None) -> dict[str, Any]:
    return {
        "command": command,
        "seed": seed,
        "parameters": params,
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": versions(),
    }


def write_run_info(out: Path, entries: dict[str, Any]) -> Path:
    """Merge ``entries`` into ``out/run_info.json`` (one record per command)."""
    path = out / "run_info.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    record.update(entries)
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    return path


def write_csv(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")
    return path
