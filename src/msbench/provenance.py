"""Run records: the command, the code and the packages behind a folder of results."""

from __future__ import annotations

import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = (
    "motion-sickness-benchmark",
    "motion-sickness-models",
    "numpy",
    "scipy",
    "pandas",
    "statsmodels",
    "matplotlib",
)


def source_commit(*paths: str) -> tuple[str, bool] | tuple[None, None]:
    """Commit of the checkout that holds this file, and whether ``paths`` differ from it.

    ``paths`` are relative to the root of the checkout. An installed copy gives
    ``(None, None)``, also when its environment lies inside another repository.
    """
    here = Path(__file__).resolve()

    def git(*args: str) -> str:
        command = ["git", "-C", str(here.parent), *args]
        run = subprocess.run(command, capture_output=True, text=True, check=True, timeout=20)
        return run.stdout.strip()

    try:
        git("ls-files", "--error-unmatch", here.name)  # fails if the repository does not track it
        status = git("status", "--porcelain", "--", *(f":/{p}" for p in paths))
        return git("rev-parse", "HEAD"), bool(status)
    except (OSError, subprocess.SubprocessError):
        return None, None


def versions(*extra: str) -> dict[str, str]:
    """Versions of the installed packages among ``PACKAGES`` and ``extra``.

    A package that was installed from a repository also names its commit, because
    several commits can have the same version.
    """
    out = {}
    for name in (*PACKAGES, *extra):
        try:
            package = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        origin = json.loads(package.read_text("direct_url.json") or "{}")  # PEP 610
        commit = origin.get("vcs_info", {}).get("commit_id")
        out[name] = f"{package.version} ({commit})" if commit else package.version
    return out


def run_info(
    command: str, params: dict[str, Any], seed: int | None = None, packages: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Record of one command. ``packages`` are added to ``PACKAGES``."""
    commit, dirty = source_commit("src", "routes")  # the code and the route candidates
    return {
        "command": command,
        "seed": seed,
        "parameters": params,
        "git_commit": f"{commit}-dirty" if dirty else commit,
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": versions(*packages),
    }


def write_run_info(out: Path, entries: dict[str, Any]) -> Path:
    """Merge ``entries`` (one record per command) into ``out``.

    ``out`` is a JSON file or a folder, where the file is ``run_info.json``. Entries without a
    command are dropped: some files of version 0.3.0 and older hold the fields of one run.
    """
    path = Path(out)
    if path.suffix != ".json":
        path /= "run_info.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    record = {k: v for k, v in old.items() if isinstance(v, dict) and "command" in v} | entries
    text = json.dumps(record, indent=2, sort_keys=True, default=str)
    path.write_text(text + "\n", encoding="utf-8")
    return path
