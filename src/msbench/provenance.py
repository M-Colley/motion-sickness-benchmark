"""Commit of the source code behind a result, for the run records of all tracks."""

from __future__ import annotations

import subprocess
from pathlib import Path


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
