import subprocess
from pathlib import Path

from msbench import provenance


def _git(folder, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false"]
    run = subprocess.run(
        ["git", "-C", str(folder), *identity, *args], capture_output=True, text=True, check=True
    )
    return run.stdout.strip()


def test_commit_only_for_a_tracked_source_file(tmp_path, monkeypatch):
    package = tmp_path / "src" / "msbench"
    package.mkdir(parents=True)
    source = package / "provenance.py"
    source.write_bytes(Path(provenance.__file__).read_bytes())
    monkeypatch.setattr(provenance, "__file__", str(source))
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "another project")
    assert provenance.source_commit("src") == (None, None)

    _git(tmp_path, "add", "src")
    _git(tmp_path, "commit", "-q", "-m", "source")
    head = _git(tmp_path, "rev-parse", "HEAD")
    assert provenance.source_commit("src") == (head, False)
    (tmp_path / "result.csv").write_text("x\n")
    assert provenance.source_commit("src") == (head, False)
    (package / "new.py").write_text("x = 1\n")
    assert provenance.source_commit("src") == (head, True)
