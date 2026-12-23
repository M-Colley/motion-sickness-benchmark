import json
import subprocess
from importlib import metadata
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


def test_versions_name_the_commit_of_a_package_from_a_repository(tmp_path, monkeypatch):
    origins = {
        "from-git": {"url": "https://example.org/a.git", "vcs_info": {"commit_id": "abc123"}},
        "from-folder": {"url": "file:///a", "dir_info": {}},
        "from-index": None,
    }
    for name, origin in origins.items():
        folder = tmp_path / f"{name.replace('-', '_')}-1.0.dist-info"
        folder.mkdir()
        (folder / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
        if origin:
            (folder / "direct_url.json").write_text(json.dumps(origin))
    monkeypatch.syspath_prepend(str(tmp_path))
    metadata.MetadataPathFinder.invalidate_caches()
    found = provenance.versions(*origins, "not-installed")
    assert {name: found.get(name) for name in (*origins, "not-installed")} == {
        "from-git": "1.0 (abc123)",
        "from-folder": "1.0",
        "from-index": "1.0",
        "not-installed": None,
    }


def test_run_info_file_keeps_the_records_of_other_commands(tmp_path):
    provenance.write_run_info(tmp_path, {"a": provenance.run_info("msbench a", {"n": 1})})
    path = provenance.write_run_info(tmp_path, {"b": provenance.run_info("msbench b", {}, 3)})
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["a"]["parameters"] == {"n": 1}
    assert record["b"]["seed"] == 3
    assert "numpy" in record["b"]["packages"]
    path = provenance.write_run_info(tmp_path / "new" / "G1.run_info.json", {"c": {}})
    assert json.loads(path.read_text(encoding="utf-8")) == {"c": {}}


def test_run_info_file_drops_the_fields_of_the_old_format(tmp_path):
    old = {"python": "3.12.1", "packages": {"numpy": "2.0.0"}, "seed": 0}
    (tmp_path / "run_info.json").write_text(json.dumps(old), encoding="utf-8")
    path = provenance.write_run_info(tmp_path, {"b": provenance.run_info("msbench b", {})})
    assert list(json.loads(path.read_text(encoding="utf-8"))) == ["b"]
