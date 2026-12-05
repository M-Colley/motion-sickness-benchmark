"""Vision figure: runtime, determinism and annotation numbers."""

import json
import time

import pandas as pd
import pytest

from msbench.figures import vision_journey as vj


def test_vision_journey(tmp_path):
    t0 = time.time()
    vj.run(tmp_path / "a", seed=0)
    assert time.time() - t0 < 60
    vj.run(tmp_path / "b", seed=0)
    for name in ("vision_journey.csv", "vision_journey_latent.csv"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    for suffix in (".pdf", ".png"):
        assert (tmp_path / "a" / f"vision_journey{suffix}").stat().st_size > 0
    table = pd.read_csv(tmp_path / "a" / "vision_journey.csv")
    info = json.loads((tmp_path / "a" / "run_info.json").read_text())["vision_journey"]
    assert info["seed"] == 0
    assert info["parameters"]["passenger"]["efficacy"] == 0.3
    saved = 100 * (1 - table.x_controller.mean() / table.x_always_on.mean())
    diff = (table.misc_end_controller - table.misc_end_always_on).mean()
    assert info["annotations"]["cue_saved_pct"] == pytest.approx(saved)
    assert info["annotations"]["mean_misc_difference"] == pytest.approx(diff)
    assert len(table) == vj.N_TRIALS


def test_figures_cli_keeps_all_default():
    from msbench import cli

    parser_args = {}
    import argparse

    orig = argparse.ArgumentParser.parse_args

    def capture(self, argv=None, namespace=None):
        parser_args["ns"] = orig(self, argv, namespace)
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = capture
    try:
        with pytest.raises(SystemExit):
            cli.main(["figures"])
    finally:
        argparse.ArgumentParser.parse_args = orig
    assert parser_args["ns"].which == "all"
