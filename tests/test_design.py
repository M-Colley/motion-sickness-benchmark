"""Tests of the design analysis (msbench.design)."""

from __future__ import annotations

import dataclasses
import itertools
import re
import tomllib

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from msbench.design import g1, h1, h3, load
from msbench.design.macros import MACRO_NAME, REQUIRED, macro_names, write_numbers_tex
from msbench.design.planning import PLANNING_FILE, load_planning
from msbench.design.reading import summarise_task


@pytest.fixture(scope="module")
def plan():
    return load_planning()


def test_planning_validates(plan, tmp_path):
    assert plan.wp43.n == 72 and plan.wp23.journeys == 7
    text = PLANNING_FILE.read_text()
    bad = tmp_path / "bad.toml"
    bad.write_text(text.replace("epsilon = 0.05", "epsilon = 1.5"))
    with pytest.raises(ValueError, match="epsilon"):
        load_planning(bad)
    bad.write_text(text.replace("n = 72", 'n = "72"'))
    with pytest.raises(TypeError):
        load_planning(bad)
    bad.write_text(text + "\n[extra]\nx = 1\n")
    with pytest.raises(ValueError, match="unknown"):
        load_planning(bad)


def test_h3_values_reproduce(plan):
    v = h3.key_values(plan)
    assert v["power_ni_t"] == pytest.approx(0.79, abs=0.01)
    assert v["power_ni_normal"] == pytest.approx(0.80, abs=0.01)
    assert v["power_ni_high_sd_t"] == pytest.approx(0.57, abs=0.01)
    assert v["power_sup_t"] == pytest.approx(0.99, abs=0.01)
    assert v["power_joint_independent_t"] == pytest.approx(0.78, abs=0.02)
    assert v["power_ni_high_cost_t"] == pytest.approx(0.39, abs=0.01)
    assert [v[f"n_required_margin{m:g}"] for m in (0.4, 0.3, 0.2)] == [75, 151, 467]


def test_n_required_is_smallest(plan):
    p = plan.wp43
    n = h3.n_required(lambda k: h3.power_ni(k, 1.0, 0.4, 0.07, p.alpha_one_sided), 0.8)
    assert h3.power_ni(n, 1.0, 0.4, 0.07, p.alpha_one_sided) >= 0.8
    assert h3.power_ni(n - 1, 1.0, 0.4, 0.07, p.alpha_one_sided) < 0.8


def test_williams_design_is_balanced():
    seqs = h3.williams_sequences(3)
    assert len(seqs) == 6
    pairs = [(s[k], s[k + 1]) for s in seqs for k in range(2)]
    counts = {pair: pairs.count(pair) for pair in itertools.permutations(range(3), 2)}
    assert len(set(counts.values())) == 1
    for period in range(3):
        assert sorted(s[period] for s in seqs) == [0, 0, 1, 1, 2, 2]


def test_h3_simulation_matches_analytic(plan):
    sim = h3.simulate_outcomes(plan, 4000, np.random.default_rng(3))
    tests = h3.paired_tests(sim, plan.wp43.margin, plan.wp43.alpha_one_sided)
    analytic = h3.key_values(plan)
    assert tests["ni"].mean() == pytest.approx(analytic["power_ni_t"], abs=0.03)
    assert tests["sup"].mean() == pytest.approx(analytic["power_sup_t"], abs=0.02)


def test_linear_model_equals_mixedlm(plan):
    sim = h3.simulate_outcomes(plan, 2, np.random.default_rng(4))
    check = h3.mixedlm_check(sim, 2, plan.wp43.margin)
    assert np.allclose(check.est_mixedlm, check.est_linear, atol=1e-6)


def test_h1_values_reproduce(plan):
    v = h1.key_values(plan)
    assert v["onsets_pooled"] == 52 and v["onsets_held_out"] == 20
    assert v["half_width_pooled_p"] == pytest.approx(0.14, abs=0.01)
    assert v["half_width_pooled_p_alt"] == pytest.approx(0.12, abs=0.01)
    assert v["half_width_held_out_p"] == pytest.approx(0.22, abs=0.01)
    assert v["half_width_held_out_p_alt"] == pytest.approx(0.20, abs=0.01)
    table = h1.precision_table(plan)
    pooled = table[(table.set == "pooled") & (table.hit_rate == 0.5)]
    assert pooled.half_width_normal.is_monotonic_increasing  # larger ICC, wider interval


def test_load_values_reproduce(plan):
    t = load.totals(plan)
    assert (t["journeys"], t["participants"], t["sessions"]) == (560, 144, 672)
    assert round(t["participants_over_recruited"]) == 173
    assert t["driver_days_road"] == t["technician_days_road"] == 336
    assert t["track_days"] == 25 and t["driver_days_total"] == 361


def test_expected_benefit_matches_monte_carlo():
    rng = np.random.default_rng(0)
    for delta, sd_pc in ((0.0, 0.2), (0.1, 0.3), (-0.1, 0.1)):
        d = rng.normal(delta, np.sqrt(2) * sd_pc, 400_000)
        mc = np.maximum(d, 0).mean() - max(delta, 0.0)
        assert g1.expected_benefit(delta, sd_pc) == pytest.approx(mc, abs=2e-3)
    assert g1.expected_benefit(0.05, 0.0) == 0.0


def test_moments_recover_variances(plan):
    design = g1.base_design(plan, sd_pc=0.3, delta=0.06, sd_day=0.44)
    sim = g1.simulate(design, 3000, np.random.default_rng(1))
    mom = g1.moments(sim["y"], sim["cond"])
    assert mom.var_pc.mean() == pytest.approx(0.09, abs=0.01)
    assert mom.var_day.mean() == pytest.approx(0.44**2, rel=0.03)
    assert mom.delta.mean() == pytest.approx(0.06, abs=0.01)


def test_calibration_controls_wrong_pass(plan):
    rng = np.random.default_rng(2)
    design = g1.base_design(plan)
    t_pass, table = g1.calibrate(plan, design, 2000, rng)
    assert t_pass == table["quantile"].max()
    null = g1.simulate(dataclasses.replace(design, sd_pc=0.0, delta=0.12), 4000, rng)
    size = (g1.moments(null["y"], null["cond"]).var_pc > t_pass).mean()
    assert size <= plan.wp23.false_pass_max + 0.015


def test_bootstrap_bound_is_deterministic(plan):
    design = g1.base_design(plan, sd_pc=0.2)
    sim = g1.simulate(design, 5, np.random.default_rng(5))
    mom = g1.moments(sim["y"], sim["cond"])
    base = g1.bootstrap_base(300, design.n, np.random.default_rng(6))
    a, b = g1.benefit_upper_bound(mom, base), g1.benefit_upper_bound(mom, base)
    assert np.array_equal(a, b) and np.all(a >= 0)


def test_numbers_tex_macro_names(plan, tmp_path):
    values = {f"h3.{k}": v for k, v in h3.key_values(plan).items()}
    values |= {f"h1.{k}": v for k, v in h1.key_values(plan).items()}
    values |= {f"load.{k}": v for k, v in load.totals(plan).items()}
    values |= {f"g1.{k}": 0.5 for k in ("pass_power", "no_benefit_power", "pass_power_low_sd",
                                         "no_benefit_power_low_sd")}  # fmt: skip
    p = plan.wp43
    values |= {"plan.wp43.n": p.n, "plan.wp43.margin": p.margin, "plan.wp43.comfort_cost":
               p.comfort_cost, "plan.wp43.sd_paired_misc": p.sd_paired_misc,
               "plan.wp43.sd_paired_high": p.sd_paired_misc_range[1]}  # fmt: skip
    path = write_numbers_tex(values, tmp_path / "numbers.tex")
    names = macro_names(path)
    assert all(MACRO_NAME.match(n) for n in names)
    assert set(REQUIRED) <= set(names)
    assert re.search(r"\\newcommand\{\\loadSessions\}\{672\}", path.read_text())


def test_expected_values_file_is_never_an_input():
    from pathlib import Path

    src = Path(h3.__file__).parent
    readers = [p.name for p in src.rglob("*.py") if "expected.toml" in p.read_text()]
    assert readers == ["cli.py"]
    with open(src / "expected.toml", "rb") as fh:
        assert "values" in tomllib.load(fh)


def test_summarise_task():
    events = pd.DataFrame(
        [(10 * k, "page_shown", f"p{k}", "", "", np.nan, np.nan) for k in range(6)]
        + [(10 * k + 6, "page_done", f"p{k}", "", "", np.nan, 150) for k in range(6)]
        + [(10 * k + 8, "answer", f"p{k}", f"q{k}", "a", float(k < 3), np.nan) for k in range(6)],
        columns=["t", "event", "page_id", "q_id", "choice", "correct", "words"],
    )
    out = summarise_task(events, 0.0, 100.0, stopped=False, threshold=0.7, window=5)
    assert out["words"] == 900 and out["n_questions"] == 6
    assert out["wpm"] == pytest.approx(900 / (36 / 60))
    assert out["accuracy"] == pytest.approx(0.5)
    assert out["usable_event"] == 1 and out["usable_time_s"] == pytest.approx(48.0)


def test_simulated_folder_loads(plan, tmp_path):
    from msbench.datasets.folder import FolderDataset
    from msbench.design.simulate import simulate_study

    folder = simulate_study("wp43", plan, tmp_path / "wp43", seed=3, quick=True)
    sessions = FolderDataset(folder).sessions
    assert len(sessions) == 36
    assert all(s.motion is not None and s.ratings.n >= 1 for s in sessions)
    assert set(pd.read_csv(folder / "task.csv").columns) >= {"crs", "usable_time_s"}
