"""Tests of the design analysis (msbench.design)."""

from __future__ import annotations

import dataclasses
import itertools
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from msbench.design import g1, h1, h3, load
from msbench.design.macros import MACRO_NAME, REQUIRED, macro_names, write_numbers_tex
from msbench.design.planning import PLANNING_FILE, load_planning
from msbench.design.reading import chance_of_early_end, summarise_task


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


def test_every_planning_key_is_read_or_marked_as_recorded_only():
    package = Path(h3.__file__).parents[1]
    code = "\n".join(
        p.read_text(encoding="utf-8") for p in package.rglob("*.py") if p.name != "planning.py"
    )
    marked = {}
    for line in PLANNING_FILE.read_text(encoding="utf-8").splitlines():
        if key := re.match(r"(\w+) = ", line):
            marked[key[1]] = "# recorded only" in line
    unread = {key for key in marked if not re.search(rf"\.{key}\b", code)}
    assert unread == {key for key, only in marked.items() if only}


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


def test_onset_probability_changes_the_onsets_and_no_hit_rate(plan):
    fewer = dataclasses.replace(plan, h1=dataclasses.replace(plan.h1, p_onset=0.3))
    table = h1.precision_table(fewer)
    assert set(table.hit_rate) == {0.5, 0.7}
    pooled = table[(table.set == "pooled") & (table.hit_rate == 0.5) & (table.icc == 0.0)].iloc[0]
    # 32 * 2 + 40 journeys with an onset in 30 % of them
    assert pooled.onsets == pytest.approx(31.2)
    assert pooled.half_width_normal == pytest.approx(1.959964 * np.sqrt(0.25 / 31.2), abs=1e-6)


def test_load_values_reproduce(plan):
    t = load.totals(plan)
    assert (t["journeys"], t["participants"], t["sessions"]) == (560, 144, 672)
    assert round(t["participants_over_recruited"]) == 173
    assert t["driver_days_road"] == t["technician_days_road"] == 336
    assert t["track_days"] == 25 and t["driver_days_total"] == 361


def test_schedule_validation(plan, tmp_path):
    text = PLANNING_FILE.read_text()
    bad = tmp_path / "bad.toml"
    cases = {
        "windows = { wp13 = [3, 5]": ("windows = { wp13 = [3, 11]", "schedule.windows.wp13"),
        "wp23 = [3, 5], wp43": ("wp23 = [5, 3], wp43", "schedule.windows.wp23"),
        "windows = { wp13 = [3, 5], wp23 = [3, 5], wp43 = [8, 9] }": (
            "windows = { wp13 = [3, 5], wp23 = [3, 5] }",
            "exactly wp13",
        ),
        'wp13 = ["ucl"]': ("wp13 = []", "at least one site"),
        "G2 = 7": ("G2 = 11", "schedule.G2"),
        "model_decision_quarter = 6": ("model_decision_quarter = 0", "model_decision_quarter"),
    }
    for old, (new, match) in cases.items():
        assert old in text
        bad.write_text(text.replace(old, new))
        with pytest.raises(ValueError, match=match):
            load_planning(bad)
    sc = plan.schedule
    assert sc.window_quarters("wp43") == 2 and sc.window_quarters("wp13") == 3
    assert sc.n_sites("wp13") == 1 and sc.n_sites("wp23") == 2


def test_load_totals_unchanged(plan):
    t = load.totals(plan)
    assert (t["journeys"], t["participants"], t["sessions"]) == (560, 144, 672)
    assert t["driver_days_road"] == 336 and t["track_days"] == 25
    assert t["driver_days_total"] == 361


def test_site_peaks(plan):
    peaks = load.site_peaks(plan).set_index(["site", "weeks_per_quarter"])
    expected = {
        ("ucl", 13): 3.138,
        ("ucl", 11): 3.709,
        ("glasgow", 13): 2.492,
        ("glasgow", 11): 2.945,
    }
    for key, value in expected.items():
        assert peaks.loc[key, "peak_days_per_week"] == pytest.approx(value, abs=5e-4)
    assert (peaks.loc["ucl"].quarters == "Q3 to Q5").all()
    assert (peaks.loc["glasgow"].quarters == "Q8 to Q9").all()
    quarters = load.site_quarter_table(plan)
    wp23_only = quarters[(quarters.site == "glasgow") & (quarters.quarter == 4)]
    assert wp23_only.set_index("weeks_per_quarter").days_per_week.to_dict() == pytest.approx(
        {13: 2.154, 11: 2.545}, abs=5e-4
    )
    per_study = (
        load.peak_table(plan).set_index(["study", "weeks_per_quarter"]).days_per_site_per_week
    )
    for key, value in {
        ("wp43", 13): 2.492,
        ("wp43", 11): 2.945,
        ("wp13", 13): 0.985,
        ("wp13", 11): 1.164,
        ("wp23", 13): 2.154,
        ("wp23", 11): 2.545,
    }.items():
        assert per_study[key] == pytest.approx(value, abs=5e-4)
    for weeks in (13, 11):
        assert peaks.loc[("ucl", weeks), "peak_days_per_week"] == pytest.approx(
            per_study[("wp13", weeks)] + per_study[("wp23", weeks)]
        )
    table = load.load_table(plan).set_index("quantity").value
    assert table["peak_site_ucl_13wk"] == pytest.approx(3.138, abs=5e-4)


def test_site_quarter_table_zero_outside_windows(plan):
    t = load.site_quarter_table(plan)
    assert len(t) == 2 * 2 * plan.schedule.quarters
    idle = t[~t.quarter.between(3, 5) & ~t.quarter.between(8, 9)]
    assert (idle.days_per_week == 0).all() and (idle.studies == "").all()
    ucl = t[(t.site == "ucl") & (t.weeks_per_quarter == 13) & (t.quarter == 4)].iloc[0]
    assert ucl.studies == "wp13+wp23"
    glasgow = t[(t.site == "glasgow") & (t.weeks_per_quarter == 13) & (t.quarter == 8)].iloc[0]
    assert glasgow.studies == "wp43"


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
    # One quantile over the replicates of all deltas, not the largest of seven.
    assert table["quantile"].min() < t_pass < table["quantile"].max()
    null = g1.simulate(dataclasses.replace(design, sd_pc=0.0, delta=0.12), 4000, rng)
    size = (g1.moments(null["y"], null["cond"]).var_pc > t_pass).mean()
    assert size <= plan.wp23.false_pass_max + 0.015


def test_a_fit_acts_on_the_rates_and_keeps_the_largest_quantile(plan):
    design = g1.base_design(plan)
    halved = dataclasses.replace(design, fit=lambda y, rng: y / 2)
    _, table = g1.calibrate(plan, design, 500, np.random.default_rng(1))
    t_pass, half = g1.calibrate(plan, halved, 500, np.random.default_rng(1))
    # Half the log rates have a quarter of the variance.
    assert half["quantile"].to_numpy() == pytest.approx(table["quantile"].to_numpy() / 4)
    # The estimate of a fit may depend on delta, so the threshold must hold for every delta.
    assert t_pass == half["quantile"].max()


def test_no_benefit_decision_keeps_its_error_probability(plan):
    w = dataclasses.replace(plan.wp23, sd_day_alternative=plan.wp23.sd_day_log_rate)
    one_sd_day = dataclasses.replace(plan, wp23=w)
    # At delta 0, the expected benefit is SD_pc / sqrt(pi).
    sd_pc = w.smallest_worthwhile * np.sqrt(np.pi)
    _, power = g1.power_table(one_sd_day, 1000, 1000, 100, seed=3, sd_pcs=(sd_pc,))
    at_limit = power[power.delta == 0.0].iloc[0]
    assert at_limit.true_G == pytest.approx(w.smallest_worthwhile)
    # The cut-off and this share come from 1000 studies each, with an SE of 0.007.
    assert at_limit.p_no_benefit <= w.false_pass_max + 0.02


def test_g1_values_exist_for_a_design_sd_between_the_grid_points(plan):
    other = dataclasses.replace(
        plan, wp23=dataclasses.replace(plan.wp23, sd_person_by_cue_design=0.35)
    )
    _, power = g1.power_table(other, 200, 20, 20, seed=1)
    assert sorted(set(power.sd_pc)) == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.35, 0.4])
    assert g1.key_values(power, other)["pass_power"] > 0.9


def test_bootstrap_bound_is_deterministic(plan):
    design = g1.base_design(plan, sd_pc=0.2)
    sim = g1.simulate(design, 5, np.random.default_rng(5))
    mom = g1.moments(sim["y"], sim["cond"])
    base = g1.bootstrap_base(300, design.n, np.random.default_rng(6))
    a, b = g1.benefit_upper_bound(mom, base), g1.benefit_upper_bound(mom, base)
    assert np.array_equal(a, b) and np.all(a >= 0)


def test_bootstrap_bound_follows_its_definition(plan):
    from scipy import stats

    # With 40 % missing journeys, some persons have no journey with one of the cues.
    design = g1.base_design(plan, sd_pc=0.2, delta=0.06, missing_rate=0.4)
    sim = g1.simulate(design, 3, np.random.default_rng(5))
    mom = g1.moments(sim["y"], sim["cond"])
    assert np.isnan(mom.inv_counts).any(axis=1).all()
    base = g1.bootstrap_base(40, design.n, np.random.default_rng(6))
    bound = g1.benefit_upper_bound(mom, base)
    for r in range(3):
        known = np.isfinite(mom.inv_counts[r])
        inv, df = mom.inv_counts[r][known], mom.df_day[r]
        sd = np.sqrt(2 * max(mom.var_pc[r], 0.0) + mom.var_day[r] * inv)
        benefit = []
        for z, u in zip(base["z"], base["u"], strict=True):
            d = mom.delta[r] + sd * z[known]
            var_day = mom.var_day[r] * stats.chi2.ppf(u, df) / df
            var_pc = max((d.var(ddof=1) - var_day * inv.mean()) / 2, 0.0)
            benefit.append(float(g1.expected_benefit(d.mean(), np.sqrt(var_pc))))
        assert bound[r] == pytest.approx(np.quantile(benefit, 0.95))


def test_simulated_bounds_do_not_share_one_set_of_draws(plan):
    sim = g1.simulate(g1.base_design(plan, sd_pc=0.2), 1, np.random.default_rng(5))
    mom = g1.moments(sim["y"], sim["cond"])
    fields = [f.name for f in dataclasses.fields(mom)]
    copies = g1.Moments(*(np.repeat(getattr(mom, f), 120, axis=0) for f in fields))
    bounds = g1.simulated_bounds(copies, 200, np.random.default_rng(6), chunk=50)
    # 120 copies of one study differ only by the draws of the three chunks.
    assert np.unique(bounds.round(12)).size == 3


def test_numbers_tex_macro_names(plan, tmp_path):
    values = {f"h3.{k}": v for k, v in h3.key_values(plan).items()}
    values |= {f"h1.{k}": v for k, v in h1.key_values(plan).items()}
    values |= {f"load.{k}": v for k, v in load.totals(plan).items()}
    values |= {
        f"load.{r.quantity}": r.value
        for r in load.load_table(plan).itertuples()
        if r.quantity.startswith("peak_")
    }
    values |= {"plan.schedule.months": 30, "plan.schedule.quarters": 10}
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


def _two_pages(**columns) -> pd.DataFrame:
    """Two pages of 150 words. The reader pauses for 60 s on the second one."""
    log = pd.DataFrame(
        [(0, "page_shown", "p1"), (40, "page_done", "p1"), (50, "page_shown", "p2"),
         (150, "page_done", "p2"), (155, "answer", "p2")], columns=["t", "event", "page_id"]
    )  # fmt: skip
    log["words"] = np.where(log.event == "answer", np.nan, 150)
    log["correct"] = np.where(log.event == "answer", 1.0, np.nan)
    return log.assign(**columns)


def test_paused_time_is_no_reading_time():
    # 300 words in 40 s and 100 - 60 s
    counted = _two_pages(read_s=[None, 40.0, None, 40.0, None])
    assert summarise_task(counted, 0.0, 200.0, False)["wpm"] == pytest.approx(225.0)
    # A page without counted seconds falls back to the time stamps.
    partly = _two_pages(read_s=[None, None, None, 40.0, None])
    assert summarise_task(partly, 0.0, 200.0, False)["wpm"] == pytest.approx(225.0)
    old_log = summarise_task(_two_pages(), 0.0, 200.0, False, pauses=[(70.0, 130.0)])
    assert old_log["wpm"] == pytest.approx(225.0)
    empty = _two_pages(read_s=[None] * 5)
    assert summarise_task(empty, 0.0, 200.0, False)["reading_min"] == pytest.approx(140 / 60)


def test_a_page_that_comes_up_again_is_read_twice():
    # The tablet restarts at 170 s while the third reading of page p1 is open.
    times = {"page_shown": [0, 50, 160, 180], "page_done": [40, 90, 220]}
    events = pd.DataFrame(
        [(t, kind, "p1", 150) for kind, ts in times.items() for t in ts],
        columns=["t", "event", "page_id", "words"],
    ).assign(correct=np.nan)
    out = summarise_task(events, 0.0, 300.0, False)
    assert out["words"] == 450
    assert out["reading_min"] == pytest.approx(3 * 40 / 60)


def test_chance_of_early_end_matches_monte_carlo():
    correct = np.random.default_rng(0).random((40_000, 39)) < 0.92
    runs = np.lib.stride_tricks.sliding_window_view(correct, 5, axis=1).sum(-1)
    simulated = (runs / 5 < 0.70).any(axis=1).mean()
    assert chance_of_early_end(0.92, 39) == pytest.approx(simulated, abs=0.01)
    assert chance_of_early_end(1.0, 39) == pytest.approx(0.0)
    assert chance_of_early_end(0.5, 4) == pytest.approx(0.0)


# Files and columns of a study folder in the data format of the kit.
KIT_COLUMNS = {
    "ratings.csv": "participant session t value",
    "exposure.csv": "participant session start stop",
    "sessions.csv": "participant session condition cue route site date vehicle notes stopped",
    "task_summary.csv": "participant session words reading_min wpm n_questions n_correct "
    "accuracy crs usable_time_s usable_event",
    "motion/P001__S1.csv": "t ax ay az wx wy wz",
    "cue/P001__S1.csv": "t intensity on params_json",
    "task/P001__S1.csv": "t event page_id q_id choice correct words read_s",
}


def test_simulated_folder_loads(plan, tmp_path):
    from msbench.datasets.folder import FolderDataset
    from msbench.design.simulate import simulate_study

    folder = simulate_study("wp43", plan, tmp_path / "wp43", seed=3, quick=True)
    sessions = FolderDataset(folder).sessions
    assert len(sessions) == 35  # three journeys of 12 participants, less a missing one
    assert all(s.motion is not None and s.ratings.n >= 1 for s in sessions)
    assert {p.name for p in folder.glob("*.csv")} == {
        *(name for name in KIT_COLUMNS if "/" not in name), "truth.csv"
    }  # fmt: skip
    for name, columns in KIT_COLUMNS.items():
        assert list(pd.read_csv(folder / name).columns) == columns.split(), name


def _kit_folder(folder: Path, journeys: dict[tuple[str, str], tuple]) -> Path:
    """Tables of the kit: condition, date, end of the exposure, stop flag and ratings by minute."""
    rows = {name: [] for name in KIT_COLUMNS if "/" not in name}
    for (person, session), (condition, date, stop, stopped, ratings) in journeys.items():
        ids = {"participant": person, "session": session}
        rows["ratings.csv"] += [{**ids, "t": 60.0 * m, "value": v} for m, v in ratings.items()]
        rows["exposure.csv"].append({**ids, "start": 0.0, "stop": 60.0 * stop})
        rows["sessions.csv"].append(
            {**ids, "condition": condition, "site": "UCL", "date": date, "stopped": stopped}
        )
        rows["task_summary.csv"].append(
            {**ids, "crs": 180.0, "usable_time_s": 60.0 * stop, "usable_event": stopped}
        )
    folder.mkdir()
    for name, table in rows.items():
        columns = KIT_COLUMNS[name].split()
        pd.DataFrame(table).reindex(columns=columns).to_csv(folder / name, index=False)
    return folder


def test_analyses_read_the_tables_of_the_kit(plan, tmp_path):
    from msbench.design.analysis import wp23, wp43
    from msbench.design.simulate import simulate_study

    steady = dict.fromkeys(range(1, 31), 2)
    folder = _kit_folder(
        tmp_path / "kit",
        {
            # Two journeys on one day follow the number of the session: S9 before S10.
            ("01", "S10"): ("forecast_driven", "2028-03-02", 30, 0, steady),
            ("01", "S9"): ("always_on", "2028-03-02", 30, 0, steady),
            ("01", "S11"): ("reactive", "2028-02-28", 30, 0, steady),
            ("02", "a"): ("reactive", "2028-03-05", 30, 0, steady),
            ("02", "b"): ("always_on", "2028-03-04", 30, 0, steady),
        },
    )
    table = wp43.journey_table(folder, plan).set_index(["participant", "session"])
    assert table.period.to_dict() == {
        ("01", "S11"): 1, ("01", "S9"): 2, ("01", "S10"): 3, ("02", "b"): 1, ("02", "a"): 2
    }  # fmt: skip
    assert set(table.loc["01"].sequence) == {"reactive > always_on > forecast_driven"}
    assert set(table.loc["02"].sequence) == {"always_on > reactive"}
    assert (table.misc == 2.0).all() and (table.crs == 180.0).all()

    simulated = simulate_study("wp23", plan, tmp_path / "wp23", seed=3, quick=True)
    rates = wp23.journey_rates(simulated)
    dates = pd.read_csv(simulated / "sessions.csv").merge(rates, on=["participant", "session"])
    assert len(dates) == len(rates)
    assert (dates.groupby("participant").date.rank() == dates.period).all()


def test_g1_thresholds_use_the_rates_of_the_registered_fit(plan, tmp_path):
    from msbench.design.analysis import wp23
    from msbench.design.simulate import simulate_study

    folder = simulate_study("wp23", plan, tmp_path, seed=1, quick=True)
    table = wp23.journey_rates(folder)
    keys = ["participant", "session"]
    ratings = pd.read_csv(folder / "ratings.csv").pivot(index=keys, columns="t", values="value")
    rates = table.set_index(keys)["log_rate"].loc[ratings.index]
    fit = wp23.FittedRates(plan, seed=1)
    # A journey ends at the first rating of 7, and the fit uses no rating after it.
    assert fit.estimate(ratings.fillna(7.0).to_numpy()) == pytest.approx(rates.to_numpy(), abs=1e-4)

    truth = pd.read_csv(folder / "truth.csv").set_index(keys)["log_rate"].loc[ratings.index]
    simulated = fit.ratings(truth.to_numpy(), np.random.default_rng(2))
    # The mean of about 2500 ratings with a noise SD of 0.5 has a standard error near 0.01.
    rated = ratings.notna().to_numpy()
    assert simulated[rated].mean() == pytest.approx(ratings.to_numpy()[rated].mean(), abs=0.05)

    designs = pd.DataFrame({"design": ["proposed", "registered_fit"], "sd_day": 0.44})
    thresholds = designs.assign(t_pass=[1.0, 2.0], benefit_cutoff=[3.0, 4.0])
    result, _ = wp23.g1_decision(table, plan, thresholds, seed=1, boots=10)
    assert (result["t_pass"], result["benefit_cutoff"]) == (2.0, 4.0)
    with pytest.raises(ValueError, match="design g1"):
        wp23.g1_decision(table, plan, thresholds.iloc[:1], seed=1, boots=10)
    repeated = pd.concat([table, table.iloc[[0]].assign(period=8)])
    with pytest.raises(ValueError, match=rf"more journeys than planned: {table.participant[0]} "):
        wp23.g1_decision(repeated, plan, thresholds, seed=1, boots=10)


def test_interim_power_accounts_for_the_smaller_sd_of_fitted_rates(plan):
    from msbench.design.analysis import wp23

    exact = g1.achieved_power([0.3, 0.6], plan, reps=40)
    fitted = g1.achieved_power([0.3, 0.6], plan, wp23.FittedRates(plan, seed=1), reps=40)
    assert exact["sd_day"].to_numpy() == pytest.approx([0.3, 0.6], abs=0.02)
    # A fitted SD of 0.6 needs a true SD near 0.78, and there the design has less power.
    assert fitted["sd_day"].to_numpy() == pytest.approx([0.34, 0.78], abs=0.03)
    loss = exact["power_at_estimate"] - fitted["power_at_estimate"]
    assert loss[0] < 0.05 and loss[1] > 0.1


def test_prereg_check_reuses_only_data_of_the_same_seed_and_plan(plan, tmp_path, monkeypatch):
    from msbench.design import simulate
    from msbench.design.check import _ensure_data

    monkeypatch.setitem(simulate.QUICK_N, "wp43", 2)

    def ratings(plan, seed: int) -> Path:
        return _ensure_data("wp43", plan, tmp_path, seed, quick=True) / "ratings.csv"

    table = ratings(plan, 1)
    first = table.read_text()
    table.write_text("not simulated again")
    assert ratings(plan, 1).read_text() == "not simulated again"

    stale = tmp_path / "wp43" / "motion" / "P003__S1.csv"
    stale.write_text("journey of a larger study")
    fresh = simulate.simulate_study("wp43", plan, tmp_path / "fresh", seed=2, quick=True)
    assert ratings(plan, 2).read_text() == (fresh / "ratings.csv").read_text() != first
    assert not stale.exists()

    measures = dataclasses.replace(plan.measures, rating_interval_s=120.0)
    other = dataclasses.replace(plan, measures=measures)
    assert pd.read_csv(ratings(other, 2))["t"].min() == 120.0


def test_a_simulation_does_not_replace_a_recorded_study(plan, tmp_path):
    from msbench.design.check import _ensure_data

    folder = tmp_path / "wp43"
    folder.mkdir()
    (folder / "dataset.toml").write_text('id = "road_study"\nnotes = "recorded"\n')
    (folder / "ratings.csv").write_text("recorded")
    with pytest.raises(FileExistsError, match="another dataset"):
        _ensure_data("wp43", plan, tmp_path, seed=1, quick=True)
    assert (folder / "ratings.csv").read_text() == "recorded"


def test_r_gets_the_tables_of_the_study_and_no_journey_table(plan, tmp_path):
    from msbench.design.check import check_wp43

    data = tmp_path / "out" / "crosscheck" / "data"
    data.mkdir(parents=True)
    check_wp43(plan, tmp_path / "sim", tmp_path / "out", seed=1, quick=True)
    tables = ("sessions", "exposure", "ratings", "task_summary")
    assert {p.name for p in data.iterdir()} == {f"wp43_{name}.csv" for name in tables}
    for name in tables:
        source = tmp_path / "sim" / "wp43" / f"{name}.csv"
        assert (data / f"wp43_{name}.csv").read_bytes() == source.read_bytes()


def test_crosscheck_allows_the_monte_carlo_error_of_the_threshold(tmp_path):
    from msbench.design.crosscheck import compare

    def failures(t_pass_r: float) -> int:
        for side, t_pass in (("python", 0.0320), ("r", t_pass_r)):
            folder = tmp_path / "crosscheck" / side
            folder.mkdir(parents=True, exist_ok=True)
            row = pd.DataFrame({"sd_day": [0.44], "t_pass": t_pass, "t_pass_se": 0.0002})
            row.to_csv(folder / "g1_t_pass.csv", index=False)
        return compare(tmp_path).set_index("table").loc["g1_t_pass", "failed"]

    # Four standard errors of the difference are 4 * sqrt(2) * 0.0002 = 0.00113.
    assert failures(0.0331) == 0
    assert failures(0.0332) == 1


def test_journey_mean_uses_the_planned_rating_times(plan, tmp_path):
    from msbench.design.analysis import wp43

    def journey(*args):
        return ("reactive", "2028-03-01", *args)

    stop_at_7 = {**dict.fromkeys(range(1, 10), 1), 10: 7}
    gap = {m: v for m, v in stop_at_7.items() if m != 5}
    request = {**dict.fromkeys(range(1, 12), 0), 12: 5}
    late = {**dict.fromkeys(range(1, 31), 1), **dict.fromkeys(range(31, 41), 6)}
    # The rating at 5.4 min lies nearer to minute 5 than the one at 4.55 min.
    off_grid = {**dict.fromkeys((1, 2, 3, 4, 6), 0), 4.55: 9, 5.4: 3}
    folder = _kit_folder(
        tmp_path / "kit",
        {
            ("P1", "S1"): journey(10, 1, stop_at_7),
            ("P2", "S1"): journey(10, 1, gap),
            ("P3", "S1"): journey(12, 1, request),
            ("P4", "S1"): journey(12, 0, request),
            ("P5", "S1"): journey(40, 0, late),
            ("P6", "S1"): journey(6, 0, off_grid),
        },
    )
    means = wp43.journey_table(folder, plan).set_index("participant").misc
    assert means["P1"] == pytest.approx((9 * 1 + 21 * 7) / 30)
    assert means["P2"] == pytest.approx((8 * 1 + 21 * 7) / 29)
    assert means["P3"] == pytest.approx((11 * 0 + 19 * 5) / 30)  # stop at the own request
    assert means["P4"] == pytest.approx(5 / 12)  # stop for another reason
    assert means["P5"] == pytest.approx(1.0)  # ratings after the planned 30 min
    assert means["P6"] == pytest.approx(3 / 6)

    # An older kit has no stop flag. Then only a rating of 7 marks a stop.
    sessions = pd.read_csv(folder / "sessions.csv").drop(columns="stopped")
    sessions.to_csv(folder / "sessions.csv", index=False)
    table = wp43.journey_table(folder, plan).set_index("participant")
    assert table.misc["P1"] == means["P1"] and table.misc["P3"] == means["P4"]
    assert table.index[table.stopped].tolist() == ["P1", "P2"]


def test_a_missing_journey_removes_only_its_own_pairs(plan, tmp_path):
    from scipy import stats

    from msbench.design.analysis import wp43
    from msbench.design.simulate import simulate_study

    # The last participant of the simulated trial has no reactive journey.
    folder = simulate_study("wp43", plan, tmp_path / "wp43", seed=3, quick=True)
    table = wp43.journey_table(folder, plan)
    assert table.groupby("participant").size().tolist() == [3] * 11 + [2]
    arms = {arm: g.set_index("participant") for arm, g in table.groupby("arm")}
    difference = arms["forecast_driven"].misc - arms["always_on"].misc
    margin = stats.ttest_1samp(difference, plan.wp43.margin, alternative="less")

    # One always-on journey has no answered question, so it has no reading speed.
    summary = pd.read_csv(folder / "task_summary.csv")
    first = table[(table.participant == "P001") & (table.arm == "always_on")].session.item()
    summary.loc[(summary.participant == "P001") & (summary.session == first), "crs"] = np.nan
    summary.to_csv(folder / "task_summary.csv", index=False)
    result = wp43.analyse(folder, plan)
    assert (result["n_pairs"], result["n_pairs_crs"]) == (12, 11)
    assert result["ni_t"] == pytest.approx(margin.statistic)
    reading = arms["forecast_driven"].crs - arms["always_on"].crs
    assert result["crs_diff_mean"] == pytest.approx(reading.drop("P001").mean())
    assert np.isfinite([result["lmm_misc_est"], result["lmm_crs_est"]]).all()


def test_median_time_is_the_first_event_time_below_one_half():
    from msbench.design.analysis import wp43

    # 12 journeys per arm, all with an event: S is 6 / 12 after the sixth and 5 / 12 after
    # the seventh event.
    arms = ("always_on", "reactive", "forecast_driven")
    table = pd.DataFrame(
        [
            {
                "participant": p,
                "arm": arm,
                "usable_time_s": 100.0 * p + (p + k) % 3,
                "usable_event": 1,
            }
            for k, arm in enumerate(arms)
            for p in range(1, 13)
        ]
    )
    out = wp43.usable_time(table)
    assert [out[f"km_median_s_{arm}"] for arm in arms] == [701.0, 702.0, 700.0]
    # With an event in half of the journeys, S ends at 6 / 12 and never falls below.
    table["usable_event"] = (table["participant"] <= 6).astype(int)
    assert np.isnan(wp43.usable_time(table)["km_median_s_reactive"])


def test_an_alarm_shortly_before_the_onset_is_a_false_alarm(plan):
    from msbench.design.analysis.wp13 import Monitored, evaluate

    # The score crosses 1 upwards at 5, 15 and 19 min. The onset is at 20 min, so the
    # alarms come 15, 5 and 1 min before it. A warning needs 10 to 2 min.
    t = 60.0 * np.arange(1, 20)
    score = np.isin(t, (300.0, 900.0, 1140.0)) * 2.0
    with_onset = Monitored("P1", "S1", t, score, onset=1200.0, stop=1200.0)
    without = Monitored("P2", "S1", t, score, onset=np.nan, stop=1800.0)
    result = evaluate([with_onset, without], 1, 1.0, plan)
    assert (result["warned"], result["false_alarms"]) == (1, 2 + 3)
    assert result["fa_per_30min"] == pytest.approx(5 / (50 / 30))

    late = Monitored("P3", "S1", t[-1:], score[-1:], onset=1200.0, stop=1200.0)
    result = evaluate([late], 1, 1.0, plan)
    assert (result["warned"], result["false_alarms"]) == (0, 1)


def test_an_unclear_order_of_journeys_is_an_error():
    from msbench.design.analysis.journeys import add_order

    def periods(*journeys):
        table = pd.DataFrame(journeys, columns=["session", "date"])
        return add_order(table.assign(participant="P1", condition="a")).period.tolist()

    assert periods(("S2", "2028-03-01"), ("S1", "2028-03-01")) == [2, 1]
    assert periods(("pm", "2028-03-02"), ("am", "2028-03-01")) == [2, 1]
    assert periods(("S1", None)) == [1]
    for unclear in (
        [("am", "2028-03-01"), ("pm", "2028-03-01")],
        [("A1", "2028-03-01"), ("B2", "2028-03-01")],
        [("S1", "2028-03-01"), ("S01", "2028-03-01")],
        [("S1", "2028-03-01"), ("S2", None)],
    ):
        with pytest.raises(ValueError, match="journeys of P1"):
            periods(*unclear)
    planned = pd.DataFrame({"participant": "P1", "session": ["am", "pm"], "date": "2028-03-01",
                            "condition": ["b", "a"], "period": [2, 1]})  # fmt: skip
    assert set(add_order(planned).sequence) == {"a > b"}


def test_simulated_studies_follow_the_planning_file(plan):
    from msbench.design.simulate import simulate_journeys

    short = dataclasses.replace(plan, h1=dataclasses.replace(plan.h1, journey_min=12.0))
    stops = [j.result["stop"] for j in simulate_journeys("wp13", short, 1, quick=True)]
    assert max(stops) == 12 * 60

    # Without any other variation, the log rates of the two cues differ by the planned amount.
    exact = {"sd_day_log_rate": 0.0, "sim_sd_person_by_cue": 0.0, "period_slope_log_rate": 0.0}
    w = dataclasses.replace(
        plan.wp23, **exact, sim_pop_diff_log_rate=0.5, sd_between_person_override=0.0
    )
    plan = dataclasses.replace(short, wp23=w)
    rates = {
        j.row["condition"]: j.truth["log_rate"]
        for j in simulate_journeys("wp23", plan, 1, quick=True)
    }
    assert rates["vibrotactile"] - rates["visual"] == pytest.approx(0.5)


def test_simulated_studies_share_no_stretch_of_road(plan):
    from msbench.design.simulate import simulate_journeys

    stretches = []
    for study in ("wp13", "wp23", "wp43"):
        for seed in (1000, 1031, 1062):
            first_two = itertools.islice(simulate_journeys(study, plan, seed, quick=True), 2)
            routes = {j.route.name: j.route for j in first_two}
            for route in routes.values():
                stretches += [part.tobytes() for part in np.split(route.motion.acc, 6)]
    assert len(stretches) == 3 * (2 + 1 + 1) * 6
    assert len(set(stretches)) == len(stretches)


def test_a_short_planned_route_repeats_its_provoking_stretches(plan, tmp_path):
    from msbench.design.simulate import simulate_journeys

    t = np.arange(1001.0)
    profile = {"t_s": t, "v_mps": 10.0, "kappa_1pm": 0.0, "provoking": (t < 400).astype(int)}
    pd.DataFrame(profile).to_csv(tmp_path / "loop.csv", index=False)
    journeys = simulate_journeys("wp43", plan, 1, True, {"loop": tmp_path / "loop.csv"})
    flags = next(journeys).route.provoking
    # The second lap starts after 1000 s.
    assert flags[:400].all() and not flags[400:1000].any()
    assert flags[1000:1400].all() and not flags[1400:].any()


def test_a_known_cue_gives_the_same_journey_as_a_cue_chosen_per_rating(plan):
    from msbench.design.simulate import population_model, run_journey

    pop, drive = population_model(), np.full(1800, 0.8)
    cue = np.tile([1.0, 1.0, 0.0, 0.0, 0.0], 6)
    ends = set()
    for scale in (1.0, 40.0):
        args = (drive, scale * np.exp(pop.log_k1[0]), pop, 0.3)
        known = run_journey(*args, cue, plan, np.random.default_rng(1))
        chosen = run_journey(*args, lambda r: cue[len(r)], plan, np.random.default_rng(1))
        for key in known:
            assert np.array_equal(known[key], chosen[key]), key
        assert known["t"][-1] == known["stop"] == 60.0 * known["value"].size
        ends.add(known["stopped"])
    assert ends == {False, True}


def test_every_simulated_journey_uses_the_motion_of_its_own_route(plan):
    """The rating model once took the drive of the first route for every later study."""
    from msbench.design.simulate import amplitude_drive, study_routes

    calm_first, provoking_first = study_routes("wp13", plan, 1)
    a, b = amplitude_drive(calm_first.motion), amplitude_drive(provoking_first.motion)
    half = a.size // 2
    assert a[:half].mean() < 0.7 * a[half:].mean()
    assert b[half:].mean() < 0.7 * b[:half].mean()


def test_simulated_trial_can_add_a_no_cue_arm(plan):
    from msbench.design.replicate import ARMS
    from msbench.design.simulate import simulate_journeys

    journeys = list(simulate_journeys("wp43", plan, 3, quick=True, arms=ARMS))
    assert len(journeys) == 12 * len(ARMS)
    for j in journeys:
        cue = j.result["x_s"]
        assert (cue == 0.0).all() if j.row["condition"] == "no_cue" else cue.max() <= 1.0
    routes = {(j.participant, j.route.name) for j in journeys}
    assert len(routes) == 12


def test_replicated_studies_report_every_contrast(plan):
    from msbench.design import replicate

    trial = replicate.trial_replicate(5, plan, quick=True)
    for a, b in replicate.CONTRASTS:
        for y in replicate.OUTCOMES:
            expected = trial[f"{a}_{y}"] - trial[f"{b}_{y}"]
            assert trial[f"{a}_vs_{b}_{y}_diff"] == pytest.approx(expected, abs=1e-9)
    assert trial["always_on_misc"] < trial["no_cue_misc"]
    assert trial["always_on_wpm"] < trial["no_cue_wpm"]
    assert 0.0 < trial["no_cue_onset"] <= 1.0
    assert trial["no_cue_stopped"] <= trial["no_cue_strong"] <= trial["no_cue_onset"]
    assert 0.0 < trial["no_cue_symptom_free_min"] < 30.0

    forecast = replicate.forecast_replicate(5, plan, quick=True)
    errors = [forecast[f"current_rating_mae_{h:g}min"] for h in (2, 5, 10)]
    assert errors == sorted(errors)

    summary = replicate.summarise(pd.DataFrame([trial, {**trial, "seed": 6}]), "trial")
    assert summary.set_index("quantity").loc["h3", "reps"] == 2


def test_planning_values_follow_from_published_statistics():
    from msbench.design.published import chance_gain_of_best, paired_sd

    # Kim et al. (CHI EA 2026, doi 10.1145/3772363.3798367): no cue and three visual cues.
    cues = [2.06, 1.61, 1.80]
    sd = paired_sd([1.75, *cues], n=20, f=0.886)
    assert sd == pytest.approx(1.26, abs=0.01)
    best_by_chance = np.mean(cues) - chance_gain_of_best(3, sd)
    assert best_by_chance == pytest.approx(1.07, abs=0.01)

    # Simulated repeated measures give back the SD that they were drawn with.
    rng = np.random.default_rng(0)
    n, k, noise = 4000, 4, 0.7
    x = rng.normal(0.0, 1.0, (n, 1)) + rng.normal([0.0, 0.3, 0.1, 0.2], noise, (n, k))
    centred = x - x.mean(axis=1, keepdims=True) - x.mean(axis=0) + x.mean()
    f = n * x.mean(axis=0).var(ddof=1) / ((centred**2).sum() / ((n - 1) * (k - 1)))
    assert paired_sd(x.mean(axis=0), n, f) == pytest.approx(noise * np.sqrt(2), rel=0.02)

    with pytest.raises(ValueError):
        paired_sd([1.0], n=20, f=1.0)
    with pytest.raises(ValueError):
        chance_gain_of_best(1, 1.0)


def test_a_lower_build_up_rate_makes_fewer_passengers_sick(plan):
    from msbench.design import replicate

    for one, onsets in (
        (replicate.trial_replicate, "no_cue_onset"),
        (replicate.forecast_replicate, "test_onsets"),
    ):
        planned = one(5, plan, quick=True)
        fewer = one(5, plan, quick=True, log_rate_shift=-0.9)
        assert fewer[onsets] < planned[onsets]


def test_replicate_records_sample_size_and_rate_shift(tmp_path):
    from msbench.cli import main

    options = "--quick --reps 1 --workers 1 --routes none --trial-n 84 --test-n 84"
    main(
        [
            "design",
            "replicate",
            *options.split(),
            "--log-rate-shift",
            "-0.3",
            "--out",
            str(tmp_path),
        ]
    )
    info = json.loads((tmp_path / "run_info.json").read_text())["replicate"]["parameters"]
    assert info["trial_n"] == info["test_n"] == 84
    assert info["log_rate_shift"] == -0.3
    assert info["studies"] == ["trial_alternating", "forecast"]


def test_replicate_runs_the_chosen_studies_with_another_preview(tmp_path):
    from msbench.cli import main

    options = "--quick --reps 20 --workers 1 --studies trial_alternating --preview-s"
    words = {}
    for preview in ("40", "160"):
        out = tmp_path / preview
        main(["design", "replicate", *options.split(), preview, "--out", str(out)])
        assert not (out / "replicates_forecast.csv").exists()
        words[preview] = pd.read_csv(out / "replicates_trial_alternating.csv")
    # A longer preview keeps the cue on for longer, which slows reading. The order of the means
    # is wrong in 14 % of the runs with 2 replicates and in none of 4000 with 20.
    wpm = {k: v["forecast_driven_vs_always_on_wpm_diff"].mean() for k, v in words.items()}
    assert wpm["160"] < wpm["40"]
