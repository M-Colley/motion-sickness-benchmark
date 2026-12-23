"""Cross-model test of personalisation and the simulated arms of a crossover trial."""

import numpy as np
import pandas as pd
import pytest
from msmodels.accumulators import OmanPower

from msbench.closedloop import crossmodel as cm
from msbench.closedloop import crossmodel_arms as arms
from msbench.closedloop.twopath import trial_map

FIT = pd.Series({"k1": 30.0, "tau1": 55.0, "tau2": 650.0, "p": 0.4})
PRIOR = (np.log(30.0), 0.8)


@pytest.mark.parametrize("generator", cm.GENERATORS)
def test_generators_share_the_cue_free_severity(generator):
    """Every generator is scaled to the reference rating of the fitted Oman passenger."""
    truth = cm.sample_truth(generator, FIT, 0.1, np.random.default_rng(0))
    ref = np.full(cm.REF_TRIALS * cm.N_T, cm.REF_AMP)
    oman = OmanPower(k1=FIT.k1, tau1=FIT.tau1, tau2=FIT.tau2, p=FIT.p).run(ref, cm.FS)[0][-1]
    out = truth.scale * truth.acc.run(ref, cm.FS)[0][-1]
    assert out == pytest.approx(np.clip(oman, 0.5, 9.0), rel=1e-6)
    assert all(-0.2 <= e <= 0.8 for e in truth.eff)


@pytest.mark.parametrize("generator", cm.GENERATORS)
def test_the_table_gives_the_cue_free_misc_of_the_reference_journey(generator):
    """All generators are scaled to the fitted Oman passenger, so the column holds that level."""
    ref = np.full(cm.REF_TRIALS * cm.N_T, cm.REF_AMP)
    oman = OmanPower(k1=FIT.k1, tau1=FIT.tau1, tau2=FIT.tau2, p=FIT.p).run(ref, cm.FS)[0][-1]
    row = cm.simulate(
        (7, generator, 0.1, 0.3, FIT, PRIOR, 55.0, 650.0, 0.5, 1.0, 1, 1, 10, "default")
    )
    assert row["cue_free_misc_ref"] == pytest.approx(oman)


def test_cue_lowers_sickness_and_adds_disruption():
    truth = cm.Truth("oman", OmanPower(k1=30.0, tau1=55.0, tau2=650.0), 1.0, (0.5, 0.3), 1.0, 0.5)
    day = cm.sample_day(np.random.default_rng(1), 8, 0.0)
    off = arms.run_detail(truth, day, cm.Constant(0, 0.0))
    on = arms.run_detail(truth, day, cm.Constant(0, 1.0))
    assert on["misc"] < off["misc"]
    assert off["dose"] == 0.0 and on["dose"] == pytest.approx(1.0)
    assert off["disruption"] == 0.0 < on["disruption"]


def test_mixed_route_alternates_calm_and_provoking_stretches():
    route = cm.mixed_route(40, np.random.default_rng(2))
    calm, provoking = route < 0.5, route > 1.0
    assert route.size == 40 and np.all(calm | provoking)
    assert calm.any() and provoking.any()
    day = cm.sample_day(np.random.default_rng(3), 20, 0.3, "mixed")
    assert np.all((day.amp < 0.5) | (day.amp > 1.0))


def test_planned_route_repeats_one_route_of_the_library():
    """The README states that 2 of the 107 trials on the planned routes are below 0.7 m/s²."""
    library = cm.planned_amplitudes()
    trials = np.concatenate(list(library.values()))
    assert (len(library), trials.size, np.sum(trials < 0.7)) == (6, 107, 2)
    amp = cm.sample_day(np.random.default_rng(3), 40, 0.0, "planned").amp
    assert any(np.array_equal(amp, np.resize(a, 40)) for a in library.values())
    with pytest.raises(ValueError, match="route"):
        cm.sample_day(np.random.default_rng(3), 40, 0.0, "motorway")


def test_trial_map_equals_the_filters():
    """One matrix step per trial gives the values of the filtered one-second drive."""
    drives = np.random.default_rng(0).uniform(0.0, 2.5, 8)
    acc = OmanPower(k1=30.0, k2=1.0, tau1=55.0, tau2=650.0, p=0.4)
    step = trial_map(650.0, 55.0, cm.FS, cm.N_T)
    state, zs, zf = None, np.zeros(2), np.zeros(2)
    for d in drives:
        out, state = acc.run(np.full(cm.N_T, d), cm.FS, state)
        slow, fast, zs, zf = step.advance(zs, zf, d)
        assert (slow + 30.0 * fast) ** 0.4 == pytest.approx(out[-1], rel=1e-8)


def test_the_day_deviation_of_a_belief_is_the_day_effect_of_the_passengers():
    """The deviation of the day multiplies MISC by exp(N(0, sigma_day)), as ``sample_day`` does.

    All particles are the same person here. At a large gain the slow path is negligible and
    MISC = (k1 u_f) ** p, so the spread of log MISC over the particles is that of the day.
    """
    one_person = (np.log(1e5), 0.0)
    belief = cm.Belief(np.random.default_rng(1), 4000, one_person, 55.0, 650.0, sigma_day=0.3)
    misc, _, _ = belief._trial(1.5, belief.zs, belief.zf, np.exp(belief.logk1))
    assert np.log(misc).std() == pytest.approx(0.3, rel=0.05)


def test_the_level_of_a_person_does_not_drift_between_journeys():
    """Without ratings, a new day adds only the jitter (SD 0.05) to the spread of the level."""
    belief = cm.Belief(np.random.default_rng(2), 4000, (3.0, 0.8), 55.0, 650.0, sigma_day=0.3)
    for _ in range(9):
        belief.new_journey()
    assert belief.person.std() == pytest.approx(np.hypot(0.8, 0.05 * 3), rel=0.05)
    assert belief.logk1.std() == pytest.approx(np.hypot(belief.person.std(), 0.3 / 0.4), rel=0.05)


def test_every_controller_starts_a_journey_with_the_same_model(monkeypatch):
    """No journey gives a rating here, so all beliefs keep the spread of persons and days."""
    spread = []

    def no_ratings(truth, day, policy):
        if hasattr(policy, "b"):
            spread.append(policy.b.logk1.std())
        return 0.0

    def no_ratings_detail(truth, day, policy):
        no_ratings(truth, day, policy)
        return {"misc": 0.0, "dose": 0.0, "disruption": 0.0, "stopped": False}

    monkeypatch.setattr(cm, "run_journey", no_ratings)
    monkeypatch.setattr(arms, "run_detail", no_ratings_detail)
    head = (3, "oman", 0.1, 0.3, FIT, (3.0, 0.8), 55.0, 650.0, 0.5, 1.0, 4)
    cm.simulate((*head, 3, 4000, "default"))
    # Calibration, three journeys of two learners, two evaluation journeys of six controllers.
    assert len(spread) == 1 + 3 * 2 + 2 * 6
    arms.simulate_arms((*head, 4000, 0.4, "default", 6.0, 0.05))
    assert len(spread) == 19 + 2 * 4
    assert spread == pytest.approx([np.hypot(0.8, 0.3 / 0.4)] * 27, rel=0.05)


def test_rating_likelihood_sums_to_one():
    """Ratings of 0 and 10 collect the tails that the scale clips."""
    amp, total = 1.8, np.zeros(50)
    for rating in range(11):
        belief = cm.Belief(np.random.default_rng(4), 50, PRIOR, 55.0, 650.0, sigma_day=0.3)
        belief.observe(0, 0.0, amp, float(rating), 0.0)
        total += np.exp(belief.logw)
    assert total == pytest.approx(np.ones(50), abs=1e-6)


def test_planner_returns_a_valid_action():
    belief = cm.Belief(np.random.default_rng(4), 50, PRIOR, 55.0, 650.0, sigma_day=0.3)
    family, x = belief.plan(np.full(5, 1.5), (0, 1), n_draws=2)
    assert family in (0, 1) and x in cm.GRID


def test_planner_saves_the_cue_on_a_calm_stretch():
    """With route preview, no cue is the cheapest plan while the road stays calm."""
    belief = cm.Belief(np.random.default_rng(5), 50, PRIOR, 55.0, 650.0, d_prior=1.0, sigma_day=0.3)
    _, x = belief.plan(np.full(5, 0.05), (0,), eff=0.3, n_draws=2)
    assert x == 0.0


def test_two_passengers_of_the_main_grid():
    args = ("leaky_dose", 0.1, 0.3, FIT, PRIOR, 55.0, 650.0, 0.5, 1.0, 4, 1, 40, "default")
    frame = pd.DataFrame([cm.simulate((seed, *args)) for seed in (7, 8)])
    costs = ["cost_none", "cost_population", "cost_pop_controller", "cost_learned_choice"]
    values = frame[[*costs, "learn_cost"]].to_numpy()
    assert np.isfinite(values).all() and (values >= 0.0).all()
    assert frame.family_hat.isin([0, 1]).all()
    summary = cm.summarise(pd.concat([frame, frame.assign(sigma_pc=0.0)]))
    assert {"gain_controller_vs_population", "gain_choice_learned"} <= set(summary.columns)
    r = summary.set_index("sigma_pc").r_efficacy_difference
    assert np.isnan(r[0.0]) and np.isfinite(r[0.1])


def arm_rows(route="mixed", n_trials=12, epsilon=0.05):
    args = (9, "oman", 0.1, 0.3, FIT, PRIOR, 55.0, 650.0, 0.5, 1.0, n_trials, 60, 0.4, route,
            6.0, epsilon)  # fmt: skip
    return pd.DataFrame(arms.simulate_arms(args))


def test_one_passenger_of_the_trial_arms():
    rows = arm_rows()
    assert len(rows) == 2 * len(arms.ARMS)
    first = rows[rows.journey == 0].set_index("arm")
    assert first.loc["none", "dose"] == 0.0 and first.loc["full", "dose"] <= 1.0
    assert rows.dose.between(0.0, 1.0).all() and (rows.misc >= 0.0).all()
    summary = arms.summarise(pd.concat([rows, rows.assign(seed=10)])).loc[0]
    assert summary["n"] == 2
    assert summary["controller_minus_full_misc"] == pytest.approx(
        summary["controller_misc"] - summary["full_misc"]
    )
    assert summary["full_misc_reduction"] == pytest.approx(
        1.0 - summary["full_misc"] / summary["none_misc"]
    )


def test_matched_arm_has_the_disruption_cost_of_the_controller():
    rows = arm_rows().set_index(["journey", "arm"])
    assert not rows.stopped.any()
    for j in (0, 1):
        assert rows.loc[(j, "matched"), "disruption"] == pytest.approx(
            rows.loc[(j, "controller"), "disruption"]
        )


def test_on_off_arm_uses_only_two_levels():
    """With levels 0 and 1, the mean squared intensity equals the mean intensity.

    The disruption cost is proportional to the first, so its ratio to the dose is that of the
    arm that is always on. The arm has to switch, or the ratio shows nothing.
    """
    rows = arm_rows().set_index(["arm", "journey"])
    full, on_off = rows.loc["full"], rows.loc["on_off"]
    assert np.allclose(on_off.disruption / on_off.dose, full.disruption / full.dose)
    assert on_off.dose.between(0.0, 1.0, inclusive="neither").all()


def test_risk_rule_uses_the_lowest_intensity_that_keeps_the_limit():
    """No cue on a calm road, full intensity where no intensity is safe, and the reason why."""

    def rule(epsilon):
        belief = cm.Belief(np.random.default_rng(6), 200, PRIOR, 55.0, 650.0, sigma_day=0.3)
        return arms.RiskRule(belief, 0, 0.6, 6.0, epsilon)

    calm, rough = np.full(10, 0.1), np.full(10, 2.0)
    assert rule(0.05).suggest(0, calm)[1] == 0.0
    assert rule(0.0).suggest(0, np.full(10, 20.0))[1] == 1.0
    assert rule(0.05).suggest(0, rough)[1] >= rule(0.5).suggest(0, rough)[1]
