"""Cross-model test of personalisation and the simulated arms of a crossover trial."""

import numpy as np
import pandas as pd
import pytest
from msmodels.accumulators import OmanPower

from msbench.closedloop import crossmodel as cm
from msbench.closedloop import crossmodel_arms as arms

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


def test_cue_lowers_sickness_and_adds_disruption():
    truth = cm.Truth("oman", OmanPower(k1=30.0, tau1=55.0, tau2=650.0), 1.0, (0.5, 0.3), 1.0, 0.5)
    day = cm.sample_day(np.random.default_rng(1), 8, 0.0)
    off = arms.run_detail(truth, day, cm.Constant(0, 0.0))
    on = arms.run_detail(truth, day, cm.Constant(0, 1.0))
    assert on["misc"] < off["misc"]
    assert off["dose"] == 0.0 and on["dose"] == pytest.approx(1.0)
    assert off["disruption"] == 0.0 < on["disruption"]


def test_mixed_route_alternates_calm_and_provoking_stretches(monkeypatch):
    route = cm.mixed_route(40, np.random.default_rng(2))
    calm, provoking = route < 0.5, route > 1.0
    assert route.size == 40 and np.all(calm | provoking)
    assert calm.any() and provoking.any()
    monkeypatch.setenv("CROSSMODEL_ROUTE", "mixed")
    day = cm.sample_day(np.random.default_rng(3), 20, 0.3)
    assert np.all((day.amp < 0.5) | (day.amp > 1.0))


def test_planner_returns_a_valid_action():
    belief = cm.Belief(np.random.default_rng(4), 50, PRIOR, 55.0, 650.0)
    family, x = belief.plan(np.full(5, 1.5), (0, 1), n_draws=2)
    assert family in (0, 1) and x in cm.GRID


def test_planner_saves_the_cue_on_a_calm_stretch():
    """With route preview, no cue is the cheapest plan while the road stays calm."""
    belief = cm.Belief(np.random.default_rng(5), 50, PRIOR, 55.0, 650.0, d_prior=1.0)
    _, x = belief.plan(np.full(5, 0.05), (0,), eff=0.3, n_draws=2)
    assert x == 0.0


def test_two_passengers_of_the_main_grid():
    args = ("leaky_dose", 0.1, 0.3, FIT, PRIOR, 55.0, 650.0, 0.5, 1.0, 4, 1, 40)
    frame = pd.DataFrame([cm.simulate((seed, *args)) for seed in (7, 8)])
    costs = ["cost_none", "cost_population", "cost_pop_controller", "cost_learned_choice"]
    values = frame[[*costs, "learn_cost"]].to_numpy()
    assert np.isfinite(values).all() and (values >= 0.0).all()
    assert frame.family_hat.isin([0, 1]).all()
    summary = cm.summarise(pd.concat([frame, frame.assign(sigma_pc=0.0)]))
    assert {"gain_controller_vs_population", "gain_choice_learned"} <= set(summary.columns)
    r = summary.set_index("sigma_pc").r_efficacy_difference
    assert np.isnan(r[0.0]) and np.isfinite(r[0.1])


def test_one_passenger_of_the_trial_arms():
    args = (9, "oman", 0.1, 0.3, FIT, PRIOR, 55.0, 650.0, 0.5, 1.0, 4, 40, 0.4)
    rows = arms.simulate_arms(args)
    assert len(rows) == 2 * len(arms.ARMS)
    by_arm = {r["arm"]: r for r in rows if r["journey"] == 0}
    assert by_arm["none"]["dose"] == 0.0
    assert all(0.0 <= r["dose"] <= 1.0 and r["misc"] >= 0.0 for r in rows)
    summary = arms.summarise(pd.DataFrame(rows + [{**r, "seed": 10} for r in rows]))
    assert summary.loc[0, "n"] == 2
