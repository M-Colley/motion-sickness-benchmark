"""Closed-loop environment and policies."""

import numpy as np
import pytest

from msbench.closedloop.environment import Context, CueEnv, Journey, Passenger
from msbench.closedloop.policies import (
    FixedPolicy,
    GreyBoxPolicy,
    RandomPolicy,
    RiskBoundedPolicy,
    _weighted_quantiles,
)

PASSENGER = Passenger(k1=40.0, tau1=50.0, tau2=600.0, efficacy=0.6, disruption=0.3)
JOURNEY = Journey(amplitude=np.full(12, 1.5))


def run(policy, passenger=PASSENGER, journey=JOURNEY, seed=3):
    env = CueEnv(passenger, journey, seed=seed)
    policy.reset(journey.n_trials, seed)
    results = []
    while not env.done:
        ctx = env.context()
        result = env.step(policy.suggest(ctx))
        policy.observe(ctx, result)
        results.append(result)
    return env, results


def test_rollout_equals_stepwise_total():
    env, results = run(FixedPolicy(0.5))
    total, trace = env.rollout(np.full(JOURNEY.n_trials, 0.5))
    assert total == pytest.approx(sum(r.true_cost for r in results))
    assert trace[-1] == pytest.approx(results[-1].true_misc)


def test_sickness_accumulates_and_cue_reduces_it():
    _, none = run(FixedPolicy(0.0))
    _, full = run(FixedPolicy(1.0))
    levels = [r.true_misc for r in none]
    assert np.all(np.diff(levels) > 0)
    assert full[-1].true_misc < none[-1].true_misc


def test_same_cue_gives_different_rating_later():
    """The moving target: an identical trial costs more once the state has built up."""
    _, results = run(FixedPolicy(0.5))
    assert results[-1].true_cost > results[0].true_cost + 1.0


def test_noise_is_common_across_policies():
    """On a still road MISC is 0 under every cue, so the reports show the noise alone."""
    passenger = Passenger(k1=40.0, tau1=50.0, tau2=600.0, efficacy=0.6, disruption=0.0,
                          rating_noise=3.0)  # fmt: skip
    still = Journey(amplitude=np.zeros(12))
    _, weak = run(FixedPolicy(0.3), passenger, still, seed=11)
    _, strong = run(FixedPolicy(0.9), passenger, still, seed=11)
    assert [r.rating for r in weak] == [r.rating for r in strong]
    assert [r.disruption for r in weak] == [r.disruption for r in strong]
    assert any(r.rating > 0 for r in weak) and any(r.disruption > 0 for r in weak)


def test_stop_rule_ends_the_journey():
    sensitive = Passenger(k1=2000.0, tau1=30.0, tau2=300.0, efficacy=0.0, disruption=0.3)
    env, results = run(FixedPolicy(0.0), passenger=sensitive)
    assert env.stopped and len(results) < JOURNEY.n_trials
    total, _ = env.rollout(np.zeros(JOURNEY.n_trials))
    charged = sum(r.true_cost for r in results) + env.stop_at * (JOURNEY.n_trials - len(results))
    assert total == pytest.approx(charged)


def test_gating_weakens_the_cue_as_sickness_builds():
    gated = Passenger(k1=40.0, tau1=50.0, tau2=600.0, efficacy=0.6, gating=3.0)
    assert gated.remaining(1.0, rating=0.0) == pytest.approx(0.4)
    assert gated.remaining(1.0, rating=6.0) > 0.85


def test_greybox_learns_efficacy_and_disruption():
    policy = GreyBoxPolicy(tau1=50.0, tau2=600.0, prior_log_k1=(3.5, 0.8))
    passenger = Passenger(k1=40.0, tau1=50.0, tau2=600.0, efficacy=0.6, disruption=0.3,
                          rating_noise=0.2)  # fmt: skip
    journey = Journey(amplitude=np.full(30, 1.5))
    env = CueEnv(passenger, journey, seed=5)
    policy.reset(journey.n_trials, 5)
    explore = RandomPolicy()
    explore.reset(journey.n_trials, 5)
    while not env.done:
        ctx = env.context()
        result = env.step(explore.suggest(ctx))  # informative, varied cue intensities
        policy.observe(ctx, result)
    post = policy.posterior_mean()
    assert post["disruption"] == pytest.approx(0.3, abs=0.25)
    # The prior mean is 0.3. A learner that ignores the cue stays there, the ratings pull it up.
    assert post["efficacy"] > 0.35
    assert post["ess"] < policy.n_particles


@pytest.mark.parametrize("scenario, mean", [("base", 0.85), ("marginal", 1.5)])
def test_the_learner_starts_at_the_mean_disruption_of_the_scenario(monkeypatch, scenario, mean):
    """The scenarios draw the disruption uniformly from 0.2 to 1.5 and from 0.5 to 2.5."""
    pytest.importorskip("torch")
    from msbench.closedloop import experiment

    made, make_policy = [], experiment.make_policy

    def keep(*args):
        made.append(make_policy(*args))
        return made[-1]

    monkeypatch.setattr(experiment, "make_policy", keep)
    experiment.run_experiment(scenario, 1, ("greybox", "greybox_plan", "risk_bounded"), workers=1)
    for policy in made:
        policy.reset(1, 0)
        assert policy.posterior_mean()["disruption"] == pytest.approx(mean)


@pytest.mark.parametrize("target", ["level", "increment"])
@pytest.mark.parametrize("stationary", [True, False])
def test_dbo_torch_policies_run_a_journey(stationary, target):
    """Integration with dbo-torch. Skipped without the ``closedloop`` extra."""
    pytest.importorskip("dbo_torch")
    from msbench.closedloop.policies import DBOPolicy

    policy = DBOPolicy(stationary=stationary, target=target)
    journey = Journey(amplitude=np.full(6, 1.5))
    _, results = run(policy, journey=journey)
    assert policy.name == ("bo_" if stationary else "dbo_") + target
    assert len(results) == journey.n_trials
    assert all(0.0 <= r.x <= 1.0 for r in results)
    assert all(0.0 < alpha <= 1.0 for alpha in policy.alphas)


def test_context_policies_stay_out_of_the_default_set():
    """The default set is the one behind results/closedloop."""
    from msbench.closedloop.experiment import OPTIONAL_POLICY_NAMES, POLICY_NAMES

    assert OPTIONAL_POLICY_NAMES == ("dbo_context", "bo_context", "risk_bounded")
    assert not set(OPTIONAL_POLICY_NAMES) & set(POLICY_NAMES)


def need_dbo_torch_with_context():
    """Skip without the ``closedloop`` extra and with a dbo-torch that has no
    context variables."""
    import inspect

    dbo_torch = pytest.importorskip("dbo_torch")
    if "context_bounds" not in inspect.signature(dbo_torch.DynamicBO).parameters:
        pytest.skip("this dbo-torch has no context variables (needs 0.3.0 or newer)")


@pytest.mark.parametrize("name", ["dbo_context", "bo_context"])
def test_dbo_torch_context_policy_runs_a_journey(name):
    """dbo-torch with the state and the road as context."""
    need_dbo_torch_with_context()
    from msbench.closedloop.experiment import make_policy

    policy = make_policy(name, (3.3, 0.8), 55.0, 650.0)
    journey = Journey(amplitude=np.linspace(0.8, 1.8, 6))
    _, results = run(policy, journey=journey)
    assert policy.name == name
    assert len(results) == journey.n_trials
    assert all(0.0 <= r.x <= 1.0 for r in results)
    assert all(0.0 < alpha <= 1.0 for alpha in policy.alphas)
    if name == "bo_context":
        assert set(policy.alphas) == {1.0}

    # The optimiser was told the last rating and the amplitude of every trial.
    contexts = [observation.context for observation in policy._opt.observations]
    assert [c[1] for c in contexts] == pytest.approx(journey.amplitude.tolist())
    assert contexts[0][0] == 0.0
    assert [c[0] for c in contexts[1:]] == [r.rating for r in results[:-1]]


def test_dbo_context_policy_is_independent_of_the_warning_filters():
    """The context policy carries the same pin as ``DBOPolicy``. Without it the
    suggestions of this journey changed from the sixth trial on under
    ``-W ignore``."""
    need_dbo_torch_with_context()
    import warnings

    from msbench.closedloop.policies import DBOContextPolicy

    journey = Journey(amplitude=np.full(10, 1.5))

    def intensities(action):
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            policy = DBOContextPolicy(stationary=True)
            _, results = run(policy, journey=journey, seed=4)
        return [r.x for r in results]

    assert intensities("ignore") == intensities("default")


def test_state_gp_policy_runs_a_journey():
    """Contextual GP on BoTorch. Skipped without the ``closedloop`` extra."""
    pytest.importorskip("botorch")
    from msbench.closedloop.policies import StateGPPolicy

    journey = Journey(amplitude=np.full(6, 1.5))
    _, results = run(StateGPPolicy(), journey=journey)
    assert len(results) == journey.n_trials
    assert all(0.0 <= r.x <= 1.0 for r in results)


def test_dbo_policy_is_independent_of_the_warning_filters():
    """BoTorch redraws poor restart points only if it can record its own warning.

    With ``-W ignore`` that redraw was switched off, and the suggestions of this
    journey changed from the seventh trial on. The policy pins the filter, so
    both ways of launching Python give the same journey.
    """
    pytest.importorskip("dbo_torch")
    import warnings

    from msbench.closedloop.policies import DBOPolicy

    journey = Journey(amplitude=np.full(10, 1.5))

    def intensities(action):
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            policy = DBOPolicy(stationary=True, target="increment")
            _, results = run(policy, journey=journey, seed=14)
        return [r.x for r in results]

    assert intensities("ignore") == intensities("default")


def test_run_info_names_the_optimiser_packages():
    from msbench.closedloop.experiment import run_info

    info = run_info(["base"], 2, ["none"], 0)
    assert info["passengers_per_scenario"] == 2
    assert "motion-sickness-benchmark" in info["packages"]


def test_a_run_without_an_optimiser_policy_writes_every_table(tmp_path):
    """Only the dbo-torch policies add the decay rate that ``alpha.csv`` summarises."""
    pytest.importorskip("torch")
    from msbench.closedloop.experiment import main

    main(["--n", "2", "--workers", "1", "--policies", "none", "half", "--out", str(tmp_path)])
    tables = {"journeys.csv", "summary.csv", "paired.csv", "alpha.csv", "identification.csv"}
    assert {p.name for p in tmp_path.iterdir()} == {*tables, "run_info.json"}


def test_the_record_of_a_run_is_written_before_the_secondary_tables(tmp_path, monkeypatch):
    """A failure in a secondary table must not lose the versions behind the journeys."""
    pytest.importorskip("torch")
    from msbench.closedloop import analysis
    from msbench.closedloop.experiment import main

    def fail(out, journeys):
        raise RuntimeError("no table")

    monkeypatch.setattr(analysis, "write_tables", fail)
    with pytest.raises(RuntimeError, match="no table"):
        main(["--n", "2", "--workers", "1", "--policies", "none", "--out", str(tmp_path)])
    assert {p.name for p in tmp_path.iterdir()} == {"journeys.csv", "summary.csv", "run_info.json"}


def test_experiment_reads_the_passengers_from_the_committed_table(monkeypatch):
    """A run needs no raw data, and its passengers do not depend on a new fit."""
    pytest.importorskip("torch")
    from msbench import population
    from msbench.closedloop.experiment import run_experiment

    def no_data(dataset):
        raise AssertionError(f"the run asked for the raw data of {dataset}")

    monkeypatch.setattr(population, "get_dataset", no_data)
    frame = run_experiment("base", 2, ("none",), workers=1)
    assert frame.passenger.tolist() == [0, 1]


def test_usable_fits_drop_values_at_a_search_bound():
    import pandas as pd

    from msbench.closedloop.experiment import usable_fits
    from msbench.population import individual_oman_entrant

    entrant = individual_oman_entrant()
    specs = {s.name: s for s in entrant.accumulator.param_specs()}
    # Geometric midpoints of the log-scaled bounds, ordered for the time constants.
    mid = {name: float(np.sqrt(np.prod(specs[name].bounds))) for name in entrant.fit}
    at_bounds = [{**mid, name: specs[name].bounds[k]} for name in entrant.fit for k in (0, 1)]
    equal = {**mid, "tau1": mid["tau2"]}
    rows = [mid, *at_bounds] + ([equal] if specs["tau1"].below == "tau2" else [])
    kept = usable_fits(pd.DataFrame(rows))
    assert len(kept) == 1
    assert kept.iloc[0].to_dict() == pytest.approx(mid)


def _ctx(amps, trial_s=120.0):
    return Context(0, len(amps), amps[0], 0.0, trial_s, tuple(amps))


def _risk_bounded(seed=0):
    policy = RiskBoundedPolicy(n_particles=200)
    policy.reset(12, seed)
    return policy


def test_risk_bounded_reads_planning_values():
    policy = RiskBoundedPolicy()
    assert (policy.s_crit, policy.epsilon, policy.preview_s) == (6, 0.05, 40)


def test_risk_bounded_off_without_provocation():
    policy = _risk_bounded()
    assert policy.suggest(_ctx([0.0] * 3)) == 0.0
    assert not policy.pause_task


def test_risk_bounded_full_and_pause_under_strong_provocation():
    policy = _risk_bounded()
    assert policy.suggest(_ctx([100.0] * 3)) == 1.0
    assert policy.pause_task


def test_risk_bounded_exceedance_falls_with_intensity():
    policy = _risk_bounded()
    # Particles with a negative efficacy (the prior allows it) get worse with the cue,
    # so monotonicity holds for the efficacious part of the prior only.
    policy._eff = np.abs(policy._eff)
    for amp in (0.5, 20.0, 40.0):
        policy.suggest(_ctx([amp] * 2))
    for f in policy.forecasts:
        assert np.all(np.diff(f["exceed"]) <= 1e-12)
        assert f["q05"] <= f["mean"] <= f["q95"]


def test_risk_bounded_records_the_level_at_the_end_of_the_trial():
    """A learner that knows the passenger predicts every trial end. The maximum differs from it.

    The cue stays off on this road, so the efficacy, which the particles do not share, has no
    effect. The last trial is calm, and the level falls from its start on.
    """
    own = (np.log(PASSENGER.k1), 0.0)
    policy = RiskBoundedPolicy(tau1=50.0, tau2=600.0, prior_log_k1=own, n_particles=20)
    _, results = run(policy, journey=Journey(amplitude=np.array([1.5, 1.5, 1.5, 0.1])))
    level = [r.true_misc for r in results]
    assert [r.x for r in results] == [0.0] * 4
    for key in ("end_mean", "end_q05", "end_q95"):
        assert [f[key] for f in policy.forecasts] == pytest.approx(level)
    assert policy.forecasts[-1]["mean"] >= level[-2] > level[-1]


def test_weighted_quantiles_treat_both_tails_alike():
    values, equal = np.arange(5.0), np.full(5, 0.2)
    assert _weighted_quantiles(values, equal, (0.5,)) == pytest.approx([2.0])
    # The rank of a value is the weight below it plus half its own, 0.6 + 0.1 for the value 2.
    unequal = np.array([0.4, 0.2, 0.2, 0.2])
    assert _weighted_quantiles(values[:4], unequal, (0.7,)) == pytest.approx([2.0])
    low, high = _weighted_quantiles(values, equal, (0.2, 0.8))
    assert low + high == pytest.approx(values[0] + values[-1])


def test_risk_bounded_is_deterministic_and_registered():
    from msbench.closedloop.experiment import make_policy

    runs = []
    for _ in range(2):
        policy = make_policy("risk_bounded", (3.3, 0.8), 55.0, 650.0)
        _, results = run(policy, seed=5)
        runs.append([r.x for r in results])
    assert runs[0] == runs[1]
