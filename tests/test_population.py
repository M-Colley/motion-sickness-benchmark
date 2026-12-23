"""Day-to-day variation and person-by-cue variance from the sled study."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from msbench import population


def cue_effects(sd_day: float, sd_session: float, sd_person_by_cue: float, n: int = 4000):
    """Log-normal rates in the design of the study.

    Each modality has its own day, and its control and cue session share the effect of that day.
    """
    rng = np.random.default_rng(0)
    person = rng.normal(-1.0, 0.5, n)
    rows = []
    for modality in ("audio", "vibrotactile"):
        day = rng.normal(0.0, sd_day, n)
        effect = -0.1 + rng.normal(0.0, sd_person_by_cue, n)
        control, cue = person + day + rng.normal(0.0, sd_session, (2, n))
        rows.append(
            pd.DataFrame(
                {
                    "participant": np.arange(n),
                    "modality": modality,
                    "rate_control": np.exp(control),
                    "rate_cue": np.exp(cue + effect),
                }
            )
        )
    return pd.concat(rows)


@pytest.mark.parametrize("sd_person_by_cue", [0.0, 0.5])
def test_day_to_day_variation_recovers_the_variances(monkeypatch, sd_person_by_cue):
    monkeypatch.setattr(population, "cue_effects", lambda: cue_effects(0.3, 0.4, sd_person_by_cue))
    out = population.day_to_day_variation(n_boot=200).loc[0]
    # One session varies with its day and with its own noise: sqrt(0.3^2 + 0.4^2) = 0.5.
    assert out["sd_day"] == pytest.approx(0.5, abs=0.02)
    assert out["sd_person_by_cue"] == pytest.approx(sd_person_by_cue, abs=0.1)
    assert out["sd_person_by_cue"] <= out["sd_person_by_cue_p95"]


def test_zero_rates_leave_only_the_log_rates(monkeypatch):
    effects = cue_effects(0.3, 0.4, 0.0, n=50)
    effects.loc[(effects.participant == 0) & (effects.modality == "audio"), "rate_cue"] = 0.0
    monkeypatch.setattr(population, "cue_effects", lambda: effects)
    out = population.day_to_day_variation(n_boot=10).loc[0]
    assert (out["n_control_pairs"], out["n_effect_pairs"]) == (50, 49)


def test_spread_of_the_gain_does_not_follow_an_undetermined_fit():
    """A person who hardly gets sick fits with any small gain, so its value is arbitrary."""
    others = 3.1 + 0.6 * norm.ppf((np.arange(14) + 0.5) / 14)

    def spread(gain: float) -> float:
        k1 = [gain, *np.exp(others)]
        fits = pd.DataFrame({"k1": k1, "tau1": 60.0, "tau2": 600.0, "p": 0.4})
        return population.population_model(fits).log_k1[1]

    assert spread(0.02) == spread(0.3) == pytest.approx(0.6, rel=0.2)
