"""Precision of the H1 test of the forecast.

H1 is tested on the share of journeys with a symptom onset (first MISC of
``onset_misc`` or more) that the forecast warns of at least ``warning_min``
ahead. The cue-free journeys are the two WP1.3 journeys per participant and
the WP2.3 control journeys. With an onset probability ``p_onset`` per journey,
the expected number of onsets sets the half-width of the interval for the hit
rate. The table gives the normal approximation and the Wilson interval
(``statsmodels.stats.proportion.proportion_confint``), a design effect for the
two WP1.3 journeys of each participant, and exact Poisson intervals for the
false-alarm rate per journey (``statsmodels.stats.rates.confint_poisson``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.rates import confint_poisson

from .planning import Planning


def journeys(plan: Planning) -> dict[str, int]:
    """Cue-free journeys of WP1.3 and the WP2.3 control journeys."""
    wp13 = plan.wp13.n * plan.wp13.journeys
    held_out = plan.h1.heldout_journeys
    return {"wp13": wp13, "held_out": held_out, "pooled": wp13 + held_out}


def half_width_normal(p: float, n: float, alpha: float = 0.05) -> float:
    return float(stats.norm.ppf(1.0 - alpha / 2) * np.sqrt(p * (1.0 - p) / n))


def precision_table(plan: Planning) -> pd.DataFrame:
    """Half-widths of the 95 % interval of the hit rate for the pooled and held-out sets."""
    h = plan.h1
    j = journeys(plan)
    rows = []
    for label, n_journeys in (("pooled", j["pooled"]), ("held_out", j["held_out"])):
        onsets = n_journeys * h.p_onset
        for p in (h.p_onset, h.p_onset_alternative):
            lo, hi = proportion_confint(round(p * onsets), round(onsets), method="wilson")
            row = {
                "set": label,
                "journeys": n_journeys,
                "onsets": onsets,
                "hit_rate": p,
                "half_width_normal": half_width_normal(p, onsets),
                "wilson_lo": lo,
                "wilson_hi": hi,
                "half_width_wilson": (hi - lo) / 2.0,
                "icc": 0.0,
                "effective_onsets": onsets,
            }
            rows.append(row)
            if label != "pooled":
                continue
            # WP1.3 contributes two journeys per participant. With an intraclass
            # correlation of the hit indicator within participants, its onsets count
            # 1 / (1 + (m - 1) * icc) times, with m = journeys per participant.
            wp13_onsets = j["wp13"] * h.p_onset
            other = onsets - wp13_onsets
            for icc in h.icc:
                deff = 1.0 + (plan.wp13.journeys - 1) * icc
                eff = wp13_onsets / deff + other
                rows.append(
                    {
                        **row,
                        "icc": icc,
                        "effective_onsets": eff,
                        "half_width_normal": half_width_normal(p, eff),
                        "wilson_lo": np.nan,
                        "wilson_hi": np.nan,
                        "half_width_wilson": np.nan,
                    }
                )
    return pd.DataFrame(rows)


def false_alarm_table(plan: Planning) -> pd.DataFrame:
    """Exact Poisson 95 % intervals of the false-alarm rate per 30-min journey."""
    h = plan.h1
    j = journeys(plan)
    rows = []
    for label in ("pooled", "held_out"):
        n = j[label]
        for rate in h.false_alarm_rates:
            count = round(rate * n)
            lo, hi = confint_poisson(count, n, method="exact-c")
            rows.append(
                {
                    "set": label,
                    "journeys": n,
                    "rate_per_journey": rate,
                    "count": count,
                    "rate_lo": float(lo),
                    "rate_hi": float(hi),
                    "limit": h.max_false_alarms_per_30min,
                }
            )
    return pd.DataFrame(rows)


def key_values(plan: Planning) -> dict[str, float]:
    h = plan.h1
    j = journeys(plan)
    pooled = j["pooled"] * h.p_onset
    held = j["held_out"] * h.p_onset
    return {
        "onsets_pooled": pooled,
        "onsets_held_out": held,
        "half_width_pooled_p": half_width_normal(h.p_onset, pooled),
        "half_width_pooled_p_alt": half_width_normal(h.p_onset_alternative, pooled),
        "half_width_held_out_p": half_width_normal(h.p_onset, held),
        "half_width_held_out_p_alt": half_width_normal(h.p_onset_alternative, held),
    }
