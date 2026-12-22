"""Individual parameters estimated from open data.

Two tables come out of this module. Both feed the virtual participants of the
closed-loop track, and both are derived from datasets that can be re-fetched,
so they are reproducible from the command line.

``individual_oman_fits``
    Oman two-path dynamics fitted to each ATDOMS participant separately. The
    medians are compared with the published medians of Irmak et al. (2022),
    who analysed the same recordings.
``cue_effects``
    Change in the rate of symptom build-up between an anticipatory cue and its
    control cue, per participant and cue modality, from the linear-sled study
    of Reuten et al. (2024).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import msmodels as ms
import numpy as np
import pandas as pd
from msmodels.accumulators import OmanPower
from scipy.stats import median_abs_deviation

from .dataset import get_dataset
from .entrants import Entrant, ModelSource
from .fitting import Design, fit_group

IRMAK2022_MEDIANS = {"k1": 70.8, "tau1": 66.2, "tau2": 502.4}
"""Group medians reported by Irmak et al. (2022) for an output exponent of 0.4."""


def individual_oman_entrant(p: float = 0.4) -> Entrant:
    """Oman dynamics with gain and both time constants free, as fitted by ``individual_oman_fits``.

    The drive is the acceleration amplitude in m/s^2, the slow-path gain is 1
    and the output exponent is fixed at ``p``, as in the source analysis.
    """
    return Entrant(
        "oman_individual",
        ModelSource(stage=ms.drives.AccelerationEnvelope(axes="xyz", tau=5.0), name="amplitude"),
        OmanPower(k1=70.8, k2=1.0, tau1=66.2, tau2=502.4, p=p),
        fit=("k1", "tau1", "tau2"),
        link="identity",
        fs=1.0,
    )


def individual_oman_fits(p: float = 0.4, n_starts: int = 6, seed: int = 0) -> pd.DataFrame:
    """Fit gain and both time constants of the Oman dynamics to each ATDOMS participant."""
    dataset = get_dataset("atdoms")
    entrant = individual_oman_entrant(p)
    rows = []
    for participant in dataset.participants():
        mine = [s for s in dataset.sessions if s.participant == participant]
        # A design simulates all of its sessions for every residual, so each person gets one.
        design = Design(entrant, mine)
        everything = np.ones(design.obs.size, bool)
        # Spread starts do not lower the training error of these fits, and the
        # closed-loop passengers are drawn from them, so they keep their starts.
        fit = fit_group(design, everything, n_starts=n_starts, seed=seed, n_spread=0)
        rows.append(
            {
                "participant": participant,
                **fit.theta,
                "p": p,
                "rmse": float(np.sqrt(fit.sse / fit.n)),
                "n_ratings": fit.n,
                **mine[0].covariates,
            }
        )
    return pd.DataFrame(rows)


def usable_fit_table() -> pd.DataFrame:
    """Individual Oman fits with every parameter away from its bounds.

    The committed table of ``msbench population`` is read when it exists, so the
    simulations need no download. Otherwise the fits are recomputed from the open data.
    """
    from .closedloop.experiment import usable_fits

    table = Path(__file__).resolve().parents[2] / "results/population/individual_oman_fits.csv"
    return usable_fits(pd.read_csv(table) if table.exists() else individual_oman_fits())


@dataclass(frozen=True)
class PopulationModel:
    """Oman parameters over persons: centre and SD of ``log k1``, medians of the others."""

    log_k1: tuple[float, float]
    tau1: float
    tau2: float
    p: float = 0.4


def population_model(fits: pd.DataFrame | None = None) -> PopulationModel:
    """Population values of the usable individual fits, which are the default for ``fits``.

    The centre and the SD of ``log k1`` come from the median and the median absolute deviation.
    The ratings of ATDOMS participant P_16 give only an upper limit of the gain: every value from
    the lower bound to 0.18 fits within 1 %. The ordinary SD would follow the arbitrary value at
    which this fit stops (1.3 to 1.95 for a gain from 0.3 to 0.02).
    """
    fits = usable_fit_table() if fits is None else fits
    log_k1 = np.log(fits.k1.to_numpy())
    return PopulationModel(
        (float(np.median(log_k1)), float(median_abs_deviation(log_k1, scale="normal"))),
        float(fits.tau1.median()),
        float(fits.tau2.median()),
        float(fits.p.median()),
    )


def misc_rate(t: np.ndarray, value: np.ndarray) -> float:
    """Rating at the end of the exposure divided by its duration in minutes."""
    moving = t > 0
    if not moving.any():
        return float("nan")
    return float(value[moving][-1] / (t[moving][-1] / 60.0))


def cue_effects() -> pd.DataFrame:
    """Per-participant effect of anticipatory cues on the rate of symptom build-up.

    ``remaining`` is the rate with the anticipatory cue divided by the rate
    with the control cue of the same modality. A value below 1 means the cue
    helped. Participants with a zero rate under the control cue are reported
    with ``remaining = NaN``.
    """
    sessions = get_dataset("reuten_cues").sessions
    rates = {
        (s.participant, s.condition["cue_modality"], s.condition["cue_timing"]): (
            misc_rate(s.ratings.t, s.ratings.value),
            s.condition["order"],
        )
        for s in sessions
    }
    rows = []
    for participant in sorted({k[0] for k in rates}):
        for modality in ("audio", "vibrotactile"):
            cue = rates.get((participant, modality, "anticipatory"))
            control = rates.get((participant, modality, "control"))
            if cue is None or control is None:
                continue
            remaining = cue[0] / control[0] if control[0] > 0 else float("nan")
            rows.append(
                {
                    "participant": participant,
                    "modality": modality,
                    "rate_cue": cue[0],
                    "rate_control": control[0],
                    "remaining": remaining,
                    "order_cue": cue[1],
                    "order_control": control[1],
                }
            )
    return pd.DataFrame(rows)


def day_to_day_variation(n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Variation of a person's build-up rate between days, from the sled study.

    Every participant had two control sessions on different days, one per cue
    modality. ``sd_day`` is the SD of the difference of their log rates divided by the
    square root of 2, and describes one session. ``rank_correlation`` compares the
    rates of the two sessions.

    ``sd_person_by_cue`` is the SD of the person-by-cue effect. Both sessions of a
    modality took place on the same day, so the effect of the day cancels in the cue
    effect of that modality, and ``sd_day`` overstates its noise. The estimate uses the
    difference between the modalities, that is between the days, under each condition.
    Its variance holds the same day and session noise with the anticipatory as with the
    control cue, and the anticipatory cue adds twice the person-by-cue variance. Half the
    difference of the two variances, truncated at zero, is the squared SD.
    ``sd_person_by_cue_p95`` is the 95th percentile of the estimate over bootstrap
    samples of participants. Participants with a zero rate in any session are left out
    of the log rates.
    """
    effects = cue_effects()
    control = effects.pivot(index="participant", columns="modality", values="rate_control")
    cue = effects.pivot(index="participant", columns="modality", values="rate_cue")
    log_control = np.log(control.where(control > 0))
    log_cue = np.log(cue.where(cue > 0))
    d_control = (log_control["audio"] - log_control["vibrotactile"]).dropna()
    d_cue = (log_cue["audio"] - log_cue["vibrotactile"]).dropna()

    def person_by_cue(cue_diff: np.ndarray, control_diff: np.ndarray) -> float:
        # Var(d_cue) = Var(d_control) + 2 sd_person_by_cue^2
        return max((np.var(cue_diff, ddof=1) - np.var(control_diff, ddof=1)) / 2.0, 0.0) ** 0.5

    rng = np.random.default_rng(seed)
    both = d_control.index.intersection(d_cue.index)
    a, b = d_cue.loc[both].to_numpy(), d_control.loc[both].to_numpy()
    index = rng.integers(0, both.size, size=(n_boot, both.size))
    boot = [person_by_cue(a[i], b[i]) for i in index]
    return pd.DataFrame(
        [
            {
                "n_control_pairs": int(d_control.size),
                "sd_log_ratio_control": float(d_control.std(ddof=1)),
                "sd_day": float(d_control.std(ddof=1) / np.sqrt(2.0)),
                "rank_correlation": float(
                    control["audio"].corr(control["vibrotactile"], method="spearman")
                ),
                "n_effect_pairs": int(both.size),
                "sd_person_by_cue": person_by_cue(a, b),
                "sd_person_by_cue_p95": float(np.quantile(boot, 0.95)),
            }
        ]
    )


def summarise_cue_effects(effects: pd.DataFrame) -> pd.DataFrame:
    """Distribution of the remaining fraction per modality."""
    rows = []
    for modality, g in effects.groupby("modality"):
        r = g["remaining"].dropna()
        log_r = np.log(r[r > 0])
        rows.append(
            {
                "modality": modality,
                "n": int(r.size),
                "median_remaining": float(r.median()),
                "q25": float(r.quantile(0.25)),
                "q75": float(r.quantile(0.75)),
                "share_worse": float((r > 1.0).mean()),
                "geometric_mean": float(np.exp(log_r.mean())),
                "sd_log": float(log_r.std(ddof=1)),
                "ratio_of_mean_rates": float(g["rate_cue"].mean() / g["rate_control"].mean()),
            }
        )
    return pd.DataFrame(rows)
