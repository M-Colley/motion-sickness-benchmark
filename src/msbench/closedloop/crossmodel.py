"""Cross-model test of personal cue choice at the budget of an on-road study.

Question: within one cue-free calibration journey and a few learning
journeys, can a mechanistic learner identify which of two cue families helps a
passenger, when the passenger follows a different sickness model than the one
the learner assumes? And how much does a learned cue choice gain over the
population's best cue, compared with personal timing and dose of one cue?

Virtual passengers
    Sickness follows one of four generators: the Oman two-path model with
    individual fits (the learner's own structure), Oman's model with a Hill
    nonlinearity, the Hill and second-order lag accumulation of the subjective
    vertical conflict models (Bos and Bles 1998, Kamiji et al. 2007), and a
    first-order leaky dose. Every non-Oman passenger is scaled so that its
    cue-free rating at the end of a reference journey equals that of an
    individually fitted Oman passenger, so the generators share the severity
    distribution of the open data and differ in their time course.

    Two cue families A and B multiply the drive by ``1 - e_f * x**shape``. The
    efficacy is ``e_f = mu_f + s + v_f``: a population mean (A is the
    population's better family), a person effect shared by both families
    (sd 0.15) and a person-by-cue effect ``v_f`` with sd ``sigma_pc``. The
    disruption cost ``d * x**2`` is the same for both families, so only the
    efficacy can make a personal choice pay. Policies plan with the population
    mean of ``d``, because the road protocol collects no per-trial disruption
    rating. A day effect multiplies each journey's sickness by
    ``exp(N(0, sigma_day))``.

Learner
    Weighted parameter samples of the Oman model (``Belief``). Its ``log k1`` is
    a constant level of the person plus an independent deviation of the day,
    which stands for the day effect. Every controller starts from this model,
    so the controllers differ in the journeys that they have seen.

Policies on the evaluation journeys (same routes, day effects and noise)
    ``population``  family A at the population-optimal constant intensity.
    ``pop_controller``  family A at the population efficacy; the intensity of
        each trial is planned from the susceptibility of the passenger, which
        starts at the population prior and is tracked online from the ratings.
    ``personal_dose``  as pop_controller, with the level of the person learned
        in the calibration journey and the learning journeys.
    ``learned_choice``  as personal_dose, with the family and efficacy that the
        learner estimated in the learning journeys (frozen).
    ``oracle_choice``  as learned_choice, with the true better family and its
        true efficacy: the most that cue choice can add.

Run ``python -m msbench.closedloop.crossmodel --help``. Costs are noise-free
sickness levels at the end of each trial plus the disruption cost, in rating
points per trial; a positive gain is a lower cost.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from msmodels.accumulators import HillLag2, LeakyDose, OmanHill, OmanPower
from scipy.stats import norm

from ..population import usable_fit_table
from .environment import sample_journey
from .twopath import trial_map

FS = 1.0
TRIAL_S = 120.0
N_T = int(TRIAL_S * FS)
GRID = np.linspace(0.0, 1.0, 11)
LATER = np.linspace(0.0, 1.0, 6)  # levels for the rest of the planning horizon
STOP = 7.0
REF_AMP, REF_TRIALS = 1.2, 20
AMPLITUDE = (0.8, 2.0)
MU_E = (0.30, 0.24)
SD_PERSON_E = 0.15
GENERATORS = ("oman", "oman_hill", "svc_hill_lag2", "leaky_dose")
ROUTES = ("default", "mixed", "planned")
PLANNED_ROUTES = Path(__file__).resolve().parents[3] / "results" / "routes"


# ---------------------------------------------------------------- virtual passengers
@dataclass(frozen=True)
class Truth:
    generator: str
    acc: object
    scale: float
    eff: tuple[float, float]
    shape: float
    disruption: float

    def trial(self, f: int, x: float, amp: float, state, day: float):
        drive = np.full(N_T, max(amp * (1.0 - self.eff[f] * x**self.shape), 0.0))
        out, state = self.acc.run(drive, FS, state)
        return day * self.scale * float(out[-1]), state


def _generator(name: str, fit: pd.Series, rng: np.random.Generator):
    jit = lambda: float(np.exp(rng.normal(0.0, 0.2)))  # noqa: E731
    if name == "oman":
        return OmanPower(
            k1=float(fit.k1), tau1=float(fit.tau1), tau2=float(fit.tau2), p=float(fit.p)
        )
    if name == "oman_hill":
        return OmanHill(beta1=23.9 * jit(), beta2=277.0 * jit())
    if name == "svc_hill_lag2":
        return HillLag2(tau=720.0 * jit())
    if name == "leaky_dose":
        return LeakyDose(tau=600.0 * jit())
    raise ValueError(name)


def _reference_level(acc) -> float:
    """Output of an accumulator at the end of the cue-free reference journey."""
    return float(acc.run(np.full(REF_TRIALS * N_T, REF_AMP), FS)[0][-1])


def sample_truth(name: str, fit: pd.Series, sigma_pc: float, rng: np.random.Generator) -> Truth:
    acc = _generator(name, fit, rng)
    if name == "oman":
        scale = 1.0
    else:
        oman = OmanPower(
            k1=float(fit.k1), tau1=float(fit.tau1), tau2=float(fit.tau2), p=float(fit.p)
        )
        scale = float(np.clip(_reference_level(oman), 0.5, 9.0)) / _reference_level(acc)
    s = rng.normal(0.0, SD_PERSON_E)
    eff = tuple(float(np.clip(m + s + rng.normal(0.0, sigma_pc), -0.2, 0.8)) for m in MU_E)
    return Truth(name, acc, scale, eff, float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.2, 1.5)))


@dataclass(frozen=True)
class Day:
    """One journey: route, day effect and reporting noise, shared by all policies."""

    amp: np.ndarray
    day: float
    rating_noise: np.ndarray
    dis_noise: np.ndarray


def mixed_route(n_trials: int, rng: np.random.Generator) -> np.ndarray:
    """Calm stretches (0.1 to 0.3 m/s^2) alternating with provoking ones (1.2 to 2.0 m/s^2).

    Blocks last 2 to 5 trials (4 to 10 min), and the first block is calm or provoking at random.
    """
    amp, calm = [], bool(rng.integers(2))
    while len(amp) < n_trials:
        lo, hi = (0.1, 0.3) if calm else (1.2, 2.0)
        amp += list(rng.uniform(lo, hi, int(rng.integers(2, 6))))
        calm = not calm
    return np.asarray(amp[:n_trials])


@lru_cache(maxsize=1)
def planned_amplitudes(folder: Path = PLANNED_ROUTES) -> dict[str, np.ndarray]:
    """Amplitude per trial of every route that ``msbench routes build`` planned."""
    from ..routes import load_route, trial_amplitudes

    files = sorted(folder.glob("*/*.csv"))
    if not files:
        raise FileNotFoundError(f"no planned routes in {folder}; run `msbench routes build`")
    return {p.stem: trial_amplitudes(load_route(p), TRIAL_S, amplitude=True) for p in files}


def planned_route(n_trials: int, rng: np.random.Generator) -> np.ndarray:
    """One planned route, drawn at random and driven again from its start until the journey ends."""
    routes = planned_amplitudes()
    return np.resize(routes[list(routes)[int(rng.integers(len(routes)))]], n_trials)


def sample_day(
    rng: np.random.Generator, n_trials: int, sigma_day: float, route: str = "default"
) -> Day:
    """One journey on a route of ``ROUTES``.

    ``default`` has slow variation without calm stretches, ``mixed`` alternates calm and
    provoking stretches, and ``planned`` draws one of the planned real routes.
    """
    if route == "mixed":
        amp = mixed_route(n_trials, rng)
    elif route == "planned":
        amp = planned_route(n_trials, rng)
    elif route == "default":
        amp = sample_journey(n_trials, rng, *AMPLITUDE).amplitude
    else:
        raise ValueError(f"route must be one of {ROUTES}")
    return Day(amp, float(np.exp(rng.normal(0.0, sigma_day))), rng.normal(0.0, 0.5, n_trials),
               rng.normal(0.0, 0.3, n_trials))  # fmt: skip


def run_journey(truth: Truth, day: Day, policy) -> float:
    """Total noise-free cost of one journey under ``policy``."""
    state, total, n = None, 0.0, day.amp.size
    for k in range(n):
        f, x = policy.suggest(k, day.amp[k:])
        misc, state = truth.trial(f, x, float(day.amp[k]), state, day.day)
        dis = truth.disruption * x**2
        if misc >= STOP:
            return total + STOP + dis + STOP * (n - k - 1)
        total += misc + dis
        rating = float(np.clip(np.rint(misc + day.rating_noise[k]), 0.0, 10.0))
        policy.observe(f, x, float(day.amp[k]), rating, max(dis + float(day.dis_noise[k]), 0.0))
    return total


# ---------------------------------------------------------------- learner and controllers
class Belief:
    """Particles over the log k1 of a person and of the day, and the efficacy of both families.

    The internal model is the Oman two-path structure with population time
    constants and linear cue response, so it is misspecified for every
    generator except in the k1 dimension of ``oman``.

    On the day of a journey, ``log k1`` is the level of the person plus an
    independent deviation of that day. The level carries over to the next
    journey, and every day gets a new deviation. ``sigma_day`` is the SD of the
    day effect on log MISC, as in ``sample_day``. MISC grows with ``k1 ** p``,
    so the deviation has the SD ``sigma_day / p`` in log k1.
    """

    now, later = GRID, LATER
    """Intensities that a plan may set for the coming trial and for the rest of the horizon."""

    def __init__(self, rng, n, prior_log_k1, tau1, tau2, p=0.4, sd_pc_prior=0.15, rating_sd=0.8,
                 scale_e=1.0, d_prior=0.85, learn_disruption=False, *, sigma_day):  # fmt: skip
        self.learn_disruption = learn_disruption
        self.rng, self.n, self.p, self.rating_sd = rng, n, p, rating_sd
        self.sigma_day = sigma_day
        self.person = rng.normal(*prior_log_k1, n)
        var = SD_PERSON_E**2
        cov = np.array([[var + sd_pc_prior**2, var], [var, var + sd_pc_prior**2]])
        self.e = rng.multivariate_normal(scale_e * np.asarray(MU_E), scale_e**2 * cov, n)
        self.logw = np.zeros(n)
        self.map = trial_map(tau2, tau1, FS, N_T)
        self.d_num, self.d_den = d_prior * 0.25, 0.25
        self._start_day()

    def copy(self) -> Belief:
        b = object.__new__(Belief)
        b.__dict__ = {
            k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()
        }
        return b

    def reset_state(self) -> None:
        self.zs = np.zeros((self.n, 2))
        self.zf = np.zeros((self.n, 2))

    @property
    def w(self) -> np.ndarray:
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def _start_day(self) -> None:
        """Draw the deviation of the day around the level of the person, and reset the state."""
        self.logk1 = self.person + self.rng.normal(0.0, self.sigma_day / self.p, self.n)
        self.reset_state()

    def new_journey(self) -> None:
        """Resample, keep the level of the person, and start a new day."""
        u = (self.rng.uniform() + np.arange(self.n)) / self.n
        idx = np.minimum(np.searchsorted(np.cumsum(self.w), u), self.n - 1)
        # The jitter keeps the copies of a resampled particle distinct.
        self.person = self.person[idx] + self.rng.normal(0.0, 0.05, self.n)
        self._start_day()
        self.e = self.e[idx] + self.rng.normal(0.0, 0.01, self.e[idx].shape)
        self.logw = np.zeros(self.n)

    def _trial(self, drive, zs, zf, k1):
        """Predicted MISC at the end of one trial of constant drive, and the new states."""
        u_s, u_f, zs, zf = self.map.advance(zs, zf, drive)
        return np.maximum(u_s + k1 * u_f, 0.0) ** self.p, zs, zf

    def observe(self, f, x, amp, rating, dis_rating) -> None:
        drive = amp * np.maximum(1.0 - self.e[:, f] * x, 0.0)
        m, self.zs, self.zf = self._trial(drive, self.zs, self.zf, np.exp(self.logk1))
        # Ratings are clipped to the scale, so 0 and 10 collect the whole tail beyond them.
        hi = norm.cdf((rating + 0.5 - m) / self.rating_sd) if rating < 10 else 1.0
        lo = norm.cdf((rating - 0.5 - m) / self.rating_sd) if rating > 0 else 0.0
        self.logw += np.log(np.maximum(hi - lo, 1e-12))
        # The road protocol collects no per-trial disruption rating, so the disruption
        # weight stays at its population value (d_prior) unless learn_disruption is set.
        if self.learn_disruption:
            self.d_num += x**2 * dis_rating
            self.d_den += x**4

    def plan(self, preview, families, eff=None, n_draws=1, horizon=5) -> tuple[int, float]:
        """Intensity for the coming trial, planned jointly with one intensity for the rest.

        Candidate plans set the coming trial to any of 11 levels and the remaining trials of
        the horizon to any of 6 levels, so the plan can be off on a calm stretch and on before
        a provoking one (route preview). The first intensity of the cheapest plan is applied.
        """
        amps = np.asarray(preview[:horizon], dtype=float)
        d_hat = self.d_num / self.d_den
        x_now, x_rest = np.meshgrid(self.now, self.later, indexing="ij")
        x_now, x_rest = x_now.ravel(), x_rest.ravel()
        best, best_cost = (families[0], 0.0), np.inf
        draws = self.rng.choice(self.n, size=n_draws, p=self.w)
        k1 = np.exp(self.logk1[draws])[:, None]
        for f in families:
            e = self.e[draws, f][:, None] if eff is None else eff
            zs, zf = self.zs[draws][:, None, :], self.zf[draws][:, None, :]
            cost = d_hat * (np.square(x_now) + (amps.size - 1) * np.square(x_rest))
            for t, amp in enumerate(amps):
                drive = np.broadcast_to(
                    amp * np.maximum(1.0 - e * (x_rest if t else x_now), 0.0),
                    (n_draws, x_now.size),
                )
                misc, zs, zf = self._trial(drive, zs, zf, k1)
                cost = cost + misc.mean(axis=0)
            i = int(np.argmin(cost))
            if cost[i] < best_cost:
                best, best_cost = (f, float(x_now[i])), float(cost[i])
        return best


class Learner:
    """Thompson sampling over both families and the intensity."""

    def __init__(self, belief: Belief):
        self.b = belief

    def suggest(self, k, preview):
        return self.b.plan(preview, (0, 1), n_draws=1)

    def observe(self, *args):
        self.b.observe(*args)


class Controller:
    """Forecast-driven intensity for one family at a frozen efficacy."""

    def __init__(self, belief: Belief, family: int, eff: float, n_draws: int = 8):
        self.b, self.f, self.eff, self.n_draws = belief, family, eff, n_draws
        self.b.e[:, family] = eff

    def suggest(self, k, preview):
        return self.b.plan(preview, (self.f,), eff=self.eff, n_draws=self.n_draws)

    def observe(self, *args):
        self.b.observe(*args)


class Constant:
    def __init__(self, family: int, x: float):
        self.fx = (family, x)

    def suggest(self, k, preview):
        return self.fx

    def observe(self, *args):
        pass


# ---------------------------------------------------------------- one passenger
def simulate(args) -> dict:
    (seed, generator, sigma_pc, sigma_day, fit, prior, tau1, tau2, x_pop, r, n_trials, n_learn,
     n_particles, route) = args  # fmt: skip
    rng = np.random.default_rng(seed)
    truth = sample_truth(generator, fit, sigma_pc, rng)
    calib = sample_day(rng, n_trials, sigma_day, route)
    learn = [sample_day(rng, n_trials, sigma_day, route) for _ in range(n_learn)]
    evals = [sample_day(rng, n_trials, sigma_day, route) for _ in range(2)]

    belief = Belief(np.random.default_rng(seed + 1), n_particles, prior, tau1, tau2, scale_e=r,
                    sigma_day=sigma_day)  # fmt: skip
    run_journey(truth, calib, _Calibration(belief))
    after_calib = belief.copy()

    learner, p1 = after_calib.copy(), after_calib.copy()
    learn_cost, p1_learn_cost = [], []
    for day in learn:
        learner.new_journey()
        learn_cost.append(run_journey(truth, day, Learner(learner)))
        p1.new_journey()
        p1_learn_cost.append(run_journey(truth, day, Controller(p1, 0, r * MU_E[0])))

    w = learner.w
    e_hat = (w[:, None] * learner.e).sum(axis=0)
    f_hat = int(np.argmax(e_hat))
    f_true = int(np.argmax(truth.eff))

    names = ("none", "population", "pop_controller", "personal_dose", "learned_a", "learned_choice",
             "oracle_a", "oracle_choice")  # fmt: skip
    costs = {k: [] for k in names}
    for day in evals:
        costs["none"].append(run_journey(truth, day, Constant(0, 0.0)))
        costs["population"].append(run_journey(truth, day, Constant(0, x_pop)))
        for name, base, fam, eff in (
            ("pop_controller", None, 0, r * MU_E[0]),
            ("personal_dose", p1, 0, r * MU_E[0]),
            ("learned_a", learner, 0, float(e_hat[0])),
            ("learned_choice", learner, f_hat, float(e_hat[f_hat])),
            ("oracle_a", learner, 0, r * truth.eff[0]),
            ("oracle_choice", learner, f_true, r * truth.eff[f_true]),
        ):
            if base is None:  # starts every journey from the population prior
                b = Belief(np.random.default_rng(seed + 2), n_particles, prior, tau1, tau2,
                           scale_e=r, sigma_day=sigma_day)  # fmt: skip
            else:
                b = base.copy()
                b.new_journey()
            costs[name].append(run_journey(truth, day, Controller(b, fam, eff)))

    row = {
        "seed": seed,
        "generator": generator,
        "sigma_pc": sigma_pc,
        "sigma_day": sigma_day,
        "eff_a": truth.eff[0],
        "eff_b": truth.eff[1],
        "eff_a_hat": float(e_hat[0]),
        "eff_b_hat": float(e_hat[1]),
        "family_true": f_true,
        "family_hat": f_hat,
        "cue_free_misc_ref": truth.scale * _reference_level(truth.acc),
    }
    for k, v in costs.items():
        row[f"cost_{k}"] = float(np.mean(v)) / n_trials
    row["learn_cost"] = float(np.mean(learn_cost)) / n_trials
    row["personal_dose_learn_cost"] = float(np.mean(p1_learn_cost)) / n_trials
    return row


class _Calibration:
    """Cue-free journey that only updates the belief."""

    def __init__(self, belief: Belief):
        self.b = belief

    def suggest(self, k, preview):
        return (0, 0.0)

    def observe(self, *args):
        self.b.observe(*args)


# ---------------------------------------------------------------- population policy
def population_intensity(
    generator, sigma_pc, sigma_day, fits, n_trials, route="default", n=150, seed=99
) -> float:
    """Constant intensity of family A with the lowest mean true cost in the population."""
    rng = np.random.default_rng(seed)
    totals = np.zeros(GRID.size)
    for _ in range(n):
        truth = sample_truth(generator, fits.iloc[int(rng.integers(len(fits)))], sigma_pc, rng)
        day = sample_day(rng, n_trials, sigma_day, route)
        for i, x in enumerate(GRID):
            totals[i] += run_journey(truth, day, Constant(0, float(x)))
    return float(GRID[int(np.argmin(totals))])


SCALES = (0.5, 1.0, 1.5, 2.0, 3.0)


def calibrate_cell(args) -> tuple[float, float]:
    """Population-optimal constant intensity, and the efficacy scale of the internal model.

    The scale stands for fitting the controller's efficacy prior to population
    data (WP2): it is the value that gives the population controller the lowest
    mean cost on a separate sample of passengers.
    """
    generator, sigma_pc, sigma_day, fits, prior, tau1, tau2, n_trials, route = args
    x_pop = population_intensity(generator, sigma_pc, sigma_day, fits, n_trials, route)
    rng = np.random.default_rng(98)
    sample = [(sample_truth(generator, fits.iloc[int(rng.integers(len(fits)))], sigma_pc, rng),
               sample_day(rng, n_trials, sigma_day, route)) for _ in range(60)]  # fmt: skip
    totals = []
    for r in SCALES:
        total = 0.0
        for i, (truth, day) in enumerate(sample):
            b = Belief(np.random.default_rng(i), 200, prior, tau1, tau2, scale_e=r,
                       sigma_day=sigma_day)  # fmt: skip
            total += run_journey(truth, day, Controller(b, 0, r * MU_E[0], n_draws=4))
        totals.append(total)
    return x_pop, SCALES[int(np.argmin(totals))]


# ---------------------------------------------------------------- summary
def _mean_ci(v: np.ndarray) -> tuple[float, float, float]:
    v = v[np.isfinite(v)]
    m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))
    return m, m - 1.96 * se, m + 1.96 * se


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (gen, spc, sday), g in frame.groupby(["generator", "sigma_pc", "sigma_day"]):
        diff_true = (g.eff_a - g.eff_b).to_numpy()
        diff_hat = (g.eff_a_hat - g.eff_b_hat).to_numpy()
        clear = np.abs(diff_true) > 0.05
        out = {"generator": gen, "sigma_pc": spc, "sigma_day": sday, "n": len(g)}
        out["share_b_better"] = float((g.family_true == 1).mean())
        out["accuracy_family"] = float((g.family_hat == g.family_true).mean())
        out["accuracy_family_clear"] = (
            float((g.family_hat == g.family_true)[clear].mean()) if clear.any() else np.nan
        )
        # Without person-by-cue variation the true difference is constant up to rounding,
        # so a correlation would only measure floating-point noise.
        out["r_efficacy_difference"] = (
            float(np.corrcoef(diff_true, diff_hat)[0, 1])
            if spc > 0 and diff_true.std() > 0
            else np.nan
        )
        gains = {
            "gain_population_vs_none": g.cost_none - g.cost_population,
            "gain_controller_vs_population": g.cost_population - g.cost_pop_controller,
            "gain_calibration_journey": g.cost_pop_controller - g.cost_personal_dose,
            "gain_choice_learned": g.cost_learned_a - g.cost_learned_choice,
            "gain_choice_oracle": g.cost_oracle_a - g.cost_oracle_choice,
            "gain_learned_vs_population": g.cost_population - g.cost_learned_choice,
            "learning_loss_vs_dose": g.learn_cost - g.personal_dose_learn_cost,
        }
        for k, v in gains.items():
            m, lo, hi = _mean_ci(v.to_numpy())
            out[k], out[k + "_lo"], out[k + "_hi"] = m, lo, hi
        rows.append(out)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def run_environment() -> dict:
    """Python and package versions recorded in run_info.json."""
    return {
        "python": platform.python_version(),
        "packages": {
            p: metadata.version(p) for p in ("motion-sickness-models", "numpy", "scipy", "pandas")
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--generators", nargs="+", default=list(GENERATORS))
    ap.add_argument("--sigma-pc", nargs="+", type=float, default=[0.0, 0.1, 0.2])
    ap.add_argument("--sigma-day", nargs="+", type=float, default=[0.3])
    ap.add_argument("--n", type=int, default=100, help="virtual passengers per cell")
    ap.add_argument("--trials", type=int, default=20, help="trials of 2 min per journey")
    ap.add_argument("--learn-journeys", type=int, default=3)
    ap.add_argument("--particles", type=int, default=400)
    ap.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    ap.add_argument("--out", type=Path, default=Path("results/crossmodel"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--route", choices=ROUTES, default="default")
    a = ap.parse_args(argv)

    t0 = time.time()
    fits = usable_fit_table()
    log_k1 = np.log(fits.k1.to_numpy())
    prior = (float(log_k1.mean()), float(log_k1.std(ddof=1)))
    tau1, tau2 = float(fits.tau1.median()), float(fits.tau2.median())
    rng = np.random.default_rng(a.seed)
    cells = [(gen, spc, sday) for gen in a.generators for spc in a.sigma_pc for sday in a.sigma_day]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        calib = list(
            pool.map(
                calibrate_cell, [(*c, fits, prior, tau1, tau2, a.trials, a.route) for c in cells]
            )
        )
        jobs, x_pops = [], {}
        for ci, ((gen, spc, sday), (x_pop, r)) in enumerate(zip(cells, calib, strict=True)):
            x_pops[f"{gen}/{spc}/{sday}"] = {
                "population_intensity": round(x_pop, 3),
                "efficacy_scale": round(r, 3),
            }
            for i in range(a.n):
                fit = fits.iloc[int(rng.integers(len(fits)))]
                seed = a.seed * 1_000_000 + ci * 1_000 + i
                jobs.append((seed, gen, spc, sday, fit, prior, tau1, tau2, x_pop, r, a.trials,
                             a.learn_journeys, a.particles, a.route))  # fmt: skip
        rows = list(pool.map(simulate, jobs, chunksize=4))
    frame = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(a.out / "passengers.csv", index=False, float_format="%.6g")
    summary = summarise(frame)
    summary.to_csv(a.out / "summary.csv", index=False, float_format="%.4g")
    info = {
        "args": {k: (v.as_posix() if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "cells": x_pops,
        "efficacy_means": MU_E,
        "sd_person_efficacy": SD_PERSON_E,
        **run_environment(),
        "minutes": round((time.time() - t0) / 60.0, 1),
    }
    (a.out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
