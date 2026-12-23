"""Virtual passengers and the in-journey cue selection task.

A journey is a sequence of trials. In every trial the vehicle motion provokes
the passenger with a known amplitude, an optimiser chooses a cue intensity,
and the passenger reports a sickness rating and a disruption rating at the end
of the trial.

The task has the three properties that make in-vehicle optimisation different
from ordinary human-in-the-loop optimisation:

1. The sickness rating reads out an accumulating state. The same cue gives a
   different rating later in the journey.
2. Trying a poor cue raises that state for the rest of the journey. The
   evaluation spends the comfort it is meant to protect.
3. The drift of the objective is caused by the optimiser's own choices and by
   the road, not by the passage of time alone.

Sickness follows the Oman two-path dynamics with parameters estimated per
person from open data (``msbench.population.individual_oman_fits``). The cue
response is a modelling assumption, documented in ``Passenger``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from msmodels.accumulators import OmanPower


@dataclass(frozen=True)
class Passenger:
    """Parameters of one virtual passenger.

    Sickness dynamics: ``k1``, ``tau1``, ``tau2`` and ``p`` of
    ``msmodels.accumulators.OmanPower`` with a drive in m/s^2.

    Cue response: a cue of intensity ``x`` in [0, 1] multiplies the drive by
    ``1 - efficacy * g * x^shape``. ``efficacy`` is the fraction of the conflict
    removed at full intensity and can be negative for a person the cue makes
    worse. ``g = exp(-gating * rating / 10)`` weakens the cue as sickness
    builds up, which encodes the hypothesis that late intervention is less
    effective. ``gating = 0`` switches this off.

    Disruption: the cue costs ``disruption * x^2`` in rating-equivalent units,
    the passenger's own exchange rate between sickness and interference with
    the activity.
    """

    k1: float
    tau1: float
    tau2: float
    p: float = 0.4
    efficacy: float = 0.3
    shape: float = 1.0
    gating: float = 0.0
    disruption: float = 1.0
    rating_noise: float = 0.5
    disruption_noise: float = 0.3

    def remaining(self, x: float | np.ndarray, rating: float) -> float | np.ndarray:
        """Fraction of the drive that remains under cue intensity ``x``."""
        gate = np.exp(-self.gating * rating / 10.0)
        return 1.0 - self.efficacy * gate * np.power(x, self.shape)

    def disruption_cost(self, x: float | np.ndarray) -> float | np.ndarray:
        return self.disruption * np.square(x)

    def accumulator(self) -> OmanPower:
        return OmanPower(k1=self.k1, k2=1.0, tau1=self.tau1, tau2=self.tau2, p=self.p)


@dataclass(frozen=True)
class Journey:
    """Provocation per trial as an equivalent acceleration amplitude in m/s^2."""

    amplitude: np.ndarray
    trial_s: float = 120.0

    @property
    def n_trials(self) -> int:
        return int(self.amplitude.size)


def sample_journey(n_trials: int, rng: np.random.Generator, lo: float = 0.5, hi: float = 1.5):
    """Trial amplitudes with slow variation, as on a route that mixes road types."""
    steps = rng.normal(0.0, 0.25, size=n_trials).cumsum()
    centred = steps - np.linspace(steps[0], steps[-1], n_trials)
    amp = 0.5 * (lo + hi) + centred
    return Journey(amplitude=np.clip(amp, lo, hi))


def sample_passengers(
    fits,
    n: int,
    rng: np.random.Generator,
    efficacy_mean: float = 0.3,
    efficacy_sd: float = 0.2,
    gating: float = 0.0,
    disruption: tuple[float, float] = (0.2, 1.5),
) -> list[Passenger]:
    """Draw virtual passengers.

    Dynamics are resampled from the individual fits in ``fits`` (a table with
    columns k1, tau1, tau2, p) with 10 % log-normal jitter. Cue efficacy is
    normal and clipped to [-0.2, 0.8]. The default mean of 0.3 lies between the
    reduction of about 0.1 to 0.2 in the rate of symptom build-up in the open
    sled data and the reduction of about 0.4 reported for vibrotactile cues on
    the road. The shape exponent is uniform on [0.5, 1.5]. The disruption cost
    at full intensity is uniform on ``disruption``, in rating-equivalent units
    per trial.
    """
    out = []
    for _ in range(n):
        row = fits.iloc[int(rng.integers(len(fits)))]
        jitter = np.exp(rng.normal(0.0, 0.1, size=3))
        out.append(
            Passenger(
                k1=float(row.k1 * jitter[0]),
                tau1=float(row.tau1 * jitter[1]),
                tau2=float(row.tau2 * jitter[2]),
                p=float(row.p),
                efficacy=float(np.clip(rng.normal(efficacy_mean, efficacy_sd), -0.2, 0.8)),
                shape=float(rng.uniform(0.5, 1.5)),
                gating=gating,
                disruption=float(rng.uniform(*disruption)),
            )
        )
    return out


@dataclass(frozen=True)
class Context:
    """What the optimiser knows before it chooses the cue of a trial."""

    trial: int
    n_trials: int
    amplitude: float
    last_rating: float
    trial_s: float
    preview: tuple[float, ...] = ()
    """Provocation amplitudes of this and the following trials (route preview)."""


@dataclass(frozen=True)
class TrialResult:
    """Outcome of one trial. Fields prefixed ``true_`` are hidden from optimisers."""

    x: float
    rating: float
    disruption: float
    cost: float
    true_misc: float
    true_cost: float
    stopped: bool


@dataclass
class CueEnv:
    """One passenger on one journey.

    The observed cost of a trial is the reported rating plus the reported
    disruption. The true cost is the noise-free sickness level at the end of
    the trial plus the true disruption cost. The journey stops when the true
    level reaches ``stop_at``; the remaining trials are then charged at
    ``stop_at`` each. A trial close to ``stop_at`` can cost more than that,
    because its disruption is added, so a journey that stops can be cheaper
    than one that ends just below ``stop_at`` under a strong cue.
    """

    passenger: Passenger
    journey: Journey
    seed: int = 0
    stop_at: float = 7.0
    fs: float = 1.0
    _state: object = field(default=None, init=False, repr=False)
    _k: int = field(default=0, init=False, repr=False)
    _misc: float = field(default=0.0, init=False, repr=False)
    _last_rating: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        n = self.journey.n_trials
        # Common random numbers: the noise of trial k is the same for every policy.
        self._rating_noise = rng.normal(0.0, self.passenger.rating_noise, size=n)
        self._disruption_noise = rng.normal(0.0, self.passenger.disruption_noise, size=n)
        self._acc = self.passenger.accumulator()
        self.stopped = False

    @property
    def done(self) -> bool:
        return self.stopped or self._k >= self.journey.n_trials

    def context(self) -> Context:
        return Context(
            trial=self._k,
            n_trials=self.journey.n_trials,
            amplitude=float(self.journey.amplitude[self._k]),
            last_rating=self._last_rating,
            trial_s=self.journey.trial_s,
            preview=tuple(float(a) for a in self.journey.amplitude[self._k :]),
        )

    def simulate_trial(self, x: float, state: object, misc: float, k: int):
        """Noise-free sickness at the end of trial ``k`` under intensity ``x``."""
        amp = self.journey.amplitude[k] * self.passenger.remaining(x, misc)
        drive = np.full(round(self.journey.trial_s * self.fs), max(float(amp), 0.0))
        out, new_state = self._acc.run(drive, self.fs, state)
        return float(out[-1]), new_state

    def step(self, x: float) -> TrialResult:
        if self.done:
            raise RuntimeError("journey has ended")
        x = float(np.clip(x, 0.0, 1.0))
        k = self._k
        misc, self._state = self.simulate_trial(x, self._state, self._misc, k)
        self._misc = misc
        rating = float(np.clip(np.rint(misc + self._rating_noise[k]), 0.0, 10.0))
        true_disruption = float(self.passenger.disruption_cost(x))
        disruption = max(true_disruption + float(self._disruption_noise[k]), 0.0)
        self._last_rating = rating
        self._k += 1
        self.stopped = misc >= self.stop_at
        return TrialResult(
            x=x,
            rating=rating,
            disruption=disruption,
            cost=rating + disruption,
            true_misc=misc,
            true_cost=misc + true_disruption,
            stopped=self.stopped,
        )

    def rollout(self, xs: np.ndarray) -> tuple[float, np.ndarray]:
        """Noise-free total cost and sickness trace of a fixed intensity sequence."""
        state, misc, total = None, 0.0, 0.0
        trace = np.empty(self.journey.n_trials)
        for k in range(self.journey.n_trials):
            misc, state = self.simulate_trial(float(xs[k]), state, misc, k)
            trace[k] = misc
            total += misc + float(self.passenger.disruption_cost(float(xs[k])))
            if misc >= self.stop_at:
                trace[k + 1 :] = self.stop_at
                total += self.stop_at * (self.journey.n_trials - k - 1)
                break
        return total, trace
