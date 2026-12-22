"""Cue selection policies for the closed-loop track.

Every policy sees the same information: the trial index, the provocation
amplitude of the coming trials (route preview), the passenger's last rating,
and after each trial the reported rating and disruption.

``FixedPolicy``, ``RandomPolicy``
    Non-adaptive references.
``DBOPolicy``
    Black-box Bayesian optimisation with dbo-torch. ``stationary=True`` is
    ordinary BO, ``stationary=False`` adds the temporal decay kernel whose
    rate is fitted from the data. ``target`` selects what the optimiser is
    told: the cost level (rating plus disruption) or the cost increment (change
    in rating plus disruption).
``DBOContextPolicy``
    dbo-torch with the last rating and the provocation amplitude of the coming
    trial as context variables, told the cost increment. The kernel is
    ``k_u(u, u') * k_c(c, c') * alpha ** |t - t'|``, and the acquisition search
    holds the context at its current value. Needs dbo-torch 0.3.0 or newer
    (``DynamicBO(context_bounds=...)``). The experiment runs it by name only
    (``dbo_context``, and ``bo_context`` with ``alpha`` pinned to 1).
``StateGPPolicy``
    Gaussian process over cue intensity, last rating and provocation
    amplitude. The state enters as context, so the surrogate can represent a
    cue whose value depends on how sick the passenger already is.
``GreyBoxPolicy``
    Mechanistic learner. A weighted set of parameter samples of the sickness
    model is updated from each rating, and the cue is chosen by simulating
    the coming trials under one sampled parameter set (Thompson sampling).
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from msmodels import filters
from scipy import signal
from scipy.special import ndtr

from .environment import Context, TrialResult


class Policy(ABC):
    """Base class. ``reset`` is called once per journey."""

    name: str = "policy"

    def reset(self, n_trials: int, seed: int) -> None:  # noqa: B027
        """Prepare for a new journey."""

    @abstractmethod
    def suggest(self, ctx: Context) -> float: ...

    def observe(self, ctx: Context, result: TrialResult) -> None:  # noqa: B027
        """Receive the outcome of the trial that ``ctx`` described."""


@dataclass
class FixedPolicy(Policy):
    x: float = 0.0
    name: str = "fixed"

    def suggest(self, ctx: Context) -> float:
        return self.x


@dataclass
class RandomPolicy(Policy):
    name: str = "random"

    def reset(self, n_trials: int, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def suggest(self, ctx: Context) -> float:
        return float(self._rng.uniform())


def _target(kind: str, ctx: Context, result: TrialResult) -> float:
    if kind == "level":
        return result.cost
    if kind == "increment":
        return result.rating - ctx.last_rating + result.disruption
    raise ValueError("target must be 'level' or 'increment'")


@dataclass
class DBOPolicy(Policy):
    """dbo-torch optimiser on the one-dimensional cue intensity."""

    stationary: bool = False
    target: str = "level"
    num_seed_points: int = 3
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            kind = "bo" if self.stationary else "dbo"
            self.name = f"{kind}_{self.target}"
        self.alphas: list[float] = []

    def reset(self, n_trials: int, seed: int) -> None:
        from dbo_torch import DBOConfig, DynamicBO, as_stationary

        config = DBOConfig(num_seed_points=self.num_seed_points, seed=seed, num_restarts=8,
                           raw_samples=128)  # fmt: skip
        if self.stationary:
            config = as_stationary(config)
        self._opt = DynamicBO(bounds=[(0.0, 1.0)], config=config)
        self.alphas = []

    def suggest(self, ctx: Context) -> float:
        # BoTorch redraws poor restart points only if it can record its own
        # BadInitialCandidatesWarning. A launch with warnings ignored (-W ignore)
        # switches that redraw off and changes the journey, so the filter is pinned.
        from botorch.exceptions.warnings import BadInitialCandidatesWarning

        with warnings.catch_warnings():
            warnings.simplefilter("default", BadInitialCandidatesWarning)
            return float(self._opt.suggest()[0])

    def observe(self, ctx: Context, result: TrialResult) -> None:
        self._opt.observe([result.x], _target(self.target, ctx, result))
        alpha = getattr(self._opt, "alpha", None)
        if alpha is not None:
            self.alphas.append(float(alpha))


@dataclass
class DBOContextPolicy(Policy):
    """dbo-torch on the cue intensity, with state and provocation as context.

    The context is the passenger's last rating and the provocation amplitude
    of the coming trial, on the ranges that ``StateGPPolicy`` scales its
    features by. The target is the cost increment. ``stationary=True`` pins
    ``alpha = 1`` and keeps the context.
    """

    stationary: bool = False
    num_seed_points: int = 3
    context_bounds: tuple[tuple[float, float], ...] = ((0.0, 10.0), (0.0, 2.0))
    name: str = "dbo_context"

    def __post_init__(self) -> None:
        self.alphas: list[float] = []

    def reset(self, n_trials: int, seed: int) -> None:
        from dbo_torch import DBOConfig, DynamicBO, as_stationary

        config = DBOConfig(num_seed_points=self.num_seed_points, seed=seed, num_restarts=8,
                           raw_samples=128)  # fmt: skip
        if self.stationary:
            config = as_stationary(config)
        self._opt = DynamicBO(
            bounds=[(0.0, 1.0)], config=config, context_bounds=list(self.context_bounds)
        )
        self.alphas = []

    @staticmethod
    def _context(ctx: Context) -> list[float]:
        return [ctx.last_rating, ctx.amplitude]

    def suggest(self, ctx: Context) -> float:
        # Same pin as in DBOPolicy.suggest: the redraw of poor restart points
        # must not depend on the warning filters of the launch.
        from botorch.exceptions.warnings import BadInitialCandidatesWarning

        with warnings.catch_warnings():
            warnings.simplefilter("default", BadInitialCandidatesWarning)
            return float(self._opt.suggest(context=self._context(ctx))[0])

    def observe(self, ctx: Context, result: TrialResult) -> None:
        self._opt.observe([result.x], _target("increment", ctx, result), context=self._context(ctx))
        alpha = self._opt.alpha
        if alpha is not None:
            self.alphas.append(float(alpha))


@dataclass
class StateGPPolicy(Policy):
    """Contextual GP: cost increment as a function of cue, state and provocation."""

    beta: float = 1.0
    num_seed_points: int = 3
    grid: int = 41
    name: str = "state_gp"

    def reset(self, n_trials: int, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._X: list[list[float]] = []
        self._y: list[float] = []
        self._seed = seed

    def _features(self, x: float, ctx: Context) -> list[float]:
        return [x, ctx.last_rating / 10.0, ctx.amplitude / 2.0]

    def suggest(self, ctx: Context) -> float:
        if len(self._y) < self.num_seed_points:
            return float(self._rng.uniform())
        import torch
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from botorch.models.transforms import Standardize
        from gpytorch.mlls import ExactMarginalLogLikelihood

        torch.manual_seed(self._seed)
        X = torch.tensor(self._X, dtype=torch.float64)
        y = torch.tensor(self._y, dtype=torch.float64).unsqueeze(-1)
        model = SingleTaskGP(X, y, outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        xs = np.linspace(0.0, 1.0, self.grid)
        cand = torch.tensor([self._features(float(x), ctx) for x in xs], dtype=torch.float64)
        with torch.no_grad():
            post = model.posterior(cand)
            lcb = post.mean.squeeze(-1) - self.beta * post.variance.squeeze(-1).sqrt()
        return float(xs[int(torch.argmin(lcb))])

    def observe(self, ctx: Context, result: TrialResult) -> None:
        self._X.append(self._features(result.x, ctx))
        self._y.append(result.rating - ctx.last_rating + result.disruption)


def _lag2_sos(tau: float, fs: float) -> np.ndarray:
    pole = -1.0 / tau
    return filters.to_sos((np.array([]), np.array([pole, pole]), 1.0 / tau**2), fs)


@dataclass
class GreyBoxPolicy(Policy):
    """Mechanistic particle learner with Thompson sampling.

    The learner assumes the Oman two-path structure with both time constants
    fixed at population values, and learns three numbers per passenger: the
    gain ``k1``, the cue efficacy, and the disruption coefficient. The first
    two are represented by weighted samples from a prior. The true passenger
    has individual time constants, cue shape and possibly state gating, so the
    learner's model is deliberately simpler than the passenger it controls.

    ``prior_log_k1`` is the mean and standard deviation of ``log(k1)`` in the
    population. With ``transfer=False`` the standard deviation is tripled,
    which stands for a passenger population the system has no data on.

    ``prior_disruption`` is the mean of the disruption coefficient in the
    population, and ``prior_disruption_weight`` its weight in the least-squares
    estimate. A trial at intensity ``x`` adds the weight ``x ** 4``, so the
    default weight equals one trial at 0.71 or four trials at 0.5. After trials
    at low intensities the estimate stays near the prior.

    ``horizon`` is the number of coming trials that a decision looks ahead;
    ``None`` plans to the end of the journey. ``n_draws`` parameter samples
    are averaged per decision. During the first ``design_trials`` trials the
    cue alternates between full intensity and off, a designed contrast that
    excites the efficacy parameter before the learner starts to exploit.
    """

    tau1: float = 55.0
    tau2: float = 650.0
    p: float = 0.4
    prior_log_k1: tuple[float, float] = (3.3, 0.8)
    prior_disruption: float = 0.85
    prior_disruption_weight: float = 0.25
    transfer: bool = True
    n_particles: int = 400
    horizon: int | None = 5
    n_draws: int = 1
    design_trials: int = 0
    grid: int = 21
    rating_sd: float = 0.8
    fs: float = 1.0
    name: str = "greybox"

    def reset(self, n_trials: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self._rng = rng
        mu, sd = self.prior_log_k1
        sd = sd if self.transfer else 3.0 * sd
        n = self.n_particles
        self._k1 = np.exp(rng.normal(mu, sd, size=n))
        self._eff = rng.uniform(-0.2, 0.8, size=n)
        self._logw = np.zeros(n)
        self._sos_slow = _lag2_sos(self.tau2, self.fs)
        self._sos_fast = _lag2_sos(self.tau1, self.fs)
        self._zi_slow = np.zeros((self._sos_slow.shape[0], n, 2))
        self._zi_fast = np.zeros((self._sos_fast.shape[0], n, 2))
        self._d_den = self.prior_disruption_weight
        self._d_num = self.prior_disruption * self._d_den
        self.trace: list[dict[str, float]] = []

    @property
    def weights(self) -> np.ndarray:
        w = np.exp(self._logw - self._logw.max())
        return w / w.sum()

    def _advance(self, drive: np.ndarray, zi_slow: np.ndarray, zi_fast: np.ndarray):
        """Run slow and unit-gain fast paths for a batch of drive rows."""
        u_s, zf_slow = signal.sosfilt(self._sos_slow, drive, axis=-1, zi=zi_slow)
        u_f, zf_fast = signal.sosfilt(self._sos_fast, drive * u_s, axis=-1, zi=zi_fast)
        return u_s, u_f, zf_slow, zf_fast

    def suggest(self, ctx: Context) -> float:
        if ctx.trial < self.design_trials:
            return 1.0 if ctx.trial % 2 == 0 else 0.0
        xs = np.linspace(0.0, 1.0, self.grid)
        n_t = round(ctx.trial_s * self.fs)
        horizon = len(ctx.preview) if self.horizon is None else self.horizon
        amps = np.asarray(ctx.preview[:horizon], dtype=float)
        ends = np.arange(1, amps.size + 1) * n_t - 1
        d_hat = self._d_num / self._d_den
        cost = amps.size * d_hat * xs**2
        draws = self._rng.choice(self.n_particles, size=self.n_draws, p=self.weights)
        for j in draws:
            remaining = 1.0 - self._eff[j] * xs
            drive = np.repeat(np.outer(np.maximum(remaining, 0.0), amps), n_t, axis=1)
            zi_s = np.repeat(self._zi_slow[:, j : j + 1], self.grid, axis=1)
            zi_f = np.repeat(self._zi_fast[:, j : j + 1], self.grid, axis=1)
            u_s, u_f, _, _ = self._advance(drive, zi_s, zi_f)
            misc = np.maximum(u_s[:, ends] + self._k1[j] * u_f[:, ends], 0.0) ** self.p
            cost = cost + misc.sum(axis=1) / self.n_draws
        return float(xs[int(np.argmin(cost))])

    def observe(self, ctx: Context, result: TrialResult) -> None:
        n_t = round(ctx.trial_s * self.fs)
        amp = ctx.amplitude * np.maximum(1.0 - self._eff * result.x, 0.0)
        drive = np.repeat(amp[:, None], n_t, axis=1)
        u_s, u_f, self._zi_slow, self._zi_fast = self._advance(drive, self._zi_slow, self._zi_fast)
        misc = np.maximum(u_s[:, -1] + self._k1 * u_f[:, -1], 0.0) ** self.p
        # Likelihood of an integer rating under Gaussian reporting noise.
        hi = ndtr((result.rating + 0.5 - misc) / self.rating_sd)
        lo = ndtr((result.rating - 0.5 - misc) / self.rating_sd)
        if result.rating <= 0:
            lo = 0.0
        if result.rating >= 10:
            hi = 1.0
        self._logw += np.log(np.maximum(hi - lo, 1e-12))
        # Disruption coefficient by least squares on disruption = d * x^2.
        self._d_num += result.disruption * result.x**2
        self._d_den += result.x**4
        self.trace.append(self.posterior_mean())

    def posterior_mean(self) -> dict[str, float]:
        w = self.weights
        return {
            "k1": float(np.exp(np.sum(w * np.log(self._k1)))),
            "efficacy": float(np.sum(w * self._eff)),
            "disruption": float(self._d_num / self._d_den),
            "ess": float(1.0 / np.sum(w**2)),
        }


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs: tuple[float, ...]):
    """Quantiles at mid-point ranks. ``weights`` sum to one."""
    order = np.argsort(values)
    ranks = np.cumsum(weights[order]) - 0.5 * weights[order]
    return np.interp(qs, ranks, values[order])


@dataclass
class RiskBoundedPolicy(GreyBoxPolicy):
    """Chance-constrained cue (WP3.2 controller) on the particles of ``GreyBoxPolicy``.

    For each intensity in ``intensities`` the latent state of every particle is
    forecast over the preview horizon with the route preview in ``ctx``. The
    exceedance probability is the particle-weighted share whose maximum
    predicted MISC within the horizon exceeds ``s_crit``. The policy returns the
    smallest intensity whose probability is at most ``epsilon``. If none
    qualifies it returns 1.0 and sets ``pause_task``.

    ``s_crit``, ``epsilon`` and the horizon (``preview_s`` divided by the trial
    length, rounded up, at least one trial) default to ``[controller]`` in
    ``msbench/design/planning.toml``. ``forecasts`` holds one record per trial.
    Its ``mean``, ``q05`` and ``q95`` describe the maximum within the horizon,
    on which the decision rests. ``end_mean``, ``end_q05`` and ``end_q95``
    describe the level at the end of the horizon. The two differ in a calm trial
    after a provoking stretch, because its maximum lies near its start.
    """

    s_crit: float | None = None
    epsilon: float | None = None
    preview_s: float | None = None
    intensities: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    name: str = "risk_bounded"

    def __post_init__(self) -> None:
        from ..design.planning import load_planning

        c = load_planning().controller
        self.s_crit = c.s_crit_misc if self.s_crit is None else self.s_crit
        self.epsilon = c.epsilon if self.epsilon is None else self.epsilon
        self.preview_s = c.preview_s if self.preview_s is None else self.preview_s
        self.pause_task = False
        self.forecasts: list[dict] = []

    def reset(self, n_trials: int, seed: int) -> None:
        super().reset(n_trials, seed)
        self.pause_task = False
        self.forecasts = []

    def forecast(self, ctx: Context) -> np.ndarray:
        """Maximum predicted MISC within the horizon, shape (intensity, particle)."""
        return self._forecast(ctx)[0]

    def _forecast(self, ctx: Context) -> tuple[np.ndarray, np.ndarray]:
        """Maximum within the horizon and level at its end, each of shape (intensity, particle)."""
        n_t = round(ctx.trial_s * self.fs)
        n_h = max(int(np.ceil(self.preview_s / ctx.trial_s)), 1)
        amps = np.asarray(ctx.preview[:n_h] or (ctx.amplitude,), dtype=float)
        xs = np.asarray(self.intensities, dtype=float)
        peak, end = np.empty((2, xs.size, self.n_particles))
        for i, x in enumerate(xs):
            remaining = np.maximum(1.0 - self._eff * x, 0.0)
            drive = np.repeat(remaining[:, None] * amps[None, :], n_t, axis=1)
            u_s, u_f, _, _ = self._advance(drive, self._zi_slow, self._zi_fast)
            misc = np.maximum(u_s + self._k1[:, None] * u_f, 0.0) ** self.p
            peak[i], end[i] = misc.max(axis=1), misc[:, -1]
        return peak, end

    def suggest(self, ctx: Context) -> float:
        peak, end = self._forecast(ctx)
        w = self.weights
        exceed = (peak > self.s_crit) @ w
        ok = np.flatnonzero(exceed <= self.epsilon)
        k = int(ok[0]) if ok.size else len(self.intensities) - 1
        self.pause_task = ok.size == 0
        x = float(self.intensities[k]) if ok.size else 1.0
        q05, q95 = _weighted_quantiles(peak[k], w, (0.05, 0.95))
        end_q05, end_q95 = _weighted_quantiles(end[k], w, (0.05, 0.95))
        self.forecasts.append(
            {
                "trial": ctx.trial,
                "x": x,
                "exceed": exceed.tolist(),
                "mean": float(peak[k] @ w),
                "q05": float(q05),
                "q95": float(q95),
                "end_mean": float(end[k] @ w),
                "end_q05": float(end_q05),
                "end_q95": float(end_q95),
                "pause_task": self.pause_task,
            }
        )
        return x
