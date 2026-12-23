"""Parameter estimation for entrants.

All sessions of a dataset are stacked into one zero-padded drive matrix, so an
accumulator simulates every session in a single call. Group parameters are
estimated by bounded nonlinear least squares on the ratings of the training
participants. Individual gains have a closed form. Everything is deterministic
for a given seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from msmodels.accumulators import OmanPower
from scipy.optimize import least_squares
from scipy.stats import qmc

from .entrants import TIME_UNIT, Entrant
from .schema import Session

_A_BOUNDS = (1e-8, 1e8)
_P_BOUNDS = (0.1, 3.0)


@dataclass(frozen=True)
class GroupFit:
    """Group-level parameters of one entrant."""

    theta: dict[str, float] = field(default_factory=dict)
    a: float = 1.0
    p: float = 1.0
    sse: float = float("nan")
    n: int = 0

    def as_row(self) -> dict[str, float]:
        row = {f"theta.{k}": v for k, v in self.theta.items()}
        return {**row, "link.a": self.a, "link.p": self.p}


def apply_link(raw: np.ndarray, fit: GroupFit) -> np.ndarray:
    return fit.a * np.power(np.maximum(raw, 0.0), fit.p)


class Design:
    """Stacked drive signals and rating sample points of a list of sessions."""

    def __init__(self, entrant: Entrant, sessions: list[Session]) -> None:
        self.entrant = entrant
        self.sessions = sessions
        fs = entrant.fs
        signals = [entrant.source.signal(s, fs) for s in sessions]
        n_max = max(sig.size for sig in signals) + 1
        self.drive = np.zeros((len(sessions), n_max))
        for i, sig in enumerate(signals):
            self.drive[i, : sig.size] = sig
        self.row = np.concatenate([np.full(s.ratings.n, i) for i, s in enumerate(sessions)])
        self.t = np.concatenate([s.ratings.t for s in sessions])
        self.obs = np.concatenate([s.ratings.value for s in sessions])
        self.participant = np.concatenate(
            [np.full(s.ratings.n, s.participant, dtype=object) for s in sessions]
        )
        self.session_participant = np.array([s.participant for s in sessions], dtype=object)
        t0 = np.array([s.t0 for s in sessions])
        pos = np.clip((self.t - t0[self.row]) * fs, 0.0, n_max - 1.000001)
        self._i0 = np.floor(pos).astype(int)
        self._w = pos - self._i0

    @property
    def is_degenerate(self) -> bool:
        """True if the drive is zero everywhere, so the entrant cannot respond."""
        return not np.any(self.drive)

    def raw(self, theta: dict[str, float] | None = None) -> np.ndarray:
        """Native-unit prediction at every rating of every session."""
        theta, p = dict(theta or {}), 1.0
        if isinstance(self.entrant.accumulator, OmanPower):
            # The power law takes up to half of a run, and a rating reads two samples of it.
            p = theta.get("p", self.entrant.accumulator.p)
            theta["p"] = 1.0
        before, after = _run(self, tuple(theta.items()))
        return before**p * (1.0 - self._w) + after**p * self._w

    def predict(self, fit: GroupFit) -> np.ndarray:
        """Prediction on the rating scale at every rating of every session."""
        return apply_link(self.raw(fit.theta or None), fit)


@lru_cache(maxsize=16)
def _run(design: Design, theta: tuple[tuple[str, float], ...]) -> tuple[np.ndarray, np.ndarray]:
    """Output of the accumulator at the samples before and after every rating.

    The optimiser changes one variable at a time. The link and the output exponent of
    ``OmanPower`` do not change the run, so a step in them reads the last one again.
    """
    acc = design.entrant.accumulator
    if theta:
        acc = acc.with_params(**dict(theta))
    traj, _ = acc.run(design.drive, design.entrant.fs)
    return traj[design.row, design._i0], traj[design.row, design._i0 + 1]


@dataclass(frozen=True, eq=False)
class Space:
    """Optimisation variables of an entrant: names, log flags, start and bounds.

    A variable moves on the log10 scale if its parameter is declared with
    ``log``. An order ``low <= up`` between two fitted parameters (``below`` in
    the msmodels declaration of ``low``) is imposed by a change of variables.
    The variable of ``low`` becomes a position ``s`` in [0, 1], and ``low = lo +
    s (min(hi, up) - lo)`` on the scale of the pair, with ``lo`` and ``hi`` the
    bounds of ``low``. Every point of the box maps to an ordered pair, and
    every ordered pair inside the bounds has a point. ``ordered`` lists the
    pairs as (position of ``low``, position of ``up``, ``lo``, ``hi``).
    """

    names: list[str]
    logs: list[bool]
    x0: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    ordered: tuple[tuple[int, int, float, float], ...] = ()

    def unpack(self, x: np.ndarray) -> GroupFit:
        """Parameter values at the optimiser point ``x``."""
        v = np.array(x, dtype=float)
        for i, j, low, high in self.ordered:
            v[i] = low + v[i] * (min(high, v[j]) - low)
        theta, a, p = {}, 1.0, 1.0
        for name, is_log, value in zip(self.names, self.logs, v, strict=True):
            value = float(10.0**value) if is_log else float(value)
            if name == "link.a":
                a = value
            elif name == "link.p":
                p = value
            else:
                theta[name.removeprefix("theta.")] = value
        return GroupFit(theta=theta, a=a, p=p)


def _pack(entrant: Entrant) -> Space:
    """Optimisation variables of an entrant, with the declared values as start.

    The lower bound of a time constant is its declared bound or the simulation
    step of the entrant, whichever is larger (see ``entrants.on_grid``). A
    parameter that is declared ``below`` another one stays at or under it: by
    the change of variables of ``Space`` if both are fitted, and by a tighter
    bound if one of the two keeps its declared value.
    """
    specs = {s.name: s for s in entrant.accumulator.param_specs()}
    step = 1.0 / entrant.fs

    def coord(name: str, value: float) -> float:
        return float(np.log10(value)) if specs[name].log else float(value)

    names, x0, lo, hi, logs = [], [], [], [], []
    for name in entrant.fit:
        s = specs[name]
        lower = max(s.bounds[0], step) if s.unit == TIME_UNIT else s.bounds[0]
        names.append(f"theta.{name}")
        logs.append(s.log)
        x0.append(coord(name, s.value))
        lo.append(coord(name, lower))
        hi.append(coord(name, s.bounds[1]))
    ordered, paired = [], set()
    for low, s in specs.items():
        # getattr: msmodels releases before the order constraints have no ``below``.
        up = getattr(s, "below", None)
        if up is None or (low not in entrant.fit and up not in entrant.fit):
            continue
        if specs[up].log != s.log or {low, up} & paired:
            raise ValueError(f"{entrant.name}: order {low} <= {up} needs one scale and no chain")
        paired |= {low, up}
        if up not in entrant.fit:
            i = entrant.fit.index(low)
            hi[i] = min(hi[i], coord(up, specs[up].value))
        elif low not in entrant.fit:
            j = entrant.fit.index(up)
            lo[j] = max(lo[j], coord(low, s.value))
        else:
            i, j = entrant.fit.index(low), entrant.fit.index(up)
            lo[j] = max(lo[j], lo[i])
            top = min(hi[i], float(np.clip(x0[j], lo[j], hi[j])))
            s0 = (x0[i] - lo[i]) / (top - lo[i]) if top > lo[i] else 0.0
            x0[i] = float(np.clip(s0, 0.0, 1.0))
            ordered.append((i, j, lo[i], hi[i]))
            lo[i], hi[i] = 0.0, 1.0
    if any(a > b for a, b in zip(lo, hi, strict=True)):
        raise ValueError(f"{entrant.name}: the order leaves no value inside the bounds")
    if entrant.link in ("gain", "power"):
        names.append("link.a")
        logs.append(True)
        x0.append(0.0)
        lo.append(np.log10(_A_BOUNDS[0]))
        hi.append(np.log10(_A_BOUNDS[1]))
    if entrant.link == "power":
        names.append("link.p")
        logs.append(False)
        x0.append(1.0)
        lo.append(_P_BOUNDS[0])
        hi.append(_P_BOUNDS[1])
    arrays = (np.array(v, float) for v in (x0, lo, hi))
    return Space(names, logs, *arrays, ordered=tuple(ordered))


def _time_constants(entrant: Entrant, names: list[str]) -> list[int]:
    """Positions of the fitted time constants among the optimisation variables."""
    units = {s.name: s.unit for s in entrant.accumulator.param_specs()}
    return [
        i
        for i, name in enumerate(names)
        if name.startswith("theta.") and units[name.removeprefix("theta.")] == TIME_UNIT
    ]


def spread_points(n: int, d: int) -> np.ndarray:
    """The first ``n`` points of the unscrambled Sobol sequence in ``[0, 1)^d``, origin skipped.

    The sequence is nested, so a run with more spread starts repeats the
    starts of a run with fewer. In one dimension the points are 1/2, 3/4,
    1/4, 3/8, 7/8, 5/8, 1/8.
    """
    if n <= 0 or d <= 0:
        return np.empty((0, max(d, 0)))
    m = int(np.ceil(np.log2(n + 1)))
    return qmc.Sobol(d, scramble=False).random_base2(m)[1 : n + 1]


def fit_group(
    design: Design,
    train: np.ndarray,
    n_starts: int = 3,
    seed: int = 0,
    max_nfev: int = 200,
    n_spread: int = 7,
) -> GroupFit:
    """Estimate group parameters on the ratings selected by the boolean mask ``train``.

    The optimiser runs from the declared values, from ``n_starts - 1``
    Gaussian perturbations of them, and from ``n_spread`` starts that place
    every fitted time constant at a point of ``spread_points`` across its
    bounds, in the coordinates of the optimiser (log10 for the msmodels time
    constants). A spread start keeps the declared values of the other
    parameters and restarts the gain of a ``gain`` or ``power`` link at its
    least-squares value. Entrants without a fitted time constant get no
    spread starts. The training error of a structure with time constants can
    have local optima at several time scales, and the perturbations stay
    close to the declared ones. The fit with the lowest training SSE wins and
    the earlier start wins a tie, so adding starts never raises it. A time
    constant declared ``below`` another one moves on its position between its
    lower bound and the other one (see ``Space``), and so do its spread starts.
    """
    entrant = design.entrant
    obs = design.obs[train]
    space = _pack(entrant)
    names, x0, lo, hi = space.names, space.x0, space.lo, space.hi
    if not names:
        pred = design.predict(GroupFit())[train]
        return GroupFit(sse=float(np.sum((pred - obs) ** 2)), n=int(obs.size))

    def residuals(x: np.ndarray) -> np.ndarray:
        pred = design.predict(space.unpack(x))[train]
        return np.nan_to_num(pred - obs, nan=1e3, posinf=1e3, neginf=-1e3)

    def start_gain(x: np.ndarray, theta: dict[str, float] | None = None) -> np.ndarray:
        """Start the gain of the link at its least-squares value for ``theta``.

        ``None`` stands for the declared accumulator parameters.
        """
        if "link.a" not in names:
            return x
        i = names.index("link.a")
        raw = design.raw(theta)[train]
        denom = float(np.dot(raw, raw))
        gain = float(np.dot(raw, obs)) / denom if denom > 0 else 1.0
        x = x.copy()
        x[i] = np.clip(np.log10(np.clip(gain, *_A_BOUNDS)), lo[i], hi[i])
        return x

    x0 = start_gain(x0)
    rng = np.random.default_rng(seed)
    starts = [x0]
    span = np.minimum(hi - lo, 2.0)
    for _ in range(max(n_starts - 1, 0)):
        starts.append(np.clip(x0 + rng.normal(0.0, 0.15, size=x0.size) * span, lo, hi))
    tc = _time_constants(entrant, names)
    for u in spread_points(n_spread, len(tc)):
        x = x0.copy()
        x[tc] = lo[tc] + u * (hi[tc] - lo[tc])
        starts.append(start_gain(x, space.unpack(x).theta))

    best = None
    for start in starts:
        res = least_squares(
            residuals,
            np.clip(start, lo + 1e-9, hi - 1e-9),
            bounds=(lo, hi),
            diff_step=1e-3,
            max_nfev=max_nfev,
        )
        if best is None or res.cost < best.cost:
            best = res
    fit = space.unpack(best.x)
    return GroupFit(theta=fit.theta, a=fit.a, p=fit.p, sse=float(2.0 * best.cost), n=int(obs.size))


def fit_gain(pred: np.ndarray, obs: np.ndarray, prior_weight: float = 0.0) -> float:
    """Least-squares multiplicative gain, shrunk towards 1 by ``prior_weight``.

    ``prior_weight`` is the weight of a pseudo-observation ``gain = 1`` in
    units of squared rating. Zero gives the plain least-squares gain.
    """
    num = float(np.dot(pred, obs)) + prior_weight
    den = float(np.dot(pred, pred)) + prior_weight
    return max(num / den, 0.0) if den > 0 else 1.0
