"""Common session schema that every dataset plug-in maps its files onto.

A session is one continuous exposure of one participant. Datasets differ in how
much they record about the motion, so a session carries one of three input
levels:

``motion``
    A full ``msmodels.Motion`` record, measured or reconstructed from a fully
    specified profile. Every model can run.
``features``
    A scalar exposure signal on a coarse time grid, for example the r.m.s.
    acceleration per minute. Accumulators can run on it; perception stages
    cannot.
``exposure``
    Only the intervals during which the motion was on. Accumulators run on a
    unit drive, which tests their temporal dynamics and nothing else.

All times are seconds on one session clock. ``t = 0`` is the start of the
first motion phase unless a plug-in documents otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from msmodels import Motion

LEVELS = ("exposure", "features", "motion")


@dataclass(frozen=True)
class Ratings:
    """Self-reported sickness at discrete times."""

    t: np.ndarray
    value: np.ndarray
    scale: str
    """``misc`` (0 to 10), ``fms`` (0 to 20) or ``illness_rating`` (0 to 3)."""

    def __post_init__(self) -> None:
        t = np.asarray(self.t, dtype=float)
        v = np.asarray(self.value, dtype=float)
        if t.shape != v.shape or t.ndim != 1:
            raise ValueError("rating times and values must be 1-D arrays of equal length")
        keep = np.isfinite(t) & np.isfinite(v)
        order = np.argsort(t[keep], kind="stable")
        object.__setattr__(self, "t", t[keep][order])
        object.__setattr__(self, "value", v[keep][order])

    @property
    def n(self) -> int:
        return self.t.size


@dataclass(frozen=True)
class Features:
    """Scalar exposure signal on a coarse grid (piecewise constant, left-closed)."""

    t: np.ndarray
    value: np.ndarray
    name: str
    unit: str = ""
    kind: str = "intensity"
    """``intensity`` for a rate-like quantity that can drive an accumulator,
    ``cumulative`` for a quantity that is already integrated over time, and
    ``component`` for a part of an intensity that is stored for inspection.
    The benchmark drives accumulators with ``intensity`` features only."""

    def sample(self, t: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, self.t.size - 1)
        out = np.asarray(self.value, dtype=float)[idx]
        return np.where(t < self.t[0], 0.0, out)


@dataclass(frozen=True)
class Session:
    """One exposure of one participant."""

    dataset: str
    participant: str
    session: str
    ratings: Ratings
    motion_on: tuple[tuple[float, float], ...]
    """Intervals ``(start, stop)`` in seconds during which the motion was on."""
    duration: float
    """Length of the session clock in seconds, covering all ratings."""
    motion: Motion | None = None
    features: dict[str, Features] = field(default_factory=dict)
    condition: dict[str, Any] = field(default_factory=dict)
    covariates: dict[str, Any] = field(default_factory=dict)
    """Stable properties of the participant: age, sex, susceptibility score."""
    outcomes: dict[str, Any] = field(default_factory=dict)
    """Session-level outcomes other than sickness, such as task performance."""
    stop_rating: float | None = None
    """Rating at which the protocol ended an exposure, if it had such a rule."""
    t0: float = 0.0
    """Session-clock time of the first sample of ``motion`` and of ``exposure``."""
    signals: dict[Any, np.ndarray] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    """Drive signals that ``entrants.Source.signal`` has computed for this session."""

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.participant}/{self.session}"

    @property
    def level(self) -> str:
        if self.motion is not None:
            return "motion"
        return "features" if self.features else "exposure"

    def time_grid(self, fs: float) -> np.ndarray:
        """Session clock sampled at ``fs`` from ``t0`` to the first sample at or after
        ``duration``. Every rating of the session then lies between two samples, also
        on a step that does not divide the length of the session."""
        n = math.ceil((self.duration - self.t0) * fs - 1e-9) + 1
        return self.t0 + np.arange(n) / fs

    def exposure(self, fs: float) -> np.ndarray:
        """Indicator signal, 1 while the motion is on, sampled on ``time_grid``."""
        t = self.time_grid(fs)
        on = np.zeros(t.size)
        for start, stop in self.motion_on:
            on[(t >= start) & (t < stop)] = 1.0
        return on

    def exposure_time(self) -> float:
        return float(sum(stop - start for start, stop in self.motion_on))


@dataclass(frozen=True)
class DatasetInfo:
    """Provenance and licence of a dataset plug-in."""

    id: str
    title: str
    citation: str
    url: str
    licence: str
    doi: str | None = None
    paper_doi: str | None = None
    level: str = "exposure"
    rating_scale: str = "misc"
    n_participants: int | None = None
    setting: str = ""
    notes: str = ""
    sim_step: float = 1.0
    """Step in seconds on which the baselines and the fitted structures simulate
    a session. A dataset with sessions of many hours and input on a coarse grid
    can raise it to shorten the run. Above 1 s the step is a whole number of
    seconds, the input is averaged over each step, and a fitted time constant
    cannot fall below the step. A step above the interval of the features
    smooths the input."""

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        if not self.sim_step > 0:
            raise ValueError("sim_step must be a positive number of seconds")
        if self.sim_step > 1.0 and self.sim_step != round(self.sim_step):
            raise ValueError("sim_step above 1 s must be a whole number of seconds")
