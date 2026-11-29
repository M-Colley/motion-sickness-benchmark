"""Benchmark entrants: a drive source, an accumulator, and a link to the rating scale.

An entrant produces a raw trajectory in the native unit of its accumulator. A
link then maps it to the rating scale of the dataset:

``identity``  rating = raw (models that already predict the dataset's scale)
``gain``      rating = a * raw
``power``     rating = a * raw^p

The link parameters, and any accumulator parameters named in ``fit``, are
estimated on training participants only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import msmodels as ms
import numpy as np
from msmodels import filters
from msmodels.accumulators import EnergyDose, HillLag2, LeakyDose, OmanHill, OmanPower
from msmodels.base import Accumulator, Drive, Scale

from .schema import LEVELS, Session

_CACHE: dict[tuple[str, str, float], np.ndarray] = {}

TIME_UNIT = "s"
"""Unit that marks an accumulator parameter as a time constant."""


class Source(ABC):
    """Produces the drive signal of a session on ``session.time_grid(fs)``."""

    name: str
    min_level: str = "exposure"

    @abstractmethod
    def compute(self, session: Session, fs: float) -> np.ndarray: ...

    def signal(self, session: Session, fs: float) -> np.ndarray:
        key = (self.name, session.key, fs)
        if key not in _CACHE:
            _CACHE[key] = np.asarray(self.compute(session, fs), dtype=float)
        return _CACHE[key]


@dataclass(frozen=True)
class ClockSource(Source):
    """Unit drive for the whole session: elapsed time, blind to the motion."""

    name: str = "clock"
    min_level: str = "exposure"

    def compute(self, session: Session, fs: float) -> np.ndarray:
        t = session.time_grid(fs)
        return (t >= 0.0).astype(float)


@dataclass(frozen=True)
class ExposureSource(Source):
    """Unit drive while the motion is on: blind to its amplitude and content."""

    name: str = "exposure"
    min_level: str = "exposure"

    def compute(self, session: Session, fs: float) -> np.ndarray:
        return session.exposure(fs)


@dataclass(frozen=True)
class FeatureSource(Source):
    """A per-interval motion feature recorded by the dataset."""

    feature: str = ""
    name: str = ""
    min_level: str = "features"

    def compute(self, session: Session, fs: float) -> np.ndarray:
        return session.features[self.feature].sample(session.time_grid(fs))


@dataclass(frozen=True)
class ModelSource(Source):
    """Drive stage of a motion sickness model applied to the motion record.

    ``smooth`` applies a first-order lag (seconds) before the signal is put on
    the session grid. Fitted tiers use it so that accumulators can run at 1 Hz.
    """

    stage: Drive = None  # type: ignore[assignment]
    name: str = ""
    smooth: float | None = None
    min_level: str = "motion"

    def compute(self, session: Session, fs: float) -> np.ndarray:
        motion = session.motion
        d = self.stage.drive(motion)
        if self.smooth:
            d = filters.lowpass1(d, motion.fs, self.smooth)
        t_motion = session.t0 + motion.t
        return np.interp(session.time_grid(fs), t_motion, d, left=0.0, right=0.0)


@dataclass(frozen=True)
class Entrant:
    """One row of the leaderboard."""

    name: str
    source: Source
    accumulator: Accumulator
    fit: tuple[str, ...] = ()
    link: str = "power"
    fs: float = 10.0
    family: str = "published"
    note: str = ""

    def __post_init__(self) -> None:
        if self.link not in ("identity", "gain", "power"):
            raise ValueError("link must be identity, gain or power")

    @property
    def min_level(self) -> str:
        return self.source.min_level

    def applies_to(self, session: Session) -> bool:
        if LEVELS.index(session.level) < LEVELS.index(self.min_level):
            return False
        if isinstance(self.source, FeatureSource):
            return self.source.feature in session.features
        return True

    @property
    def n_group_params(self) -> int:
        return len(self.fit) + {"identity": 0, "gain": 1, "power": 2}[self.link]

    def raw(self, session: Session, theta: dict[str, float] | None = None) -> np.ndarray:
        """Native-unit trajectory on ``session.time_grid(self.fs)``."""
        acc = self.accumulator.with_params(**theta) if theta else self.accumulator
        out, _ = acc.run(self.source.signal(session, self.fs), self.fs)
        return out

    def raw_at(
        self, session: Session, times: np.ndarray, theta: dict[str, float] | None = None
    ) -> np.ndarray:
        return np.interp(times, session.time_grid(self.fs), self.raw(session, theta))


def published_entrants(rating_scale: str = "misc") -> list[Entrant]:
    """Every msmodels preset with its published parameters, plus two baselines.

    Models whose native scale equals the rating scale enter twice: once
    unchanged (``identity`` link, a zero-shot prediction) and once with a power
    link calibrated on the training participants.
    """
    out: list[Entrant] = [
        Entrant(
            "baseline_clock",
            ClockSource(),
            LeakyDose(gain=1.0, tau=1e9, scale=Scale.DOSE),
            family="baseline",
            fs=1.0,
            note="elapsed time since the start, a * t^p",
        ),
        Entrant(
            "baseline_exposure_time",
            ExposureSource(),
            LeakyDose(gain=1.0, tau=1e9, scale=Scale.DOSE),
            family="baseline",
            fs=1.0,
            note="cumulative time in motion, a * T^p, no recovery",
        ),
    ]
    for name in ms.model_names():
        model = ms.get_model(name)
        if not isinstance(model, ms.SicknessModel):
            continue
        source = ModelSource(stage=model.drive_stage, name=f"drive:{name}")
        out.append(Entrant(name, source, model.accumulator, link="power", family="published"))
        if str(model.scale) == rating_scale:
            out.append(
                Entrant(
                    f"{name}@zero_shot",
                    source,
                    model.accumulator,
                    link="identity",
                    family="published_zero_shot",
                    note="published parameters, no calibration to this dataset",
                )
            )
    return out


def _free(acc: Accumulator, exclude: tuple[str, ...] = ()) -> tuple[str, ...]:
    return tuple(s.name for s in acc.param_specs() if s.name not in exclude)


def structure_entrants(sources: dict[str, Source]) -> list[Entrant]:
    """Accumulator structures with all parameters fitted, crossed with drive sources.

    Every structure gets the same treatment: its declared parameters are
    estimated on the training participants and it is scored on the held-out
    participant. The comparison is therefore between structures, with the
    number of parameters penalised by the out-of-sample score.
    """
    structures: list[tuple[str, Accumulator, tuple[str, ...], str]] = [
        ("power_time", LeakyDose(gain=1.0, tau=1e9, scale=Scale.DOSE), (), "power"),
        ("energy_dose", EnergyDose(gain=0.05, scale=Scale.DOSE), ("gain",), "identity"),
        ("leaky_dose", LeakyDose(gain=0.01, tau=600.0), ("gain", "tau"), "identity"),
        ("hill_lag2", HillLag2(b=1.0, tau=300.0, p_max=10.0), ("b", "tau", "p_max"), "identity"),
        ("oman_hill", OmanHill(), ("b", "beta1", "beta2", "k"), "identity"),
        (
            "oman_power",
            OmanPower(k1=10.0, k2=1.0, tau1=60.0, tau2=500.0, p=0.4),
            ("k1", "tau1", "tau2", "p"),
            "gain",
        ),
    ]
    out = []
    for sname, source in sources.items():
        for aname, acc, fit, link in structures:
            out.append(
                Entrant(
                    f"{aname}|{sname}",
                    source,
                    acc,
                    fit=fit,
                    link=link,
                    fs=1.0,
                    family="structure",
                )
            )
    return out


def default_sources(sessions: list[Session]) -> dict[str, Source]:
    """Drive sources that the fitted tiers cross with the accumulator structures.

    ``exposure`` is always available. ``amplitude`` needs a motion record.
    Every rate-like feature that at least half of the sessions provide is
    offered as well.
    """
    sources: dict[str, Source] = {"exposure": ExposureSource()}
    if any(s.level == "motion" for s in sessions):
        sources["amplitude"] = ModelSource(
            stage=ms.drives.AccelerationEnvelope(axes="xyz", tau=5.0), name="amplitude"
        )
    counts: dict[str, int] = {}
    for s in sessions:
        for fname, feat in s.features.items():
            if feat.kind == "intensity":
                counts[fname] = counts.get(fname, 0) + 1
    for fname, count in sorted(counts.items()):
        if count >= 0.5 * len(sessions):
            sources[fname] = FeatureSource(feature=fname, name=f"feature:{fname}")
    return sources
