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

TIME_UNIT = "s"
"""Unit that marks an accumulator parameter as a time constant."""

BASE_FS = 1.0
"""Rate in Hz at which a drive signal is evaluated before it is averaged onto a coarser grid."""


def on_grid(acc: Accumulator, fit: tuple[str, ...], fs: float) -> Accumulator:
    """The accumulator with fitted time constants that start at or above the step.

    The filters are discretised with the bilinear transform, which maps a time
    constant ``tau`` to the discrete pole ``(2 tau fs - 1) / (2 tau fs + 1)``.
    Below half a step the pole is negative and the simulated response
    oscillates from sample to sample. At one step the pole is 1/3, against
    exp(-1) for the exact response. The benchmark therefore keeps every fitted
    time constant at or above one step: ``fitting`` raises the lower bound,
    and this function raises the start value to match. At a step of 1 s the
    declared bounds of the msmodels accumulators already satisfy this, and the
    accumulator is returned unchanged.
    """
    step = 1.0 / fs
    low = {
        s.name: step
        for s in acc.param_specs()
        if s.unit == TIME_UNIT and s.name in fit and s.value < step
    }
    return acc.with_params(**low) if low else acc


def _step_means(fine: np.ndarray, per_step: int, n: int) -> np.ndarray:
    """Mean of ``fine`` over the step centred on each of ``n`` coarse grid times.

    Coarse sample ``k`` lies at index ``k * per_step`` of ``fine``. The steps at
    both ends of the record are cut at its ends. A step with less than half of
    its samples inside the record takes the mean of the step before, so the
    input is held at the end of a session.
    """
    total = np.concatenate([[0.0], np.cumsum(fine)])
    first = np.arange(n) * per_step - per_step // 2
    start = np.clip(first, 0, fine.size)
    stop = np.clip(first + per_step, 0, fine.size)
    count = stop - start
    mean = (total[stop] - total[start]) / np.maximum(count, 1)
    enough = (count >= per_step // 2) | (np.arange(n) == 0)
    return mean[np.maximum.accumulate(np.where(enough, np.arange(n), 0))]


class Source(ABC):
    """Produces the drive signal of a session on ``session.time_grid(fs)``.

    At ``BASE_FS`` and above, ``compute`` samples the signal at the grid times.
    Below ``BASE_FS`` the signal is the mean of the ``BASE_FS`` signal over the
    step centred on each grid time. A change of the input between two grid
    times then enters with its duration, and its timing is kept.
    """

    name: str
    min_level: str = "exposure"

    @abstractmethod
    def compute(self, session: Session, fs: float) -> np.ndarray: ...

    def signal(self, session: Session, fs: float) -> np.ndarray:
        # The cache lives on the session and its key is the source with all its
        # parameters. A key of names would hand the signal of one drive stage to
        # another unnamed one, and the signal of one recording to a second dataset
        # with the same id.
        key = (self, fs)
        if key not in session.signals:
            session.signals[key] = np.asarray(self._sampled(session, fs), dtype=float)
        return session.signals[key]

    def _sampled(self, session: Session, fs: float) -> np.ndarray:
        if fs >= BASE_FS:
            return self.compute(session, fs)
        per_step = round(BASE_FS / fs)
        if abs(per_step - BASE_FS / fs) > 1e-6:
            raise ValueError("a simulation step above 1 s must be a whole number of seconds")
        fine = np.asarray(self.compute(session, BASE_FS), dtype=float)
        return _step_means(fine, per_step, session.time_grid(fs).size)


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
        step = 1.0 / self.fs
        for s in self.accumulator.param_specs():
            if s.unit != TIME_UNIT:
                continue
            if s.value < step or (s.name in self.fit and s.bounds[1] < step):
                raise ValueError(
                    f"{self.name}: time constant {s.name} cannot be simulated on a step "
                    f"of {step:g} s (value {s.value:g} s, upper bound {s.bounds[1]:g} s)"
                )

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


def published_entrants(rating_scale: str = "misc", fs: float = 1.0) -> list[Entrant]:
    """Every msmodels preset with its published parameters, plus two baselines.

    Models whose native scale equals the rating scale enter twice: once
    unchanged (``identity`` link, a zero-shot prediction) and once with a power
    link calibrated on the training participants. ``fs`` is the simulation
    rate of the two baselines. The presets run at their own rate.
    """
    out: list[Entrant] = [
        Entrant(
            "baseline_clock",
            ClockSource(),
            LeakyDose(gain=1.0, tau=1e9, scale=Scale.DOSE),
            family="baseline",
            fs=fs,
            note="elapsed time since the start, a * t^p",
        ),
        Entrant(
            "baseline_exposure_time",
            ExposureSource(),
            LeakyDose(gain=1.0, tau=1e9, scale=Scale.DOSE),
            family="baseline",
            fs=fs,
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


def structure_entrants(sources: dict[str, Source], fs: float = 1.0) -> list[Entrant]:
    """Accumulator structures with all parameters fitted, crossed with drive sources.

    Every structure gets the same treatment: its declared parameters are
    estimated on the training participants and it is scored on the held-out
    participant. The comparison is therefore between structures, with the
    number of parameters penalised by the out-of-sample score.

    ``fs`` is the simulation rate in Hz. The benchmark passes the reciprocal of
    ``DatasetInfo.sim_step``. Below 1 Hz the fitted time constants start at
    the step and cannot fall below it.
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
                    on_grid(acc, fit, fs),
                    fit=fit,
                    link=link,
                    fs=fs,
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
