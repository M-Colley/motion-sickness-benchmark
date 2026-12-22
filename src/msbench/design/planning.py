"""Planning values of the CALM-RIDE road studies.

The values live in ``planning.toml`` next to this module. ``load_planning``
reads them with ``tomllib`` into frozen dataclasses and checks types and
ranges, so that all design commands share one source.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, get_type_hints

PLANNING_FILE = Path(__file__).with_name("planning.toml")


def _check_range(name: str, value: float, lo: float | None, hi: float | None) -> None:
    if lo is not None and value < lo:
        raise ValueError(f"{name} = {value} lies below {lo}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} = {value} lies above {hi}")


def _pair(name: str, value: list[float]) -> tuple[float, float]:
    if len(value) != 2 or value[0] > value[1]:
        raise ValueError(f"{name} must be an ordered pair [lo, hi]")
    return float(value[0]), float(value[1])


def _int_pair(name: str, value: list[int]) -> tuple[int, int]:
    if len(value) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        raise ValueError(f"{name} must be a pair of integers [first, last]")
    return int(value[0]), int(value[1])


class _Section:
    """Builds a dataclass from a TOML table, coercing numbers and rejecting unknown keys."""

    @classmethod
    def from_table(cls, table: dict[str, Any]):
        hints = get_type_hints(cls)
        names = {f.name for f in fields(cls)}
        unknown = set(table) - names
        if unknown:
            raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
        missing = names - set(table)
        if missing:
            raise ValueError(f"{cls.__name__}: missing keys {sorted(missing)}")
        kwargs = {}
        for name in names:
            value, hint = table[name], hints[name]
            if hint is float:
                if not isinstance(value, int | float) or isinstance(value, bool):
                    raise TypeError(f"{cls.__name__}.{name} must be a number")
                value = float(value)
            elif hint is int:
                if not isinstance(value, int) or isinstance(value, bool):
                    raise TypeError(f"{cls.__name__}.{name} must be an integer")
            elif hint == tuple[float, float]:
                value = _pair(f"{cls.__name__}.{name}", value)
            elif hint == tuple[float, ...]:
                value = tuple(float(v) for v in value)
            elif hint == tuple[str, ...]:
                value = tuple(str(v) for v in value)
            elif hint == dict[str, int]:
                value = {str(k): int(v) for k, v in value.items()}
            elif hint == dict[str, tuple[int, int]]:
                value = {
                    str(k): _int_pair(f"{cls.__name__}.{name}.{k}", v) for k, v in value.items()
                }
            elif hint == dict[str, tuple[str, ...]]:
                value = {str(k): tuple(str(x) for x in v) for k, v in value.items()}
            kwargs[name] = value
        return cls(**kwargs)


@dataclass(frozen=True)
class WP43(_Section):
    n: int
    arms: tuple[str, ...]
    n_sequences: int
    journey_min: float
    sd_paired_misc: float
    sd_paired_misc_range: tuple[float, float]
    margin: float
    margin_range: tuple[float, float]
    comfort_cost: float
    comfort_cost_range: tuple[float, float]
    dz_reading: float
    alpha_one_sided: float
    power_target: float
    rho_outcomes: tuple[float, ...]
    period_effects_misc: tuple[float, ...]
    sd_person_misc: float
    reactive_minus_always_on: float

    def __post_init__(self) -> None:
        _check_range("wp43.n", self.n, 2, None)
        if len(self.arms) != 3 or len(self.period_effects_misc) != 3:
            raise ValueError("wp43 has three arms and three periods")
        _check_range("wp43.alpha_one_sided", self.alpha_one_sided, 0.0, 0.5)
        _check_range("wp43.power_target", self.power_target, 0.5, 1.0)
        _check_range("wp43.sd_paired_misc", self.sd_paired_misc, 0.0, 10.0)
        _check_range("wp43.margin", self.margin, 0.0, 10.0)
        _check_range("wp43.journey_min", self.journey_min, 1.0, None)
        for rho in self.rho_outcomes:
            _check_range("wp43.rho_outcomes", rho, -1.0, 1.0)


@dataclass(frozen=True)
class WP23(_Section):
    n: int
    replicates_per_cue: int
    replicates_alternative: int
    n_alternative: int
    sd_day_log_rate: float
    sd_day_alternative: float
    sd_person_by_cue_range: tuple[float, float]
    sd_person_by_cue_design: float
    sd_person_by_cue_sled_p95: float
    pop_diff_log_rate_range: tuple[float, float]
    smallest_worthwhile: float
    false_pass_max: float
    missing_rate: float
    interim_n: int
    nof1_replicates: int
    nominal_log_rate: float
    cue_effect_log_rate: float
    period_slope_log_rate: float
    sd_between_person_override: float
    sim_sd_person_by_cue: float
    sim_pop_diff_log_rate: float

    def __post_init__(self) -> None:
        _check_range("wp23.replicates_per_cue", self.replicates_per_cue, 2, None)
        _check_range("wp23.missing_rate", self.missing_rate, 0.0, 0.5)
        _check_range("wp23.false_pass_max", self.false_pass_max, 0.0, 0.5)
        _check_range("wp23.interim_n", self.interim_n, 2, self.n)
        _check_range("wp23.nof1_replicates", self.nof1_replicates, 1, self.replicates_per_cue)

    @property
    def journeys(self) -> int:
        """One control journey and the replicates of both cues."""
        return 1 + 2 * self.replicates_per_cue


@dataclass(frozen=True)
class H1(_Section):
    onset_misc: float
    warning_min: float
    max_false_alarms_per_30min: float
    p_onset: float
    hit_rates: tuple[float, float]
    icc: tuple[float, ...]
    heldout_journeys: int
    journey_min: float
    false_alarm_rates: tuple[float, ...]
    alpha_one_sided: float
    alarm_window_min: float

    def __post_init__(self) -> None:
        _check_range("h1.p_onset", self.p_onset, 0.0, 1.0)
        _check_range("h1.journey_min", self.journey_min, 1.0, None)
        for rate in self.hit_rates:
            _check_range("h1.hit_rates", rate, 0.0, 1.0)
        for icc in self.icc:
            _check_range("h1.icc", icc, 0.0, 1.0)


@dataclass(frozen=True)
class WP13(_Section):
    n: int
    journeys: int


@dataclass(frozen=True)
class Load(_Section):
    session_h: float
    sessions_per_day: int
    over_recruitment: float
    pilots: int
    track_days_per_pilot: int
    track_days_g2: int
    track_days_reserve: int
    weeks_per_quarter: tuple[float, ...]

    def __post_init__(self) -> None:
        _check_range("load.over_recruitment", self.over_recruitment, 0.0, 1.0)


STUDIES = ("wp13", "wp23", "wp43")


@dataclass(frozen=True)
class Schedule(_Section):
    quarters: int
    windows: dict[str, tuple[int, int]]
    sites: dict[str, tuple[str, ...]]
    milestones: dict[str, int]
    model_decision_quarter: int

    def __post_init__(self) -> None:
        _check_range("schedule.quarters", self.quarters, 1, None)
        for name in ("windows", "sites"):
            if set(getattr(self, name)) != set(STUDIES):
                raise ValueError(f"schedule.{name} needs exactly wp13, wp23 and wp43")
        for study, (first, last) in self.windows.items():
            if not 1 <= first <= last <= self.quarters:
                raise ValueError(
                    f"schedule.windows.{study} = [{first}, {last}] must satisfy "
                    f"1 <= first <= last <= {self.quarters}"
                )
        for study, sites in self.sites.items():
            if not sites:
                raise ValueError(f"schedule.sites.{study} must name at least one site")
        for name, quarter in {
            **self.milestones,
            "model_decision_quarter": self.model_decision_quarter,
        }.items():
            if not 1 <= quarter <= self.quarters:
                raise ValueError(f"schedule.{name} = {quarter} lies outside 1..{self.quarters}")

    def window_quarters(self, study: str) -> int:
        first, last = self.windows[study]
        return last - first + 1

    def n_sites(self, study: str) -> int:
        return len(self.sites[study])


@dataclass(frozen=True)
class Controller(_Section):
    s_crit_misc: float
    epsilon: float
    preview_s: float

    def __post_init__(self) -> None:
        _check_range("controller.epsilon", self.epsilon, 0.0, 1.0)
        _check_range("controller.s_crit_misc", self.s_crit_misc, 0.0, 10.0)


@dataclass(frozen=True)
class Measures(_Section):
    rating_interval_s: float
    comprehension_threshold: float


@dataclass(frozen=True)
class Safety(_Section):
    stop_misc: float


@dataclass(frozen=True)
class Planning:
    wp43: WP43
    wp23: WP23
    h1: H1
    wp13: WP13
    load: Load
    schedule: Schedule
    controller: Controller
    measures: Measures
    safety: Safety

    def as_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


_SECTIONS = {
    "wp43": WP43,
    "wp23": WP23,
    "h1": H1,
    "wp13": WP13,
    "load": Load,
    "schedule": Schedule,
    "controller": Controller,
    "measures": Measures,
    "safety": Safety,
}


def load_planning(path: Path | None = None) -> Planning:
    """Read and validate the planning values."""
    with open(path or PLANNING_FILE, "rb") as fh:
        raw = tomllib.load(fh)
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"unknown sections {sorted(unknown)}")
    return Planning(**{k: cls.from_table(raw[k]) for k, cls in _SECTIONS.items()})
