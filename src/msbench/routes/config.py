"""Configuration of the route library, read from ``config.toml`` (one source for all constants)."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = Path(__file__).with_name("config.toml")


@dataclass(frozen=True)
class RouteConfig:
    """Parameters of the route library. Section names of ``config.toml`` are the fields."""

    osm: dict[str, Any]
    profile: dict[str, Any]
    speed_limits_mph: dict[str, float]
    site_default_mph: dict[str, float]
    site_default: dict[str, Any]
    stops: dict[str, Any]
    provocation: dict[str, Any]
    dose: dict[str, Any]
    output: dict[str, Any]
    validation: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path | None = None) -> RouteConfig:
        """Read the packaged defaults, then overwrite single keys from ``path`` if given."""
        with open(DEFAULT_CONFIG, "rb") as fh:
            data = tomllib.load(fh)
        if path is not None:
            with open(path, "rb") as fh:
                user = tomllib.load(fh)
            unknown = set(user) - {f.name for f in fields(cls)}
            if unknown:
                raise KeyError(f"unknown config sections: {sorted(unknown)}")
            for section, values in user.items():
                data[section].update(values)
        return cls(**data)

    def with_theta(self, theta: float) -> RouteConfig:
        """Copy with another provocation threshold in m/s^2."""
        return RouteConfig(**{**asdict(self), "provocation": {**self.provocation, "theta": theta}})

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
