"""Route library: planned speed, acceleration, provocation and dose of real routes.

``msbench routes build`` plans each candidate route on OpenStreetMap data and writes one
CSV, GeoJSON and PDF per route. ``msbench routes validate`` compares a recorded drive with
the plan. The functions for using a built route (``load_route``, ``preview``,
``time_to_next_provoking``, ``trial_amplitudes``) need only the core dependencies. Building
and validating need the ``routes`` extra: ``pip install "motion-sickness-benchmark[routes]"``.
"""

from __future__ import annotations

import importlib

from .dose import trial_amplitudes
from .preview import Route, load_route, preview, time_to_next_provoking

__all__ = ["Route", "load_route", "preview", "time_to_next_provoking", "trial_amplitudes"]

EXTRAS = ("osmnx", "geopandas", "shapely", "pyproj", "matplotlib", "yaml")
PACKAGES = ("osmnx", "geopandas", "shapely", "pyproj")
"""Distributions that the run records of the routes name in addition."""


def require_extras() -> None:
    """Exit with an install hint if an optional dependency of the route builder is missing."""
    missing = []
    for name in EXTRAS:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append("pyyaml" if name == "yaml" else name)
    if missing:
        raise SystemExit(
            f"msbench routes needs the optional packages {', '.join(missing)}. "
            'Install them with: pip install "motion-sickness-benchmark[routes]"'
        )
