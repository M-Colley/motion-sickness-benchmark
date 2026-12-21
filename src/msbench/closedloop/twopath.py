"""Exact one-trial update of the Oman two-path dynamics under a constant drive.

The closed-loop studies hold the drive ``d`` constant within a trial. The two filters
of ``msmodels.accumulators.OmanPower`` are linear in their states, and the fast path is
driven by ``d * u_s``. After a trial of ``n`` samples the slow state ``z_s`` is therefore
linear in ``z_s`` and ``d``, and the fast state ``z_f`` is linear in ``z_f``,
``d * z_s`` and ``d ** 2``. ``TrialMap`` holds the matrices of these maps. One call of
``advance`` replaces two filter runs over ``n`` samples and returns the same values up
to rounding, for any number of passengers, plans or parameter samples at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .policies import _lag2_sos


def _companion(sos: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """State matrix, input vector and feedthrough of one transposed direct form II section."""
    (b0, b1, b2, _, a1, a2) = sos[0]
    return np.array([[-a1, 1.0], [-a2, 0.0]]), np.array([b1 - a1 * b0, b2 - a2 * b0]), float(b0)


@dataclass(frozen=True, eq=False)
class TrialMap:
    """One trial of ``n`` samples at unit fast-path gain. States have shape ``(..., 2)``."""

    slow_state: np.ndarray
    slow_drive: np.ndarray
    fast_state: np.ndarray
    fast_cross: np.ndarray
    fast_drive: np.ndarray
    out_slow: tuple[np.ndarray, float]
    out_fast: tuple[np.ndarray, np.ndarray, float]

    def advance(self, zs: np.ndarray, zf: np.ndarray, drive: np.ndarray):
        """Slow and unit-gain fast path at the end of the trial, and both new states.

        ``drive`` broadcasts against the leading axes of ``zs`` and ``zf``.
        """
        d = np.asarray(drive, dtype=float)
        d1, d2 = d[..., None], np.square(d)
        g, h = self.out_slow
        f0, g0, q0 = self.out_fast
        u_s = zs @ g + h * d
        u_f = zf @ f0 + d * (zs @ g0) + q0 * d2
        zs_new = zs @ self.slow_state.T + d1 * self.slow_drive
        zf_new = (
            zf @ self.fast_state.T + d1 * (zs @ self.fast_cross.T) + d2[..., None] * self.fast_drive
        )
        return u_s, u_f, zs_new, zf_new


@lru_cache(maxsize=256)
def trial_map(tau_slow: float, tau_fast: float, fs: float, n: int) -> TrialMap:
    """Maps for a trial of ``n`` samples at ``fs`` Hz, slow-path gain 1 and fast-path gain 1."""
    a_s, b_s, d_s = _companion(_lag2_sos(tau_slow, fs))
    a_f, b_f, d_f = _companion(_lag2_sos(tau_fast, fs))
    p, r = np.eye(2), np.zeros(2)  # z_s = p z_s0 + r d
    f, c, q = np.eye(2), np.zeros((2, 2)), np.zeros(2)  # z_f = f z_f0 + d c z_s0 + q d^2
    for _ in range(n):
        g, h = p[0].copy(), float(r[0] + d_s)  # u_s = g z_s0 + h d
        out_fast = (f[0].copy(), c[0] + d_f * g, float(q[0] + d_f * h))
        f, c, q = a_f @ f, a_f @ c + np.outer(b_f, g), a_f @ q + b_f * h
        p, r = a_s @ p, a_s @ r + b_s
    return TrialMap(p, r, f, c, q, (g, h), out_fast)
