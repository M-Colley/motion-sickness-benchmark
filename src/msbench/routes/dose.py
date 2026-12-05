"""Provocation and predicted sickness of a planned drive.

Provocation is the centred 60 s moving RMS of the band-passed horizontal acceleration. The
band-pass (0.05 to 0.5 Hz, ``scipy.signal.butter`` and ``sosfiltfilt``) keeps the
frequencies at which lateral and fore-aft acceleration provoke sickness and removes the
constant acceleration of a long bend. A stretch is provoking where the RMS reaches
``theta``. Calm gaps shorter than ``merge_gap_s`` are merged, and provoking stretches
shorter than ``min_stretch_s`` are dropped.

Predicted MISC comes from two msmodels models with fixed population parameters: a leaky
dose of the horizontally weighted acceleration (gain set in ``config.toml``, not fitted)
and the subjective vertical conflict model with the published group parameters
(``svc_kotian2025_am0_misc``). Both are predictions for a typical passenger without cue.

This module needs only numpy, scipy, pandas and msmodels.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
from msmodels import Motion, get_model
from msmodels.accumulators import LeakyDose
from msmodels.base import Scale
from msmodels.drives import WeightedAcceleration
from scipy import signal
from scipy.ndimage import uniform_filter1d

from .config import RouteConfig


def bandpass(x: np.ndarray, fs: float, cfg: RouteConfig) -> np.ndarray:
    """Zero-phase Butterworth band-pass of the provocation band."""
    p = cfg.provocation
    sos = signal.butter(
        p["bandpass_order"], p["bandpass_hz"], btype="bandpass", fs=fs, output="sos"
    )
    return signal.sosfiltfilt(sos, np.asarray(x, dtype=float))


def moving_rms(ax_bp: np.ndarray, ay_bp: np.ndarray, fs: float, window_s: float) -> np.ndarray:
    """Centred moving RMS of the horizontal acceleration, ``sqrt(mean(ax^2 + ay^2))``."""
    size = max(round(window_s * fs), 1)
    power = uniform_filter1d(ax_bp**2 + ay_bp**2, size=size, mode="nearest")
    return np.sqrt(np.maximum(power, 0.0))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index intervals ``[i0, i1)`` where ``mask`` is true."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def provoking_mask(
    rms: np.ndarray, fs: float, theta: float, merge_gap_s: float, min_stretch_s: float
) -> np.ndarray:
    """Samples where ``rms >= theta`` after merging short calm gaps and dropping short stretches."""
    mask = np.asarray(rms) >= theta
    runs = _runs(mask)
    for (_, end), (start, _) in itertools.pairwise(runs):
        if (start - end) / fs < merge_gap_s:
            mask[end:start] = True
    for i0, i1 in _runs(mask):
        if (i1 - i0) / fs < min_stretch_s:
            mask[i0:i1] = False
    return mask


def stretches(mask: np.ndarray, fs: float) -> list[tuple[float, float]]:
    """Start and end time in seconds of every provoking stretch."""
    return [(i0 / fs, i1 / fs) for i0, i1 in _runs(mask)]


def analyse(
    ax: np.ndarray, ay: np.ndarray, fs: float, cfg: RouteConfig, theta: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Moving RMS of the band-passed horizontal acceleration and the provoking mask."""
    p = cfg.provocation
    rms = moving_rms(bandpass(ax, fs, cfg), bandpass(ay, fs, cfg), fs, p["rms_window_s"])
    th = p["theta"] if theta is None else theta
    return rms, provoking_mask(rms, fs, th, p["merge_gap_s"], p["min_stretch_s"])


def predict_misc(motion: Motion, cfg: RouteConfig) -> tuple[np.ndarray, np.ndarray]:
    """Predicted MISC over the drive: leaky dose and conflict model, population parameters."""
    d = cfg.dose
    leaky = dataclasses.replace(
        get_model("netdose_forstberg2000"),
        drive_stage=WeightedAcceleration(weighting=d["leaky_weighting"], axes=d["leaky_axes"]),
        accumulator=LeakyDose(gain=d["leaky_gain"], tau=d["leaky_tau_s"], scale=Scale.MISC),
    )
    conflict = get_model(d["conflict_preset"])
    return leaky.predict(motion).sickness, conflict.predict(motion).sickness


def trial_amplitudes(
    route_profile,
    trial_s: float = 120.0,
    *,
    amplitude: bool = False,
    cfg: RouteConfig | None = None,
) -> np.ndarray:
    """Acceleration amplitude of a route for each trial window, in m/s^2.

    The route is cut into consecutive windows of ``trial_s`` seconds from its start. For
    each window the function returns the RMS of the band-passed horizontal acceleration,
    ``sqrt(mean(ax_bp^2 + ay_bp^2))``. The band-pass is applied once to the whole route,
    so window edges do not create filter transients. A last window shorter than
    ``trial_s`` is kept when it covers at least ``min_partial_trial`` of a trial
    (``config.toml``), otherwise it is dropped.

    These values feed ``msbench.closedloop.environment.Journey`` as per-trial provocation.
    The closed-loop track defines amplitude as the amplitude of a sinusoid with equal
    power, which is ``sqrt(2)`` times the RMS. Pass ``amplitude=True`` for that value.

    Parameters
    ----------
    route_profile : a ``Route`` from ``load_route``, or a DataFrame with columns ``t_s``,
        ``ax`` and ``ay`` on a uniform time base.
    trial_s : trial length in seconds.
    amplitude : return the equal-power sinusoid amplitude instead of the RMS.

    Returns
    -------
    One value per trial, shape ``(n_trials,)``.
    """
    cfg = RouteConfig.load() if cfg is None else cfg
    frame = getattr(route_profile, "frame", route_profile)
    t = frame["t_s"].to_numpy(dtype=float)
    fs = 1.0 / float(np.median(np.diff(t)))
    ax_bp = bandpass(frame["ax"].to_numpy(dtype=float), fs, cfg)
    ay_bp = bandpass(frame["ay"].to_numpy(dtype=float), fs, cfg)
    power = ax_bp**2 + ay_bp**2
    n_win = max(round(trial_s * fs), 1)
    full, rest = divmod(power.size, n_win)
    out = [float(np.sqrt(power[i * n_win : (i + 1) * n_win].mean())) for i in range(full)]
    if rest >= cfg.provocation["min_partial_trial"] * n_win:
        out.append(float(np.sqrt(power[full * n_win :].mean())))
    arr = np.asarray(out)
    return arr * np.sqrt(2.0) if amplitude else arr
