"""Vision figure: one simulated journey, always-on cue against the risk-bounded controller.

The passenger has the median Oman parameters of the usable individual fits
(``results/population/individual_oman_fits.csv``) and cue efficacy 0.3. Both
runs use the same passenger, the same seed and therefore the same rating noise
(common random numbers). The numbers describe this one passenger.
Command: ``msbench figures vision``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..closedloop.environment import CueEnv, Journey, Passenger
from ..closedloop.experiment import make_policy, usable_fits
from ..design._common import write_csv
from ..figstyle import CM, OKABE_ITO, apply_style
from ..provenance import run_info, write_run_info

REPO = Path(__file__).resolve().parents[3]
FITS_CSV = REPO / "results" / "population" / "individual_oman_fits.csv"
N_TRIALS = 24
BLOCK = 3  # three calm trials, then three provoking ones, repeated
CALM_AMPLITUDE = 0.5
# The provoking amplitude lies above the 0.5 to 2.0 of the closed-loop scenarios, where this
# passenger stays below MISC 4 and needs no cue. Here an unmitigated stretch reaches MISC 5 to 6.
PROVOKING_AMPLITUDE = 4.0
EFFICACY = 0.3
WIDTH_CM, HEIGHT_CM = 17.0, 13.5


def route(n_trials: int = N_TRIALS) -> np.ndarray:
    """Amplitude per trial. A B4 route converted to per-trial amplitudes can replace this."""
    provoking = (np.arange(n_trials) // BLOCK) % 2 == 1
    return np.where(provoking, PROVOKING_AMPLITUDE, CALM_AMPLITUDE)


def median_passenger(fits_csv: Path = FITS_CSV):
    """Passenger at the median parameters of the usable fits, and the controller's prior."""
    fits = usable_fits(pd.read_csv(fits_csv))
    med = fits[["k1", "tau1", "tau2", "p"]].median()
    passenger = Passenger(
        k1=float(med.k1),
        tau1=float(med.tau1),
        tau2=float(med.tau2),
        p=float(med.p),
        efficacy=EFFICACY,
    )
    log_k1 = np.log(fits.k1.to_numpy())
    prior = (float(log_k1.mean()), float(log_k1.std(ddof=1)))
    return passenger, prior, len(fits)


def _journey(policy, passenger: Passenger, journey: Journey, seed: int):
    env = CueEnv(passenger, journey, seed=seed)
    policy.reset(journey.n_trials, seed)
    results = []
    while not env.done:
        ctx = env.context()
        results.append(env.step(policy.suggest(ctx)))
        policy.observe(ctx, results[-1])
    return results


def _latent(passenger: Passenger, journey: Journey, xs, fs: float = 1.0) -> np.ndarray:
    """True latent state at 1 Hz for the cue sequence ``xs`` (gating is off)."""
    n = round(journey.trial_s * fs)
    amp = journey.amplitude * np.maximum(passenger.remaining(np.asarray(xs), 0.0), 0.0)
    out, _ = passenger.accumulator().run(np.repeat(amp, n), fs, None)
    return np.asarray(out)


def simulate(seed: int = 0, fits_csv: Path = FITS_CSV) -> dict:
    """Run both policies. Returns the per-trial table, the latent traces and the parameters."""
    passenger, prior, n_fits = median_passenger(fits_csv)
    journey = Journey(amplitude=route())
    runs = {}
    for label, name in (("always_on", "full"), ("controller", "risk_bounded")):
        policy = make_policy(name, prior, passenger.tau1, passenger.tau2)
        runs[label] = (policy, _journey(policy, passenger, journey, seed))
    ctrl, results_c = runs["controller"][0], runs["controller"][1]
    results_a = runs["always_on"][1]
    trial_min = journey.trial_s / 60.0
    horizon = max(int(np.ceil(ctrl.preview_s / journey.trial_s)), 1)
    k = np.arange(N_TRIALS)
    table = pd.DataFrame(
        {
            "trial": k,
            "t_start_min": k * trial_min,
            "t_end_min": (k + 1) * trial_min,
            "amplitude": journey.amplitude,
            "provoking": journey.amplitude > CALM_AMPLITUDE,
            "x_always_on": [r.x for r in results_a],
            "x_controller": [r.x for r in results_c],
            "rating_always_on": [r.rating for r in results_a],
            "rating_controller": [r.rating for r in results_c],
            "misc_end_always_on": [r.true_misc for r in results_a],
            "misc_end_controller": [r.true_misc for r in results_c],
            # The level at forecast_t_min, which the figure shows, and the maximum up to then.
            "forecast_t_min": (k + horizon) * trial_min,
            "forecast_end_mean": [f["end_mean"] for f in ctrl.forecasts],
            "forecast_end_q05": [f["end_q05"] for f in ctrl.forecasts],
            "forecast_end_q95": [f["end_q95"] for f in ctrl.forecasts],
            "forecast_mean": [f["mean"] for f in ctrl.forecasts],
            "forecast_q05": [f["q05"] for f in ctrl.forecasts],
            "forecast_q95": [f["q95"] for f in ctrl.forecasts],
            "exceed_at_chosen": [
                f["exceed"][ctrl.intensities.index(f["x"])] for f in ctrl.forecasts
            ],
            "pause_task": [f["pause_task"] for f in ctrl.forecasts],
        }
    )
    latent = {
        label: _latent(passenger, journey, table[f"x_{label}"].to_numpy())
        for label in ("always_on", "controller")
    }
    step = round(journey.trial_s)
    for label in latent:  # the replay must equal the environment's trial-end values
        assert np.allclose(latent[label][step - 1 :: step], table[f"misc_end_{label}"]), label
    trace = pd.DataFrame(
        {
            "t_min": (np.arange(latent["controller"].size) + 1) / 60.0,
            "misc_always_on": latent["always_on"],
            "misc_controller": latent["controller"],
        }
    )
    params = {
        "passenger": {k: getattr(passenger, k) for k in ("k1", "tau1", "tau2", "p", "efficacy")},
        "n_usable_fits": n_fits,
        "fits_csv": (
            fits_csv.relative_to(REPO) if fits_csv.is_relative_to(REPO) else fits_csv
        ).as_posix(),
        "controller_prior_log_k1": prior,
        "n_trials": N_TRIALS,
        "trial_s": journey.trial_s,
        "calm_amplitude": CALM_AMPLITUDE,
        "provoking_amplitude": PROVOKING_AMPLITUDE,
        "s_crit": ctrl.s_crit,
        "epsilon": ctrl.epsilon,
        "preview_s": ctrl.preview_s,
        "horizon_trials": horizon,
        "n_particles": ctrl.n_particles,
        "intensities": list(ctrl.intensities),
    }
    return {"table": table, "trace": trace, "params": params}


def annotations(table: pd.DataFrame) -> dict[str, float]:
    """Numbers shown in the figure, computed from the per-trial table only."""
    saved = 100.0 * (1.0 - table.x_controller.mean() / table.x_always_on.mean())
    diff = (table.misc_end_controller - table.misc_end_always_on).mean()
    return {"cue_saved_pct": float(saved), "mean_misc_difference": float(diff)}


def _shade(ax, table: pd.DataFrame) -> None:
    stretch = (table.provoking != table.provoking.shift()).cumsum()
    for _, g in table[table.provoking].groupby(stretch[table.provoking]):
        ax.axvspan(
            g.t_start_min.iloc[0], g.t_end_min.iloc[-1], color=OKABE_ITO["sky"], alpha=0.18, lw=0
        )


def draw(sim: dict, path_stem: Path, decision_trial: int = 9) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    apply_style()
    table, trace, params = sim["table"], sim["trace"], sim["params"]
    note = annotations(table)
    ctrl_c, on_c, fc_c = OKABE_ITO["blue"], OKABE_ITO["grey"], OKABE_ITO["vermillion"]
    edges = np.r_[table.t_start_min.to_numpy(), table.t_end_min.iloc[-1]]
    fig, axes = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(WIDTH_CM * CM, HEIGHT_CM * CM),
        gridspec_kw={"height_ratios": [1, 1, 2.2], "hspace": 0.14},
    )
    a, b, c = axes
    for ax in axes:
        _shade(ax, table)
        ax.set_xlim(0, edges[-1])
        ax.set_axisbelow(True)

    a.stairs(table.amplitude, edges, color="black", lw=1.2)
    a.set_ylabel("Provocation\n(m/s$^2$)")
    a.set_ylim(0, 5.3)
    t0 = table.t_start_min[decision_trial]
    h = params["horizon_trials"] * params["trial_s"] / 60.0
    a.annotate(
        "",
        xy=(t0 + h, 4.55),
        xytext=(t0, 4.55),
        arrowprops={"arrowstyle": "|-|", "color": fc_c, "lw": 1.2, "mutation_scale": 3},
    )
    a.text(t0 + h + 0.4, 4.55, "forecast horizon at one decision", color=fc_c, va="center")

    b.stairs(table.x_always_on, edges, color=on_c, lw=2.2, label="Always on")
    b.stairs(table.x_controller, edges, color=ctrl_c, lw=1.5, label="Controller")
    b.set_ylabel("Cue intensity")
    b.set_ylim(-0.08, 1.45)
    b.set_yticks([0, 0.5, 1])
    b.legend(loc="upper left", ncol=2, borderaxespad=0.1, handlelength=1.5)

    c.plot(trace.t_min, trace.misc_always_on, color=on_c, lw=1.5)
    c.plot(trace.t_min, trace.misc_controller, color=ctrl_c, lw=1.5)
    c.plot(table.t_end_min, table.rating_always_on, "o", color=on_c, ms=3, mfc="white", mew=0.8)
    c.plot(table.t_end_min, table.rating_controller, "o", color=ctrl_c, ms=3, mew=0.8)
    mean = table.forecast_end_mean
    c.errorbar(
        table.forecast_t_min,
        mean,
        yerr=[mean - table.forecast_end_q05, table.forecast_end_q95 - mean],
        fmt="D",
        color=fc_c,
        ms=3,
        lw=1.0,
        capsize=2,
        zorder=5,
    )
    c.axhline(params["s_crit"], color="black", ls="--", lw=1.0)
    c.set_ylabel("MISC")
    c.set_ylim(0, 13)
    c.set_yticks(range(0, 11, 2))
    c.set_xlabel("Time (min)")
    c.text(0.3, params["s_crit"] + 0.15, f"$s_{{crit}}$ = {params['s_crit']:g}", va="bottom")
    txt = (
        f"Cue saved: {note['cue_saved_pct']:.0f} %\n"
        f"Mean MISC difference: {note['mean_misc_difference']:+.2f}"
    )
    c.text(
        0.99,
        0.77,
        txt,
        transform=c.transAxes,
        ha="right",
        va="top",
        bbox={"fc": "white", "ec": "#cccccc", "lw": 0.5, "pad": 3},
    )
    handles = [
        Line2D([], [], color=on_c, lw=1.5),
        Line2D([], [], color=ctrl_c, lw=1.5),
        Line2D([], [], color=on_c, marker="o", mfc="white", ls="", ms=3.5),
        Line2D([], [], color=ctrl_c, marker="o", ls="", ms=3.5),
        Line2D([], [], color=fc_c, marker="D", ls="-", ms=3.5, lw=1.0),
    ]
    labels = [
        "Latent, always on",
        "Latent, controller",
        "Rating, always on",
        "Rating, controller",
        "Trial-end forecast, 90 %",
    ]
    c.legend(
        handles, labels, loc="upper left", ncol=3, borderaxespad=0.1, handlelength=1.6,
        columnspacing=1.0,
    )  # fmt: skip
    fig.savefig(
        path_stem.with_suffix(".pdf"), metadata={"CreationDate": None, "Creator": "msbench"}
    )
    fig.savefig(path_stem.with_suffix(".png"), dpi=300, metadata={"Software": "msbench"})
    plt.close(fig)


def run(out: Path = Path("results/figures"), seed: int = 0) -> list[Path]:
    """Simulate, write the CSV files, the run record and the figure."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sim = simulate(seed)
    csv = write_csv(sim["table"], out / "vision_journey.csv")
    write_csv(sim["trace"], out / "vision_journey_latent.csv")
    stem = out / "vision_journey"
    draw(sim, stem)
    info = run_info("msbench figures vision", sim["params"], seed)
    info["annotations"] = annotations(pd.read_csv(csv))
    write_run_info(out, {"vision_journey": info})
    return [stem.with_suffix(".pdf"), stem.with_suffix(".png"), csv, out / "run_info.json"]


if __name__ == "__main__":
    print(json.dumps([str(p) for p in run()], indent=1))
