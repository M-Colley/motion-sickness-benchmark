"""Static figures of the benchmark results.

Colours follow a palette validated for colour-vision deficiency. Blue marks
models, orange marks the second series, and neutral grey marks baselines and
references. Text is always drawn in ink colours. Every figure has a table
counterpart in the CSV files it is drawn from.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .report import ranked

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
NEUTRAL = "#8a8983"

DATASET_LABEL = {
    "atdoms": "ATDOMS (simulator, MISC)",
    "reuten_cues": "Sled cues (MISC)",
    "ludicrous_speed": "Ludicrous Speed (car, MISC)",
    "hold_me_tight": "Hold me tight (car, FMS)",
    "agulhas_winter2022": "SA Agulhas II (ship, illness 0 to 3)",
}


def _style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK_2,
            "text.color": INK,
            "xtick.color": INK_2,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "x",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "legend.frameon": False,
        }
    )


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def _left_out(path: Path, reason: str) -> None:
    """Say why a figure is missing although its result table exists."""
    print(f"{path.name} left out: {reason}", file=sys.stderr)


def plot_leaderboard(
    summary: pd.DataFrame, dataset: str, protocol: str, path: Path, top: int = 12
) -> Path:
    """Dot plot of the out-of-sample RMSE with bootstrap intervals, best on top."""
    import matplotlib.pyplot as plt

    _style()
    g = ranked(summary[(summary.dataset == dataset) & (summary.protocol == protocol)], "rmse")
    if "same_as" in g:
        g = g[g.same_as.fillna("") == ""]  # one dot per set of identical predictions
    always = g[g.family.isin(["baseline", "automl"])]
    keep = pd.concat([g.head(top), always]).drop_duplicates("entrant")
    keep = ranked(keep, "rmse").iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 0.3 * len(keep) + 1.1))
    y = np.arange(len(keep))
    is_base = (keep.family == "baseline").to_numpy()
    is_automl = (keep.family == "automl").to_numpy()
    colours = np.where(is_base, NEUTRAL, np.where(is_automl, ORANGE, BLUE))
    ax.hlines(y, keep.rmse_lo, keep.rmse_hi, color=colours, linewidth=1.6)
    ax.scatter(keep.rmse, y, s=42, c=colours, zorder=3, edgecolor=SURFACE, linewidth=1.2)
    names = keep.entrant.str.replace("|", "  |  ", regex=False)
    partial = "  (n = " + keep.n_participants.astype(str) + ")"
    ax.set_yticks(y, names.where(~keep.partial, names + partial))
    for yi, value in zip(y, keep.rmse, strict=True):
        ax.annotate(f"{value:.2f}", (keep.rmse_hi.max(), yi), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK_2)  # fmt: skip
    ax.set_xlabel("RMSE on held-out participants (rating points), 95 % bootstrap interval")
    ax.set_title(f"{DATASET_LABEL.get(dataset, dataset)}: protocol {protocol}")
    ax.scatter([], [], s=42, c=BLUE, label="model")
    ax.scatter([], [], s=42, c=NEUTRAL, label="baseline")
    if is_automl.any():
        ax.scatter([], [], s=42, c=ORANGE, label="AutoGluon")
    fig.legend(loc="lower right", ncols=3, bbox_to_anchor=(0.98, -0.06))
    ax.tick_params(length=0)
    return _save(fig, path)


def plot_personalisation(summary: pd.DataFrame, path: Path) -> Path | None:
    """Error relative to the clock baseline: model choice versus a personal gain.

    A dataset needs scores of the clock under ``lopo`` and ``personal``. Without
    any such dataset there is no figure.
    """
    import matplotlib.pyplot as plt

    _style()
    rows = []
    summary = summary[summary.family != "automl"]  # "best model" means a model or baseline
    for dataset, g in summary.groupby("dataset", sort=False):
        lopo = g[g.protocol == "lopo"]
        personal = g[g.protocol == "personal"]
        clock, clock_personal = (t.rmse[t.entrant == "baseline_clock"] for t in (lopo, personal))
        if clock.empty or clock_personal.empty:
            continue
        ref = float(clock.iloc[0])
        best, best_personal = (ranked(t, "rmse").iloc[0] for t in (lopo, personal))
        rows.append(
            {
                "dataset": dataset,
                "clock": 1.0,
                "best_model": best.rmse / ref,
                "clock_personal": float(clock_personal.iloc[0]) / ref,
                "best_personal": best_personal.rmse / ref,
            }
        )
    if not rows:
        _left_out(path, "no dataset has lopo and personal scores of baseline_clock")
        return None
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.6, 0.62 * len(table) + 1.5))
    y = np.arange(len(table))[::-1]
    ax.hlines(y + 0.14, table.best_model, 1.0, color=NEUTRAL, linewidth=1.6)
    ax.hlines(y - 0.14, table.best_personal, table.clock_personal, color=BLUE, linewidth=1.6)
    kw = dict(zorder=3, edgecolor=SURFACE, linewidth=1.2, s=52)
    ax.scatter(table.clock, y + 0.14, c=NEUTRAL, marker="o", label="clock, group level", **kw)
    ax.scatter(table.best_model, y + 0.14, c=NEUTRAL, marker="D", label="best model, group level",
               **kw)  # fmt: skip
    ax.scatter(table.clock_personal, y - 0.14, c=BLUE, marker="o",
               label="clock with personal gain", **kw)  # fmt: skip
    ax.scatter(table.best_personal, y - 0.14, c=BLUE, marker="D",
               label="best model with personal gain", **kw)  # fmt: skip
    for yi, row in zip(y, table.itertuples(), strict=True):
        ax.annotate(f"{row.best_personal:.2f}", (row.best_personal, yi - 0.14), xytext=(-8, 0),
                    textcoords="offset points", va="center", ha="right", color=INK_2)  # fmt: skip
        ax.annotate(f"{row.best_model:.2f}", (row.best_model, yi + 0.14), xytext=(-8, 0),
                    textcoords="offset points", va="center", ha="right", color=INK_2)  # fmt: skip
    ax.set_yticks(y, [DATASET_LABEL.get(d, d) for d in table.dataset])
    ax.set_xlabel("RMSE relative to the clock baseline without personal information")
    ax.set_xlim(min(0.5, table.best_personal.min() - 0.08), 1.04)
    ax.set_title("A personal gain lowers the error more than the choice of model")
    fig.legend(loc="lower center", ncols=2, bbox_to_anchor=(0.55, -0.16))
    ax.tick_params(length=0)
    return _save(fig, path)


def plot_forecast(
    forecast: pd.DataFrame, path: Path, entrant: str = "oman_power|exposure"
) -> Path | None:
    """Forecast error against horizon for one fixed entrant and for persistence.

    The model forecast is the current rating plus the predicted change, with a
    personal gain updated from the ratings of the running session. Without
    forecasts of the entrant there is no figure.
    """
    import matplotlib.pyplot as plt

    _style()
    forecast = forecast[forecast.entrant == entrant]
    if forecast.empty:
        _left_out(path, f"no forecasts of {entrant}")
        return None
    scored = set(forecast.dataset)
    datasets = [d for d in DATASET_LABEL if d in scored] + sorted(scored - set(DATASET_LABEL))
    fig, axes = plt.subplots(1, len(datasets), figsize=(2.5 * len(datasets), 2.7), squeeze=False)
    for ax, dataset in zip(axes[0], datasets, strict=True):
        g = forecast[forecast.dataset == dataset].sort_values("horizon")
        minutes = g.horizon.to_numpy() / 60.0
        for col, colour, label, shift in (
            ("mae_persistence", ORANGE, "persistence (current rating)", -0.12),
            ("mae_anchored", BLUE, "accumulator with personal gain", 0.12),
        ):
            err = [g[col] - g[f"{col}_lo"], g[f"{col}_hi"] - g[col]]
            ax.errorbar(
                minutes + shift,
                g[col],
                yerr=err,
                color=colour,
                linewidth=2,
                marker="o",
                markersize=6,
                elinewidth=1.2,
                label=label,
            )
        name, _, detail = DATASET_LABEL.get(dataset, dataset).partition(" (")
        ax.set_title(f"{name}\n({detail}" if detail else name, fontsize=8.5)
        ax.set_xticks(minutes)
        ax.set_ylim(0, None)
        ax.grid(axis="y")
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("horizon (min)")
        ax.tick_params(length=0)
    axes[0][0].set_ylabel("mean absolute error\n(rating points)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.17))
    fig.subplots_adjust(wspace=0.32)
    return _save(fig, path)


POLICY_LABEL = {
    "none": "no cue",
    "full": "full cue",
    "half": "half intensity",
    "random": "random intensity",
    "bo_level": "BO, cost level",
    "dbo_level": "dbo-torch, cost level",
    "bo_increment": "BO, cost increment",
    "dbo_increment": "dbo-torch, cost increment",
    "state_gp": "state-conditioned GP",
    "greybox": "mechanistic learner, 5-trial look-ahead",
    "greybox_no_transfer": "mechanistic learner, wide prior",
    "greybox_plan": "mechanistic learner, plans to journey end",
    "greybox_design": "mechanistic learner, 6 designed trials first",
    "greybox_probe": "on-off contrast throughout",
}
_REFERENCE_POLICIES = ("none", "full", "half", "random", "greybox_probe")


def plot_closedloop(summary: pd.DataFrame, path: Path) -> Path:
    """Regret per trial of each policy, one panel per scenario."""
    import matplotlib.pyplot as plt

    _style()
    scenarios = list(dict.fromkeys(summary.scenario))
    order = summary.groupby("policy").regret_per_trial.mean().sort_values(ascending=False).index
    fig, axes = plt.subplots(
        1, len(scenarios), figsize=(2.15 * len(scenarios) + 2.4, 0.3 * len(order) + 1.2),
        sharey=True, squeeze=False,
    )  # fmt: skip
    y = np.arange(len(order))
    for ax, scenario in zip(axes[0], scenarios, strict=True):
        g = summary[summary.scenario == scenario].set_index("policy").reindex(order)
        colours = [NEUTRAL if p in _REFERENCE_POLICIES else BLUE for p in order]
        ax.hlines(y, g.regret_per_trial_lo, g.regret_per_trial_hi, color=colours, linewidth=1.6)
        ax.scatter(g.regret_per_trial, y, s=36, c=colours, zorder=3, edgecolor=SURFACE,
                   linewidth=1.1)  # fmt: skip
        ax.set_title(scenario, fontsize=9)
        ax.set_xlim(0, None)
        ax.tick_params(length=0)
    axes[0][0].set_yticks(y, [POLICY_LABEL.get(p, p) for p in order])
    axes[0][0].scatter([], [], s=36, c=BLUE, label="learning policy")
    axes[0][0].scatter([], [], s=36, c=NEUTRAL, label="fixed policy")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncols=2, bbox_to_anchor=(0.99, -0.08))
    fig.supxlabel(
        "regret per trial against the clairvoyant reference (rating-equivalent units)",
        fontsize=9, color=INK_2,
    )  # fmt: skip
    return _save(fig, path)


def make_figures(results: Path, out: Path | None = None) -> list[Path]:
    """Draw every figure for which the result tables exist and hold its entrants."""
    results = Path(results)
    out = Path(out) if out is not None else results / "figures"
    made = []
    summary_path = results / "prediction" / "summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        made.append(plot_personalisation(summary, out / "personalisation.png"))
        for dataset in dict.fromkeys(summary.dataset[summary.protocol == "lopo"]):
            made.append(
                plot_leaderboard(summary, dataset, "lopo", out / f"leaderboard_{dataset}_lopo.png")
            )
    forecast_path = results / "prediction" / "forecast_summary.csv"
    if forecast_path.exists():
        made.append(plot_forecast(pd.read_csv(forecast_path), out / "forecast.png"))
    closed_path = results / "closedloop" / "summary.csv"
    if closed_path.exists():
        made.append(plot_closedloop(pd.read_csv(closed_path), out / "closedloop.png"))
    return [path for path in made if path is not None]
