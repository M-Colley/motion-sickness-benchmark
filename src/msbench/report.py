"""Leaderboard generation from the result tables."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from .dataset import available_datasets

PROTOCOL_TEXT = {
    "lopo": (
        "Leave-one-participant-out. Group parameters come from the other participants. "
        "The held-out participant is predicted without any personal information."
    ),
    "personal": (
        "Leave-one-participant-out for the group parameters, plus one personal gain "
        "estimated from the held-out participant's other sessions. Participants with a "
        "single session are not scored. The personal gain is not counted in `k`."
    ),
}


def _ranked(g: pd.DataFrame, col: str, ascending: bool = True) -> pd.DataFrame:
    """Entrants in the order of ``col``, those that cover all participants first.

    An entrant covers fewer participants if its input was not recorded for all of them.
    Mean scores over different participants are not comparable.
    """
    partial = g.n_participants < g.n_participants.max()
    by = ["partial", col, "entrant"]
    return g.assign(partial=partial).sort_values(by, ascending=[True, ascending, True])


def _clock_and_best(ranked: pd.DataFrame, protocol: str) -> dict[str, float | str]:
    """Errors of the clock and of the best entrant under a protocol, as far as they ran."""
    out = {}
    clock = ranked.rmse[ranked.entrant == "baseline_clock"]
    if not clock.empty:
        out[f"clock_{protocol}"] = float(clock.iloc[0])
    if not ranked.empty:
        out[f"best_{protocol}"] = float(ranked.rmse.iloc[0])
        out[f"best_{protocol}_entrant"] = ranked.entrant.iloc[0]
    return out


def key_numbers(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per dataset with the comparisons that the documentation quotes.

    ``model_gain`` is the relative RMSE reduction of the best entrant over the
    clock baseline when nothing is known about the person. ``personal_gain``
    is the further reduction from the best group-level entrant to the best
    entrant with a personal gain. The two errors cover different people if
    someone has a single session, because ``personal`` does not score them.
    Forecast columns compare the best model forecast (plain or anchored on the
    current rating) with persistence.

    "Best" ranges over the models and baselines that cover all participants of
    a table. Persistence is the one of the selected entrant, because entrants can
    cover different sessions. The AutoML baseline is reported in its own columns
    (``automl_lopo``, ``automl_personal``), so that the model comparisons do not
    change meaning when it runs. A run can hold a part of the entrants and
    protocols. The columns that need a missing one are left out.
    """
    automl = tables["summary"][tables["summary"].family == "automl"]
    summary = tables["summary"][tables["summary"].family != "automl"]
    forecast = tables.get("forecast_summary")
    if forecast is not None:
        forecast = forecast[forecast.family != "automl"]
    rows, without_clock = [], []
    for dataset, g in summary.groupby("dataset", sort=False):
        row = {"dataset": dataset, "n_participants": int(g.n_participants.max())}
        row |= _clock_and_best(_ranked(g[g.protocol == "lopo"], "rmse"), "lopo")
        if "clock_lopo" in row:
            row["model_gain"] = 1.0 - row["best_lopo"] / row["clock_lopo"]
        else:
            without_clock.append(dataset)
        for protocol in ("lopo", "personal"):
            a = automl[(automl.dataset == dataset) & (automl.protocol == protocol)]
            if not a.empty:
                row[f"automl_{protocol}"] = float(a.rmse.iloc[0])
        row |= _clock_and_best(_ranked(g[g.protocol == "personal"], "rmse"), "personal")
        if "best_personal" in row and "best_lopo" in row:
            row["personal_gain"] = 1.0 - row["best_personal"] / row["best_lopo"]
        if forecast is not None:
            f = forecast[forecast.dataset == dataset]
            for horizon, fh in f.groupby("horizon"):
                tag = f"{int(horizon / 60)}min"
                fh = fh.assign(
                    error=fh[["mae", "mae_anchored"]].min(axis=1),
                    auc=fh[["onset_auc", "onset_auc_anchored"]].max(axis=1),
                )
                best = _ranked(fh, "error").iloc[0]
                detector = _ranked(fh, "auc", ascending=False).iloc[0]
                row |= {
                    f"forecast_mae_{tag}": best.error,
                    f"persistence_mae_{tag}": best.mae_persistence,
                    f"forecast_gain_{tag}": 1.0 - best.error / best.mae_persistence,
                    f"onset_auc_{tag}": detector.auc,
                    f"onset_auc_persistence_{tag}": detector.onset_auc_persistence,
                }
        rows.append(row)
    if without_clock:
        print(
            f"key numbers: no lopo score of baseline_clock on {', '.join(without_clock)}, "
            "columns that need it are left out",
            file=sys.stderr,
        )
    return pd.DataFrame(rows)


def _num(value: float, digits: int = 2, signed: bool = False) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return "0.00" if text in ("+0.00", "-0.00") else text


def _fmt(row: pd.Series, col: str, digits: int = 2, signed: bool = False) -> str:
    if col not in row or pd.isna(row[col]):
        return "n/a"
    lo, hi = row.get(f"{col}_lo"), row.get(f"{col}_hi")
    if lo is None or pd.isna(lo):
        return _num(row[col], digits, signed)
    return (
        f"{_num(row[col], digits, signed)} [{_num(lo, digits, signed)}, {_num(hi, digits, signed)}]"
    )


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _span(values: pd.Series) -> str:
    """The common value, or the range if the entrants differ."""
    low, high = _num(values.min()), _num(values.max())
    return low if low == high else f"{low} to {high}"


def _merged(g: pd.DataFrame, sort: str) -> list[tuple[pd.Series, list[str]]]:
    """Rows in rank order, entrants with identical predictions folded into one row."""
    g = _ranked(g, sort)
    same = g["same_as"].fillna("") if "same_as" in g else pd.Series("", index=g.index)
    out = []
    for _, r in g[same == ""].iterrows():
        names = [r.entrant, *g.loc[same == r.entrant, "entrant"]]
        out.append((r, names))
    return out


def _names(names: list[str]) -> str:
    # GitHub splits table cells at every unescaped pipe, also inside code spans,
    # and the structure entrants are named source|accumulator.
    return "<br>".join("`" + n.replace("|", r"\|") + "`" for n in names)


def _top(r: pd.Series) -> str:
    """ "yes" unless the paired interval of the difference to the best lies above zero."""
    lo = r.get("d_best_lo")
    return "yes" if lo is not None and not pd.isna(lo) and lo <= 0.0 else ""


def _k(r: pd.Series) -> str:
    k = int(r.n_group_params)
    return "n/a" if k < 0 else str(k)


INTRO = (
    "Generated by `msbench run`. Every table holds out one participant at a time. `n` is "
    "the number of participants on whom an entrant is scored. It is lower for an entrant "
    "whose input was not recorded for all of them. Mean errors over different participants "
    "are not comparable. The entrants that cover all participants of a table therefore "
    "come first and the others follow, each group in the order of its error. RMSE and MAE "
    "are in units of the rating scale, averaged over participants, with 95 % bootstrap "
    "intervals over participants. "
    "**Δ clock** is the paired difference in RMSE to `baseline_clock` on the participants "
    "of the entrant (negative is better), with a bootstrap interval of the per-participant "
    "differences. Because the comparison is paired, its interval is much narrower than the "
    "overlap of two RMSE intervals suggests. "
    "**Top group** marks the entrants whose paired difference to the best entrant, the "
    "first of the table, has an interval that includes zero: the data do not separate them "
    "from the best. The order inside the top group is not reliable. An entrant with fewer "
    "participants also gets the mark if its interval lies below zero. "
    "Entrants with identical predictions share one row (for example "
    "`baseline_exposure_time` and `power_time|exposure`, which are the same model). "
    "Skill is 1 minus the ratio of the mean squared error to that of predicting the "
    "training mean. `k` is the number of parameters estimated on the training "
    "participants; for `autogluon_tabular` (AutoGluon-Tabular on the same inputs, see "
    "`src/msbench/automl.py`) it is not defined."
)


def write_leaderboard(tables: dict[str, pd.DataFrame], path: Path) -> str:
    """Write a Markdown leaderboard and return its text."""
    parts = ["# Leaderboard", "", INTRO, ""]
    summary = tables.get("summary")
    datasets = available_datasets()
    if summary is not None:
        scored = list(dict.fromkeys(summary.dataset))
        missing = [d for d in datasets if d not in scored and not d.startswith("synthetic")]
        if missing:
            parts += [
                "Installed but not scored in these tables: "
                + ", ".join(f"`{d}`" for d in missing)
                + ".",
                "",
            ]
        for dname, dsum in summary.groupby("dataset", sort=False):
            info = datasets[dname].info if dname in datasets else None
            parts.append(f"## {dname}")
            if info is not None:
                step = "" if info.sim_step == 1.0 else f" Simulation step: {info.sim_step:g} s."
                parts += [
                    "",
                    f"{info.title}. {info.setting}. Scale: {info.rating_scale}. "
                    f"Input level: {info.level}. Licence: {info.licence}.{step}",
                ]
            for pname, psum in dsum.groupby("protocol", sort=False):
                n = int(psum.n_participants.max())
                parts += [
                    "",
                    f"### Protocol: {pname} ({n} participants)",
                    "",
                    PROTOCOL_TEXT.get(pname, ""),
                    "",
                ]
                rows = [
                    [
                        str(i + 1),
                        _names(names),
                        r.family,
                        _k(r),
                        str(int(r.n_participants)),
                        _fmt(r, "rmse"),
                        _fmt(r, "d_ref", signed=True),
                        _top(r),
                        _num(r.mae),
                        _num(r.r),
                        _num(r.skill),
                    ]
                    for i, (r, names) in enumerate(_merged(psum, "rmse"))
                ]
                parts.append(
                    _table(
                        [
                            "#",
                            "entrant",
                            "family",
                            "k",
                            "n",
                            "RMSE",
                            "Δ clock",
                            "top group",
                            "MAE",
                            "r",
                            "skill",
                        ],
                        rows,
                    )
                )
    forecast = tables.get("forecast_summary")
    if forecast is not None:
        parts += [
            "",
            "## Forecasting",
            "",
            "Group parameters come from the other participants. A personal gain is updated "
            "from the ratings of the running session up to the present, and the rating a "
            "fixed horizon ahead is predicted. The anchored forecast adds the predicted "
            "change to the current rating; it is the forecast that the README quotes. "
            "**Δ persistence** is the paired difference in MAE between the anchored "
            "forecast and persistence (the current rating) on the same forecast pairs; "
            "negative means the forecast is better. The gain-scaled forecast predicts the "
            "level directly. Onset AUC scores the anchored forecast as a detector of a "
            "rating of 4 or more at the horizon, given a current rating below 4.",
        ]
        for (dname, horizon), g in forecast.groupby(["dataset", "horizon"], sort=False):
            differs = g[["mae_persistence", "onset_auc_persistence"]].round(2).nunique().max() > 1
            parts += [
                "",
                f"### {dname}, horizon {horizon / 60:.0f} min "
                f"({int(g.n_participants.max())} participants)",
                "",
                f"Persistence: MAE {_span(g.mae_persistence)}, "
                f"onset AUC {_span(g.onset_auc_persistence)}"
                + (" (entrants cover different sessions)." if differs else "."),
                "",
            ]
            rows = [
                [
                    str(i + 1),
                    _names(names),
                    str(int(r.n_participants)),
                    _fmt(r, "mae_anchored"),
                    _fmt(r, "d_ref", signed=True),
                    _top(r),
                    _num(r.mae),
                    _num(r.onset_auc_anchored),
                ]
                for i, (r, names) in enumerate(_merged(g, "mae_anchored"))
            ]
            parts.append(
                _table(
                    [
                        "#",
                        "entrant",
                        "n",
                        "MAE anchored",
                        "Δ persistence",
                        "top group",
                        "MAE gain-scaled",
                        "onset AUC",
                    ],
                    rows,
                )
            )
    text = "\n".join(parts) + "\n"
    Path(path).write_text(text, encoding="utf-8")
    return text
