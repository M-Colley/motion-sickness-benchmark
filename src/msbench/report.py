"""Leaderboard generation from the result tables."""

from __future__ import annotations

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


def key_numbers(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per dataset with the comparisons that the documentation quotes.

    ``model_gain`` is the relative RMSE reduction of the best entrant over the
    clock baseline when nothing is known about the person. ``personal_gain``
    is the further reduction from the best group-level entrant to the best
    entrant with a personal gain. Forecast columns compare the best model
    forecast (plain or anchored on the current rating) with persistence.

    "Best" ranges over the models and baselines. The AutoML baseline is reported
    in its own columns (``automl_lopo``, ``automl_personal``), so that the model
    comparisons do not change meaning when it runs.
    """
    automl = tables["summary"][tables["summary"].family == "automl"]
    summary = tables["summary"][tables["summary"].family != "automl"]
    forecast = tables.get("forecast_summary")
    if forecast is not None:
        forecast = forecast[forecast.family != "automl"]
    rows = []
    for dataset, g in summary.groupby("dataset", sort=False):
        lopo = g[g.protocol == "lopo"].sort_values("rmse")
        personal = g[g.protocol == "personal"].sort_values("rmse")
        clock = float(lopo[lopo.entrant == "baseline_clock"].rmse.iloc[0])
        row = {
            "dataset": dataset,
            "n_participants": int(lopo.n_participants.max()),
            "clock_lopo": clock,
            "best_lopo": float(lopo.rmse.iloc[0]),
            "best_lopo_entrant": lopo.entrant.iloc[0],
            "model_gain": 1.0 - float(lopo.rmse.iloc[0]) / clock,
        }
        for protocol in ("lopo", "personal"):
            a = automl[(automl.dataset == dataset) & (automl.protocol == protocol)]
            if not a.empty:
                row[f"automl_{protocol}"] = float(a.rmse.iloc[0])
        if not personal.empty:
            row |= {
                "clock_personal": float(
                    personal[personal.entrant == "baseline_clock"].rmse.iloc[0]
                ),
                "best_personal": float(personal.rmse.iloc[0]),
                "best_personal_entrant": personal.entrant.iloc[0],
                "personal_gain": 1.0 - float(personal.rmse.iloc[0]) / float(lopo.rmse.iloc[0]),
            }
        if forecast is not None:
            f = forecast[forecast.dataset == dataset]
            for horizon, fh in f.groupby("horizon"):
                tag = f"{int(horizon / 60)}min"
                best = float(fh[["mae", "mae_anchored"]].min().min())
                pers = float(fh.mae_persistence.iloc[0])
                row |= {
                    f"forecast_mae_{tag}": best,
                    f"persistence_mae_{tag}": pers,
                    f"forecast_gain_{tag}": 1.0 - best / pers,
                    f"onset_auc_{tag}": float(fh[["onset_auc", "onset_auc_anchored"]].max().max()),
                    f"onset_auc_persistence_{tag}": float(fh.onset_auc_persistence.iloc[0]),
                }
        rows.append(row)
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


def _merged(g: pd.DataFrame, sort: str) -> list[tuple[pd.Series, list[str]]]:
    """Rows in rank order, entrants with identical predictions folded into one row."""
    g = g.sort_values([sort, "entrant"])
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
    """ "yes" if the paired interval of the difference to the best includes zero."""
    lo = r.get("d_best_lo")
    return "yes" if lo is not None and not pd.isna(lo) and lo <= 0.0 else ""


def _k(r: pd.Series) -> str:
    k = int(r.n_group_params)
    return "n/a" if k < 0 else str(k)


INTRO = (
    "Generated by `msbench run`. Every table holds out one participant at a time, and "
    "all entrants of a table are scored on the same held-out participants. RMSE and MAE "
    "are in units of the rating scale, averaged over participants, with 95 % bootstrap "
    "intervals over participants. "
    "**Δ clock** is the paired difference in RMSE to `baseline_clock` (negative is "
    "better), with a bootstrap interval of the per-participant differences. Because the "
    "comparison is paired, its interval is much narrower than the overlap of two RMSE "
    "intervals suggests. "
    "**Top group** marks the entrants whose paired difference to the best entrant has an "
    "interval that includes zero: the data do not separate them from the best. The order "
    "inside the top group is not reliable. "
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
            pers = g.mae_persistence.round(2)
            pers_text = (
                f"{pers.iloc[0]:.2f}"
                if pers.nunique() == 1
                else f"{pers.min():.2f} to {pers.max():.2f} (entrants cover different sessions)"
            )
            parts += [
                "",
                f"### {dname}, horizon {horizon / 60:.0f} min "
                f"({int(g.n_participants.max())} participants)",
                "",
                f"Persistence: MAE {pers_text}, onset AUC {g.onset_auc_persistence.iloc[0]:.2f}.",
                "",
            ]
            rows = [
                [
                    str(i + 1),
                    _names(names),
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
