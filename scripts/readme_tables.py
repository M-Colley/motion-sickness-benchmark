"""Write the result tables of README.md from the files in results/.

A table is found by its header row, and the rows below it are replaced. Run this script after
``scripts/rerun_results.py``. The numbers in the text have to be checked by hand.

    python scripts/readme_tables.py           # update README.md
    python scripts/readme_tables.py --check   # exit code 1 if a table differs
"""

import argparse
import re
import sys
from collections.abc import Iterator
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCALES = {
    "atdoms": "MISC",
    "reuten_cues": "MISC",
    "ludicrous_speed": "MISC",
    "hold_me_tight": "FMS",
    "agulhas_winter2022": "illness 0 to 3",
}
Rows = Iterator[list[str]]


def fix(value: float, digits: int = 2) -> str:
    """Fixed number of decimals. The decimal value of the CSV file is rounded, halves up."""
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def percent(share: float) -> str:
    """Whole per cent, and one decimal below 1 %."""
    small = fix(100 * share, 1)
    return small if 0 < float(small) < 1 else fix(100 * share, 0)


def level() -> Rows:
    keys = pd.read_csv(RESULTS / "prediction/key_numbers.csv", index_col="dataset")
    for name, scale in SCALES.items():
        k = keys.loc[name]
        yield [
            f"`{name}` ({scale})",
            fix(k.clock_lopo),
            f"{fix(k.best_lopo)} (-{percent(k.model_gain)} %)".replace("(-0 %)", "(0 %)"),
            f"{fix(k.best_personal)} (-{percent(k.personal_gain)} % further)",
        ]


def automl() -> Rows:
    keys = pd.read_csv(RESULTS / "prediction/key_numbers.csv", index_col="dataset")
    scores = pd.read_csv(RESULTS / "prediction/summary.csv")
    scores = scores.set_index(["dataset", "protocol", "entrant"]).sort_index()
    for name in SCALES:
        row = [f"`{name}`"]
        for protocol in ("lopo", "personal"):
            table = scores.loc[name, protocol]
            ag, model = (
                table.loc[e]
                for e in ("autogluon_tabular", keys.loc[name, f"best_{protocol}_entrant"])
            )
            # The file holds differences to the best entrant, which is one of these two.
            sign, d = (1, ag) if model.d_best == 0 else (-1, model)
            lo, hi = sorted((sign * d.d_best_lo, sign * d.d_best_hi))
            interval = f"{sign * d.d_best:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            row += [fix(model.rmse), f"{fix(ag.rmse)} ({interval})"]
        yield row


def forecast() -> Rows:
    f = pd.read_csv(RESULTS / "prediction/forecast_summary.csv")
    f = f[f["entrant"] == "oman_power|exposure"].set_index(["dataset", "horizon"])
    for name in ("atdoms", "reuten_cues", "hold_me_tight", "ludicrous_speed"):
        cells = (f.loc[name, h] for h in (120, 300, 600))
        yield [f"`{name}`", *(f"{fix(c.mae_anchored)} vs {fix(c.mae_persistence)}" for c in cells)]


def closed_loop() -> Rows:
    labels = {
        "greybox_plan": "mechanistic learner, plans to journey end",
        "half": "fixed half intensity",
        "bo_increment": "BO on cost increment",
        "state_gp": "state-conditioned GP",
        "dbo_increment": "dbo-torch on cost increment",
        "bo_level": "BO on cost level",
        "random": "random intensity",
        "dbo_level": "dbo-torch on cost level",
        "none": "no cue",
        "full": "full cue",
    }
    s = pd.read_csv(RESULTS / "closedloop/summary.csv", keep_default_na=False)
    wide = s.pivot(index="policy", columns="scenario", values="regret_per_trial").astype(float)
    wide = wide.loc[list(labels), ["base", "strong", "marginal", "gated", "long"]]
    wide["mean"] = wide.mean(axis=1)
    for policy, row in wide.sort_values("mean").iterrows():
        yield [labels[policy], *(fix(v) for v in row)]


def arms() -> Rows:
    labels = {
        "leaky_dose": "leaky dose",
        "oman_hill": "OmanHill",
        "svc_hill_lag2": "Hill-lag2",
        "oman": "Oman (the controller's own)",
    }
    for route in ("mixed", "planned"):
        s = pd.read_csv(
            RESULTS / f"crossmodel_arms_{route}_d0.4/summary.csv", index_col="generator"
        )
        for generator, label in labels.items():
            g = s.loc[generator]
            cells = [
                f"{100 * g[f'{arm}_benefit_kept']:.0f} / {100 * g[f'{arm}_cue_saved']:.0f} %"
                for arm in ("controller", "on_off", "matched", "reactive", "risk_rule")
            ]
            yield [f"`{route}`", label, fix(g.none_misc - g.full_misc), *cells]


def reproduction() -> Rows:
    peak_ucl = "peak driving days per week at UCL (Q3 to Q5), quarters of 13 weeks"
    peak_trial = "peak driving days per site and week in WP4.3 (Q8 to Q9), quarters of 13 weeks"
    labels = {
        "h3.power_ni_t": "H3 non-inferiority power, t test",
        "h3.power_ni_normal": "same, normal approximation",
        "h3.power_ni_high_sd_t": "same at SD 1.29, t test",
        "h3.power_ni_high_sd_normal": "same at SD 1.29, normal",
        "h3.power_sup_t": "reading-speed superiority power",
        "h3.power_joint_independent_t": "joint H3 power, independent outcomes",
        "h3.n_required_margin0.4": "n for power 0.80, margin 0.4",
        "h3.n_required_margin0.3": "n for power 0.80, margin 0.3",
        "h3.n_required_margin0.2": "n for power 0.80, margin 0.2",
        "h3.power_ni_high_cost_t": "non-inferiority power at cost 0.20",
        "h1.half_width_pooled_p": "H1 half-width, 52 onsets, p 0.5",
        "h1.half_width_pooled_p_alt": "same, p 0.7",
        "h1.half_width_held_out_p": "H1 half-width, 20 onsets, p 0.5",
        "h1.half_width_held_out_p_alt": "same, p 0.7",
        "g1.pass_power": "G1 pass power, SD_day 0.44, SD_pc 0.4",
        "g1.no_benefit_power": "G1 no-benefit power, SD_day 0.44, SD_pc 0",
        "g1.pass_power_low_sd": "G1 pass power, SD_day 0.3",
        "g1.no_benefit_power_low_sd": "G1 no-benefit power, SD_day 0.3",
        "load.journeys": "road journeys",
        "load.participants": "participants",
        "load.sessions": "sessions",
        "load.participants_over_recruited": "participants with over-recruitment",
        "load.driver_days_road": "driver days, public roads",
        "load.technician_days_road": "technician days, public roads",
        "load.driver_days_total": "driver days with track",
        "load.track_days": "track days",
        "load.peak_site_ucl_13wk": peak_ucl,
        "load.peak_site_ucl_11wk": "same, 11 working weeks",
        "load.peak_wp43_13wk": peak_trial,
        "load.peak_wp43_11wk": "same, 11 working weeks",
    }
    for r in pd.read_csv(RESULTS / "design/reproduction.csv").itertuples():
        expected, obtained = (
            fix(v, 0 if float(v).is_integer() else 3) for v in (r.expected, r.obtained)
        )
        yield [
            labels[r.quantity],
            expected,
            f"±{r.tolerance:g}",
            obtained,
            "yes" if r.reproduced else "**no**",
        ]


def _replicates(folder: str) -> pd.Series:
    table = pd.read_csv(RESULTS / folder / "replicates_summary.csv")
    return table.set_index(["study", "quantity"])["mean"]


VS_NONE, VS_ALWAYS = "forecast_driven_vs_no_cue", "forecast_driven_vs_always_on"
EARLY_ERROR = "conflict_vs_{}_mae_10min_reject"


def simulated_tests() -> Rows:
    plan = pd.read_csv(RESULTS / "design/reproduction.csv", index_col="quantity")["expected"]
    tests = [
        ("H3: both co-primary tests", "h3", "h3.power_joint_independent_t"),
        ("H3a: MISC, non-inferiority to the always-on cue", "ni_reject", "h3.power_ni_t"),
        (
            "H3b: comprehension-weighted reading speed above the always-on cue",
            "sup_reject",
            "h3.power_sup_t",
        ),
        ("Words per minute above the always-on cue", f"{VS_ALWAYS}_wpm_reject", None),
        (
            "Productive travel time (last five answers) above no cue",
            f"{VS_NONE}_productive_min_reject",
            None,
        ),
        (
            "Time before the first MISC rating of 4 above no cue",
            f"{VS_NONE}_symptom_free_min_reject",
            None,
        ),
        ("Journey-mean MISC below no cue", f"{VS_NONE}_misc_reject", None),
        ("Words read on the journey above no cue", f"{VS_NONE}_words_reject", None),
    ]
    mean = _replicates("design")
    for label, quantity, planned in tests:
        shares = (mean[f"trial_{route}", quantity] for route in ("alternating", "planned"))
        yield [label, "" if planned is None else fix(plan[planned]), *map(fix, shares)]
    for label, quantity in (
        ("H1 as registered (share of warned onsets)", "h1"),
        (
            "Forecast error 10 min ahead below the current rating",
            EARLY_ERROR.format("current_rating"),
        ),
        ("Forecast error 10 min ahead below elapsed time", EARLY_ERROR.format("elapsed_time")),
    ):
        yield [label, "", fix(mean["forecast", quantity]), ""]


def fewer_sick() -> Rows:
    tables = [_replicates(f"design/two_studies/rate_{r}") for r in ("0", "-0.3", "-0.6")]
    for label, study, quantity in (
        ("Journey-mean MISC without a cue", "trial_alternating", "no_cue_misc"),
        (
            "Share of journeys without a cue that reach MISC 4",
            "trial_alternating",
            "no_cue_onset",
        ),
        (
            "Share of journeys without a cue that reach MISC 6",
            "trial_alternating",
            "no_cue_strong",
        ),
        (
            "H1: forecast error 10 min ahead below the current rating",
            "forecast",
            EARLY_ERROR.format("current_rating"),
        ),
        (
            "H1: forecast error 10 min ahead below elapsed time",
            "forecast",
            EARLY_ERROR.format("elapsed_time"),
        ),
        (
            "H2: time before the first MISC rating of 4 above no cue",
            "trial_alternating",
            f"{VS_NONE}_symptom_free_min_reject",
        ),
        ("Journey-mean MISC below no cue", "trial_alternating", f"{VS_NONE}_misc_reject"),
        (
            "H3: words per minute above the always-on cue",
            "trial_alternating",
            f"{VS_ALWAYS}_wpm_reject",
        ),
    ):
        yield [label, *(fix(t[study, quantity]) for t in tables)]


def previews() -> Rows:
    folders = ["rate_0", "preview_100", "preview_160"]
    trials = [
        pd.read_csv(RESULTS / f"design/two_studies/{f}/replicates_trial_alternating.csv")
        for f in folders
    ]
    saved = (1.0 - t["forecast_driven_cue"].mean() / t["always_on_cue"].mean() for t in trials)
    yield ["Cue saved against always on", *(f"{fix(100 * s, 0)} %" for s in saved)]
    h2, h3 = f"{VS_NONE}_symptom_free_min_reject", f"{VS_ALWAYS}_wpm_reject"
    for label, columns in (
        ("H2: time before the first MISC rating of 4 above no cue", [h2]),
        ("Journey-mean MISC below no cue", [f"{VS_NONE}_misc_reject"]),
        ("H3: words per minute above the always-on cue", [h3]),
        ("H2 and H3 together", [h2, h3]),
    ):
        yield [label, *(fix(t[columns].all(axis=1).mean()) for t in trials)]


def routes() -> Rows:
    for r in pd.read_csv(RESULTS / "routes/summary.csv").itertuples():
        yield [
            r.id,
            fix(r.length_km, 1),
            fix(r.duration_min, 0),
            str(r.n_stops),
            fix(r.share_provoking),
            fix(r.share_prov_th05),
            fix(r.share_prov_th10),
            str(r.n_prov_stretches),
            str(r.alternations),
            fix(r.rms_mean),
            fix(r.misc_leaky_end, 1),
            fix(r.misc_conflict_end, 1),
        ]


def route_screen() -> Rows:
    free = pd.read_csv(RESULTS / "routes/summary_no_stops.csv", index_col="id")
    for r in pd.read_csv(RESULTS / "routes/comparison_osrm_screen.csv").itertuples():
        f = free.loc[r.id]
        yield [
            r.id,
            fix(r.length_km_screen, 1),
            fix(r.length_km, 1),
            fix(r.model_min_screen, 0),
            fix(r.osrm_min_screen, 0),
            fix(f.duration_min, 0),
            fix(r.duration_min, 0),
            fix(r.share_provoking_screen),
            fix(f.share_provoking),
            fix(r.share_provoking),
        ]


TABLES = {
    "| dataset | clock, group level |": level,
    "| dataset | best model, group level | AutoGluon, group level |": automl,
    "| dataset | 2 min | 5 min | 10 min |": forecast,
    "| policy | base | strong |": closed_loop,
    "| route | sickness model of the passenger |": arms,
    "| Quantity | Plan | Tolerance |": reproduction,
    "| Test | plan | alternating route |": simulated_tests,
    "| Test | as fitted (0) |": fewer_sick,
    "| Preview of the rule |": previews,
    "| route | km | min | stops |": routes,
    "| route | km screen | km here |": route_screen,
}


def update(text: str) -> str:
    for head, rows in TABLES.items():
        body = "".join(f"| {' | '.join(cells)} |\n".replace("|  |", "| |") for cells in rows())
        table = re.compile(rf"(?m)^({re.escape(head)}.*\n\|[-|: ]+\|\n)(?:\|.*\n)+")
        text, n = table.subn(lambda m, body=body: m[1] + body, text)
        if n != 1:
            sys.exit(f"README.md has {n} tables with the header {head!r}")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="change nothing, fail on a difference")
    args = ap.parse_args()
    readme = ROOT / "README.md"
    old = readme.read_text(encoding="utf-8")
    new = update(old)
    changed = [line for line in new.splitlines() if line not in set(old.splitlines())]
    print("\n".join(changed) or "all tables are up to date")
    if args.check:
        sys.exit(bool(changed))
    readme.write_text(new, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
