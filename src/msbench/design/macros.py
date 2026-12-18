"""LaTeX macros with the planning numbers of the proposal.

``numbers.tex`` defines one ``\\newcommand`` per number. Macro names use
letters only, so that LaTeX accepts them without ``\\csname``.
"""

from __future__ import annotations

import re
from pathlib import Path

MACRO_NAME = re.compile(r"^[A-Za-z]+$")

REQUIRED = (
    "powerNI",
    "powerNIhighSD",
    "powerSup",
    "powerJoint",
    "nPlanned",
    "marginNI",
    "costSim",
    "sdPaired",
    "sdPairedHigh",
    "gonePowerPass",
    "gonePowerNull",
    "gonePowerLowSD",
    "hOnePrecision",
    "hOneEvents",
    "loadJourneys",
    "loadParticipants",
    "loadSessions",
    "loadParticipantsOver",
    "loadDriverDays",
    "loadTrackDays",
    "projectMonths",
    "projectQuarters",
    "loadPeakUcl",
    "loadPeakUclTight",
    "loadPeakGlasgow",
    "loadPeakGlasgowTight",
    "loadPeakTrial",
    "loadPeakTrialTight",
)


def _fmt(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def build_macros(values: dict[str, float]) -> dict[str, tuple[str, str]]:
    """Macro name to (formatted value, comment) from the collected key values."""
    v = values
    return {
        "powerNI": (_fmt(v["h3.power_ni_t"], 2), "H3 non-inferiority power, paired t test"),
        "powerNInormal": (_fmt(v["h3.power_ni_normal"], 2), "same, normal approximation"),
        "powerNIhighSD": (_fmt(v["h3.power_ni_high_sd_t"], 2), "same at the high SD"),
        "powerNIhighCost": (_fmt(v["h3.power_ni_high_cost_t"], 2), "same at the high cost"),
        "powerSup": (_fmt(v["h3.power_sup_t"], 2), "reading-speed superiority power"),
        "powerJoint": (_fmt(v["h3.power_joint_independent_t"], 2), "joint H3 power"),
        "nPlanned": (str(int(v["plan.wp43.n"])), "WP4.3 sample size"),
        "nMarginTight": (str(int(v["h3.n_required_margin0.3"])), "n for margin 0.3"),
        "marginNI": (f"{v['plan.wp43.margin']:g}", "non-inferiority margin, MISC points"),
        "costSim": (f"{v['plan.wp43.comfort_cost']:g}", "comfort cost of the controller"),
        "sdPaired": (_fmt(v["plan.wp43.sd_paired_misc"], 1), "SD of the paired difference"),
        "sdPairedHigh": (f"{v['plan.wp43.sd_paired_high']:g}", "high SD of the paired difference"),
        "gonePowerPass": (_fmt(v["g1.pass_power"], 2), "G1 pass power, design SD_pc"),
        "gonePowerNull": (_fmt(v["g1.no_benefit_power"], 2), "G1 no-benefit power, SD_pc 0"),
        "gonePowerLowSD": (_fmt(v["g1.pass_power_low_sd"], 2), "G1 pass power, low SD_day"),
        "gonePowerNullLowSD": (
            _fmt(v["g1.no_benefit_power_low_sd"], 2),
            "G1 no-benefit power, low SD_day",
        ),
        "hOnePrecision": (_fmt(v["h1.half_width_pooled_p"], 2), "H1 half-width, pooled onsets"),
        "hOnePrecisionHeldOut": (
            _fmt(v["h1.half_width_held_out_p"], 2),
            "H1 half-width, held-out onsets",
        ),
        "hOneEvents": (str(round(v["h1.onsets_pooled"])), "expected onsets, pooled"),
        "loadJourneys": (str(int(v["load.journeys"])), "road journeys"),
        "loadParticipants": (str(int(v["load.participants"])), "participants"),
        "loadSessions": (str(int(v["load.sessions"])), "sessions with over-recruitment"),
        "loadParticipantsOver": (
            str(round(v["load.participants_over_recruited"])),
            "participants with over-recruitment",
        ),
        "loadDriverDays": (str(round(v["load.driver_days_road"])), "driver days, public roads"),
        "loadDriverDaysTotal": (str(round(v["load.driver_days_total"])), "driver days with track"),
        "loadTrackDays": (str(int(v["load.track_days"])), "track days"),
        "projectMonths": (str(int(v["plan.schedule.months"])), "project duration, months"),
        "projectQuarters": (str(int(v["plan.schedule.quarters"])), "project duration, quarters"),
        "loadPeakUcl": (
            _fmt(v["load.peak_site_ucl_13wk"], 1),
            "driving days per week at UCL, quarters of 13 weeks (WP1.3 and WP2.3 overlap)",
        ),
        "loadPeakUclTight": (
            _fmt(v["load.peak_site_ucl_11wk"], 1),
            "same, quarters of 11 working weeks",
        ),
        "loadPeakGlasgow": (
            _fmt(v["load.peak_site_glasgow_13wk"], 1),
            "driving days per week at Glasgow (peak in WP4.3), quarters of 13 weeks",
        ),
        "loadPeakGlasgowTight": (
            _fmt(v["load.peak_site_glasgow_11wk"], 1),
            "same, quarters of 11 working weeks",
        ),
        "loadPeakTrial": (
            _fmt(v["load.peak_wp43_13wk"], 1),
            "driving days per site and week in WP4.3, quarters of 13 weeks",
        ),
        "loadPeakTrialTight": (
            _fmt(v["load.peak_wp43_11wk"], 1),
            "same, quarters of 11 working weeks",
        ),
    }


def write_numbers_tex(values: dict[str, float], path: Path) -> Path:
    macros = build_macros(values)
    missing = [m for m in REQUIRED if m not in macros]
    bad = [m for m in macros if not MACRO_NAME.match(m)]
    if missing or bad:
        raise ValueError(f"missing macros {missing}, invalid names {bad}")
    lines = [
        "% Generated by `msbench design all`. Do not edit; rerun the command.",
        "% Every value comes from src/msbench/design/planning.toml and results/design.",
    ]
    for name, (value, comment) in macros.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}} % {comment}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def macro_names(path: Path) -> list[str]:
    """Names defined in a numbers.tex file."""
    return re.findall(r"\\newcommand\{\\([^}]*)\}", path.read_text())
