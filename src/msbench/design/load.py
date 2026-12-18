"""Road load of the three road studies.

Sessions are journeys times one plus the over-recruitment share, rounded up.
One session holds one journey, and a driving day holds
``sessions_per_day`` sessions. Driver days and technician days on public
roads equal the driving days. Track days cover two days per pilot, the G2
track days and a reserve; they count as driver days.

The study windows and sites come from ``[schedule]`` in ``planning.toml``.
A study spreads its driving days evenly over its sites and over the weeks of
its window. ``peak_table`` gives the rate per study. ``site_quarter_table``
adds the rates of all studies that run at a site in the same quarter, so that
it shows the overlap of WP1.3 and WP2.3 at UCL. ``site_peaks`` gives the
maximum per site and where it occurs. Each table covers quarters of 13 and of
11 working weeks.
"""

from __future__ import annotations

import math

import pandas as pd

from .planning import Planning


def study_journeys(plan: Planning) -> dict[str, int]:
    return {
        "wp13": plan.wp13.n * plan.wp13.journeys,
        "wp23": plan.wp23.n * plan.wp23.journeys,
        "wp43": plan.wp43.n * len(plan.wp43.arms),
    }


def study_participants(plan: Planning) -> dict[str, int]:
    return {"wp13": plan.wp13.n, "wp23": plan.wp23.n, "wp43": plan.wp43.n}


def totals(plan: Planning) -> dict[str, float]:
    ld = plan.load
    journeys = sum(study_journeys(plan).values())
    participants = sum(study_participants(plan).values())
    sessions = math.ceil(journeys * (1.0 + ld.over_recruitment) - 1e-9)
    driving_days = sessions / ld.sessions_per_day
    track_days = ld.track_days_per_pilot * ld.pilots + ld.track_days_g2 + ld.track_days_reserve
    return {
        "journeys": journeys,
        "participants": participants,
        "sessions": sessions,
        "participants_over_recruited": participants * (1.0 + ld.over_recruitment),
        "driver_days_road": driving_days,
        "technician_days_road": driving_days,
        "track_days": track_days,
        "driver_days_total": driving_days + track_days,
        "session_hours": sessions * ld.session_h,
    }


def peak_table(plan: Planning) -> pd.DataFrame:
    """Driving days per site and week of each study window."""
    ld, sc = plan.load, plan.schedule
    rows = []
    for study, journeys in study_journeys(plan).items():
        sessions = journeys * (1.0 + ld.over_recruitment)
        days = sessions / ld.sessions_per_day
        n_sites = sc.n_sites(study)
        per_site = days / n_sites
        first, last = sc.windows[study]
        for weeks in ld.weeks_per_quarter:
            window_weeks = sc.window_quarters(study) * weeks
            rows.append(
                {
                    "study": study,
                    "journeys": journeys,
                    "sessions": sessions,
                    "driving_days": days,
                    "sites": n_sites,
                    "driving_days_per_site": per_site,
                    "window_quarters": sc.window_quarters(study),
                    "first_quarter": first,
                    "last_quarter": last,
                    "weeks_per_quarter": weeks,
                    "days_per_site_per_week": per_site / window_weeks,
                }
            )
    return pd.DataFrame(rows)


def site_quarter_table(plan: Planning) -> pd.DataFrame:
    """Driving days per week for each site and quarter, summed over the studies there."""
    ld, sc = plan.load, plan.schedule
    journeys = study_journeys(plan)
    per_site = {
        s: journeys[s] * (1.0 + ld.over_recruitment) / ld.sessions_per_day / sc.n_sites(s)
        for s in journeys
    }
    sites = sorted({site for names in sc.sites.values() for site in names})
    rows = []
    for site in sites:
        for weeks in ld.weeks_per_quarter:
            for quarter in range(1, sc.quarters + 1):
                active = [
                    s
                    for s in journeys
                    if site in sc.sites[s] and sc.windows[s][0] <= quarter <= sc.windows[s][1]
                ]
                rows.append(
                    {
                        "site": site,
                        "quarter": quarter,
                        "weeks_per_quarter": weeks,
                        "days_per_week": sum(
                            per_site[s] / (sc.window_quarters(s) * weeks) for s in active
                        ),
                        "studies": "+".join(active),
                    }
                )
    return pd.DataFrame(rows)


def _quarter_label(quarters: list[int]) -> str:
    first, last = min(quarters), max(quarters)
    return f"Q{first}" if first == last else f"Q{first} to Q{last}"


def site_peaks(plan: Planning) -> pd.DataFrame:
    """Peak driving days per week for each site, with the quarters where it occurs."""
    table = site_quarter_table(plan)
    rows = []
    for (site, weeks), g in table.groupby(["site", "weeks_per_quarter"], sort=False):
        peak = g.days_per_week.max()
        at = g.loc[g.days_per_week >= peak - 1e-9, "quarter"].tolist()
        rows.append(
            {
                "site": site,
                "weeks_per_quarter": weeks,
                "peak_days_per_week": peak,
                "quarters": _quarter_label(at),
            }
        )
    return pd.DataFrame(rows)


def load_table(plan: Planning) -> pd.DataFrame:
    """Totals and peaks in one long table (``quantity``, ``value``)."""
    rows = [{"quantity": k, "value": v} for k, v in totals(plan).items()]
    for _, r in peak_table(plan).iterrows():
        rows.append(
            {
                "quantity": f"peak_{r.study}_{int(r.weeks_per_quarter)}wk",
                "value": r.days_per_site_per_week,
            }
        )
    for _, r in site_peaks(plan).iterrows():
        rows.append(
            {
                "quantity": f"peak_site_{r.site}_{int(r.weeks_per_quarter)}wk",
                "value": r.peak_days_per_week,
            }
        )
    return pd.DataFrame(rows)
