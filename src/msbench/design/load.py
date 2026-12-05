"""Road load of the three road studies.

Sessions are journeys times one plus the over-recruitment share, rounded up.
One session holds one journey, and a driving day holds
``sessions_per_day`` sessions. Driver days and technician days on public
roads equal the driving days. Track days cover two days per pilot, the G2
track days and a reserve; they count as driver days. The peak gives the
driving days per site and week inside each study window, for quarters of 13
and of 11 working weeks.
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
    """Driving days per site and week in each study window."""
    ld = plan.load
    rows = []
    for study, journeys in study_journeys(plan).items():
        sessions = journeys * (1.0 + ld.over_recruitment)
        days = sessions / ld.sessions_per_day
        per_site = days / ld.sites[study]
        for weeks in ld.weeks_per_quarter:
            window_weeks = ld.window_quarters[study] * weeks
            rows.append(
                {
                    "study": study,
                    "journeys": journeys,
                    "sessions": sessions,
                    "driving_days": days,
                    "sites": ld.sites[study],
                    "driving_days_per_site": per_site,
                    "window_quarters": ld.window_quarters[study],
                    "weeks_per_quarter": weeks,
                    "days_per_site_per_week": per_site / window_weeks,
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
    return pd.DataFrame(rows)
