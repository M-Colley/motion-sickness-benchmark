"""Planning values from published studies.

A paper reports group means and a test statistic. A power analysis needs the SD of the
paired difference. These functions derive it from the reported numbers.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats


def paired_sd(means: Sequence[float], n: int, f: float) -> float:
    """SD of the difference between two conditions, from a repeated-measures ANOVA.

    ``means`` are the condition means, ``n`` is the number of participants and ``f`` the
    F statistic of the condition. The error mean square is ``n * var(means) / f``, and the
    difference of two conditions has twice this variance.
    """
    if len(means) < 2 or n < 2 or f <= 0.0:
        raise ValueError("paired_sd needs two or more means, n >= 2 and f > 0")
    return float(np.sqrt(2.0 * n * np.var(means, ddof=1) / f))


def chance_gain_of_best(k: int, sd_paired: float) -> float:
    """Distance of the lowest of ``k`` ratings below their mean when all conditions are equal.

    A study that rates ``k`` conditions once per person and reports each person's best
    condition finds this gain without any effect. ``sd_paired`` is the SD of the difference
    between two conditions.
    """
    if k < 2:
        raise ValueError("chance_gain_of_best needs k >= 2")
    lowest = stats.order_statistic(stats.Normal(), r=1, n=k)
    return float(-lowest.mean() * sd_paired / np.sqrt(2.0))
