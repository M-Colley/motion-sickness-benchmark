"""Non-inferiority power against the margin (``power_vs_margin.pdf``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..figstyle import CATEGORICAL, CM, OKABE_ITO, apply_style
from .h3 import power_ni
from .planning import Planning

WIDTH_CM = 8.5


def power_vs_margin(plan: Planning, path: Path) -> Path:
    """Power of the NI test at the planned n for three SDs and two comfort costs."""
    apply_style()
    import matplotlib.pyplot as plt

    p = plan.wp43
    margins = np.linspace(*p.margin_range, 81)
    sds = (p.sd_paired_misc_range[0], p.sd_paired_misc, p.sd_paired_misc_range[1])
    costs = ((p.comfort_cost, "-"), (p.comfort_cost_range[1], "--"))
    fig, ax = plt.subplots(figsize=(WIDTH_CM * CM, 6.0 * CM))
    for color, sd in zip(CATEGORICAL, sds, strict=True):
        for cost, style in costs:
            power = [power_ni(p.n, sd, m, cost, p.alpha_one_sided) for m in margins]
            ax.plot(margins, power, style, color=color, label=f"SD {sd:g}, cost {cost:g}")
        ax.annotate(
            f"SD {sd:g}",
            xy=(margins[-1], power_ni(p.n, sd, margins[-1], p.comfort_cost, p.alpha_one_sided)),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            color=OKABE_ITO["black"],
        )
    ax.axhline(p.power_target, color=OKABE_ITO["grey"], lw=0.8, ls=":")
    ax.set_xlabel("Non-inferiority margin (MISC points)")
    ax.set_ylabel(f"Power (n = {p.n})")
    ax.set_ylim(0, 1)
    ax.set_xlim(margins[0], margins[-1] + 0.035)
    ax.legend(loc="upper left", ncol=1, handlelength=2.2, borderaxespad=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
