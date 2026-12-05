"""Shared style of the print figures (design analysis, vision figure, routes).

Vector PDF with TrueType fonts embedded (``pdf.fonttype = 42``), text of at
least 9 pt at the stated width, Okabe–Ito colours, thin lines, a recessive
grid and no title inside the figure. The three categorical colours below pass
the colour-vision-deficiency and contrast checks of the dataviz palette
validator on a white surface.
"""

from __future__ import annotations

CM = 1.0 / 2.54
"""Inches per centimetre."""

OKABE_ITO = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#000000",
    "grey": "#999999",
}
CATEGORICAL = (OKABE_ITO["blue"], OKABE_ITO["vermillion"], OKABE_ITO["green"])
"""Fixed order for up to three series."""

FONT_PT = 9.0


def apply_style() -> None:
    """Set matplotlib rcParams for the print figures."""
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": FONT_PT,
            "axes.titlesize": FONT_PT,
            "axes.labelsize": FONT_PT,
            "xtick.labelsize": FONT_PT,
            "ytick.labelsize": FONT_PT,
            "legend.fontsize": FONT_PT,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e5e5e5",
            "grid.linewidth": 0.5,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.5,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "svg.fonttype": "none",
        }
    )
