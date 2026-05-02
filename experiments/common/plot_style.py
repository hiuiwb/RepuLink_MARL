"""Shared plotting style for official RepuLink-SR figures."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

FIGSIZE = (7, 5)
FONT_SIZE = 16
FONT_WEIGHT = "bold"
DPI = 300


def configure_matplotlib() -> None:
    """Apply the official paper plotting defaults."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.figsize": FIGSIZE,
            "font.size": FONT_SIZE,
            "font.weight": FONT_WEIGHT,
            "axes.labelsize": FONT_SIZE,
            "axes.labelweight": FONT_WEIGHT,
            "axes.titlesize": FONT_SIZE,
            "axes.titleweight": FONT_WEIGHT,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(ax, *, grid: bool = True) -> None:
    """Use bold labels/ticks and a full rectangular border."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.4)
    ax.tick_params(axis="both", which="major", width=1.3, length=5)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight(FONT_WEIGHT)
        label.set_fontsize(FONT_SIZE)
    ax.xaxis.label.set_fontweight(FONT_WEIGHT)
    ax.yaxis.label.set_fontweight(FONT_WEIGHT)
    ax.title.set_fontweight(FONT_WEIGHT)
    if grid:
        ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.35)


def style_legend(legend) -> None:
    """Make legend text match the official bold plotting style."""
    if legend is None:
        return
    for text in legend.get_texts():
        text.set_fontsize(FONT_SIZE)
        text.set_fontweight(FONT_WEIGHT)


def make_figure(*, grid: bool = True):
    """Create a figure and styled axes using official defaults."""
    configure_matplotlib()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    style_axes(ax, grid=grid)
    return fig, ax


def annotate_points(
    ax,
    x: Sequence[float],
    y: Sequence[float],
    labels: Optional[Iterable[str]] = None,
    *,
    offset: tuple[float, float] = (6, 6),
) -> None:
    """Annotate selected special points, such as optima or thresholds."""
    if labels is None:
        labels = ["" for _ in x]
    for xi, yi, label in zip(x, y, labels):
        ax.scatter([xi], [yi], s=70, zorder=5)
        if label:
            ax.annotate(
                label,
                (xi, yi),
                textcoords="offset points",
                xytext=offset,
                fontsize=FONT_SIZE,
                fontweight=FONT_WEIGHT,
            )


def save_figure(fig, path: str | Path) -> None:
    """Save with tight layout and official DPI."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=DPI)
