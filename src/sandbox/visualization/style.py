"""Figure style and saving shared by every plot in the project (pipeline and experiments)."""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

SURFACE, INK, INK_MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
# Categorical slots 1-3 of the reference palette (validated for all pairs, light mode)
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a")


def style_axes(ax):
    """Recessive grid and axes, no top/right spines."""
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_MUTED)
    ax.grid(True, color=INK_MUTED, alpha=0.12, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    return ax


def label_axes(ax, xlabel=None, ylabel=None, title=None):
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_MUTED)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    return ax


def new_figure(nrows=1, ncols=1, figsize=None, **kwargs):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=SURFACE, squeeze=False, **kwargs)
    for ax in np.ravel(axes):
        style_axes(ax)
    return fig, axes


def save_figure(fig, path) -> Path:
    """Save (creating the directory; `.png` if no image extension is given) and close the figure."""
    path = Path(path)
    if path.suffix.lower() not in (".png", ".pdf", ".svg"):
        path = path.with_name(path.name + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path
