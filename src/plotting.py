"""Plot helpers that enforce the project's figure rules.

Rules (apply to every figure in this project):
  1. One chart per row: figures are stacked vertically, never 2-3 charts side by side.
  2. Every bar / point / cell shows its exact value on the figure.
  3. All titles, axes and legends are in English.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .config import FIG_DIR

PALETTE = ["#1C3AA9", "#2185C5", "#FF9715", "#F20253", "#00B050", "#7030A0", "#7F7F7F"]


def setup():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "axes.titleweight": "bold",
        "axes.titlesize": 13, "axes.labelsize": 11, "legend.fontsize": 9,
    })


def vfig(n: int = 1, height: float = 4.5, width: float = 11):
    """n charts stacked vertically (n rows x 1 column)."""
    fig, axes = plt.subplots(n, 1, figsize=(width, height * n), squeeze=False)
    return fig, axes[:, 0]


def save(fig, name: str):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.show()


def barh_labeled(ax, labels, values, fmt="{:.2f}", color=PALETTE[1], xerr=None, title="", xlabel=""):
    """Horizontal bars with the exact value written at the end of each bar."""
    if len(values) == 0:
        ax.text(0.5, 0.5, "No items to show", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return None
    y = np.arange(len(labels))
    bars = ax.barh(y, values, color=color, xerr=xerr, capsize=3)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    texts = [fmt.format(v) if xerr is None else (fmt + " ± " + fmt).format(v, e)
             for v, e in zip(values, xerr if xerr is not None else values)]
    ax.bar_label(bars, labels=texts, padding=4, fontsize=9)
    hi = np.nanmax(np.asarray(values) + (np.asarray(xerr) if xerr is not None else 0))
    ax.set_xlim(min(0, np.nanmin(values) * 1.1), hi * 1.22 if hi > 0 else 1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    return bars


def bar_labeled(ax, labels, values, fmt="{:.2f}", color=PALETTE[1], yerr=None, title="", ylabel="",
                rotate=0):
    """Vertical bars with the exact value written above each bar."""
    if len(values) == 0:
        ax.text(0.5, 0.5, "No items to show", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return None
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=color, yerr=yerr, capsize=3)
    ax.set_xticks(x, labels, rotation=rotate, ha="right" if rotate else "center")
    texts = [fmt.format(v) if yerr is None else (fmt + "\n± " + fmt).format(v, e)
             for v, e in zip(values, yerr if yerr is not None else values)]
    ax.bar_label(bars, labels=texts, padding=3, fontsize=9)
    hi = np.nanmax(np.asarray(values) + (np.asarray(yerr) if yerr is not None else 0))
    ax.set_ylim(min(0, np.nanmin(values) * 1.1), hi * 1.18 if hi > 0 else 1)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    return bars


def line_labeled(ax, x, y, label=None, fmt="{:.3f}", color=PALETTE[0], marker="o", offset=8,
                 band=None, ls="-"):
    """Line with markers; every point is annotated with its exact y value.

    band: optional (low, high) arrays drawn as a shaded +-1 SD area.
    """
    ax.plot(x, y, marker=marker, color=color, label=label, ls=ls)
    if band is not None:
        ax.fill_between(x, band[0], band[1], color=color, alpha=0.15)
    for xi, yi in zip(x, y):
        ax.annotate(fmt.format(yi), (xi, yi), textcoords="offset points", xytext=(0, offset),
                    ha="center", fontsize=8, color=color)


def heatmap_labeled(ax, data, fmt=".2f", cmap="Blues", title="", cbar=True, annot_size=8, **kw):
    sns.heatmap(data, annot=True, fmt=fmt, cmap=cmap, ax=ax, cbar=cbar,
                annot_kws={"size": annot_size}, linewidths=0.4, linecolor="white", **kw)
    ax.set_title(title)


def grouped_barh(ax, labels, series: dict, fmt="{:.3f}", colors=None, title="", xlabel="", xlim=None,
                 legend_below=True):
    """Grouped horizontal bars (one group per label, one bar per series) with exact value labels.
    The legend is placed below the axes so that it never covers a bar."""
    n = len(series)
    colors = colors or PALETTE
    h = 0.8 / n
    y = np.arange(len(labels))
    for j, (name, vals) in enumerate(series.items()):
        bars = ax.barh(y - 0.4 + h * (j + 0.5), vals, height=h, color=colors[j % len(colors)], label=name)
        ax.bar_label(bars, labels=[fmt.format(v) for v in vals], padding=3, fontsize=8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    if legend_below:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=min(n, 4))
    else:
        ax.legend()
