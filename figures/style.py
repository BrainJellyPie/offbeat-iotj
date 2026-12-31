"""Common style of the figures.

The figures of the paper use the typeface Inter. Its font files (regular, italic,
medium, semibold, and bold as TTF) are not part of this package. If they are
placed in figures/fonts, they are used. Otherwise, a font of the system is used.
"""
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from offbeat.config import FIGURES, RESULTS, make_folders

for file in sorted((HERE / "fonts").glob("*.ttf")):
    font_manager.fontManager.addfont(str(file))
AVAILABLE = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Inter", "Arial", "Liberation Sans", "DejaVu Sans") if f in AVAILABLE)

WIDTH = 516 / 72.27                          # width of the text in the paper, inches
INK, STONE, MIST = "#1C2430", "#646B76", "#DADEE4"
NAVY, BLUE, TEAL, GOLD = "#1F3B63", "#41719F", "#2A736E", "#A5721F"
RUST, WINE, PLUM, OCHRE = "#AD4229", "#7C2D3E", "#5F4E82", "#875B10"
LETTER, TITLE, LABEL, TEXT = 9.6, 8.8, 8.4, 7.8   # font sizes
DOTTED, SHORT, LONG = (0, (1, 1.1)), (0, (2.2, 1.1)), (0, (4.2, 1.3))
MIXED = (0, (3.4, 1.2, 1, 1.2))

SCHEDULE = {"periodic": (NAVY, "s", MIXED), "random": (STONE, "v", DOTTED),
            "paired": (TEAL, "D", SHORT), "constant": (PLUM, "^", LONG),
            "doubling": (RUST, "o", "-")}
UNCORRECTED, NETWORK = (STONE, "v", DOTTED), (GOLD, "D", MIXED)
SEMI_PERIODIC, SEMI_DOUBLING, OFFBEAT = (NAVY, "s", LONG), (TEAL, "P", SHORT), (RUST, "o", "-")
WHITE_BOX = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=0.12)
CELLS = LinearSegmentedColormap.from_list(
    "cells", ["#A9BFD6", "#CBD8E5", "#F3EFE4", "#EBCFBC", "#DDA48E"])

mpl.rcParams.update({
    "font.family": FONT, "font.size": TEXT, "axes.labelsize": LABEL, "axes.titlesize": TITLE,
    "xtick.labelsize": TEXT, "ytick.labelsize": TEXT, "legend.fontsize": TEXT,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.65, "axes.labelpad": 1.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.55, "ytick.major.width": 0.55, "xtick.major.size": 2.2,
    "ytick.major.size": 2.2, "xtick.major.pad": 1.6, "ytick.major.pad": 1.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.45,
    "legend.frameon": False, "legend.handlelength": 1.75, "legend.handletextpad": 0.4,
    "legend.columnspacing": 0.9, "legend.labelspacing": 0.16, "legend.borderaxespad": 0.0,
    "legend.borderpad": 0.0,
})


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def main_results():
    d = read("main")
    d["kind"] = d.kind.replace("Office", "Door/motion")
    return d


def new_figure(height):
    """Figure with the width of the text and a function that adds axes at a
    position and with a size in inches."""
    figure = plt.figure(figsize=(WIDTH, height))

    def add(x, y, w, h):
        return figure.add_axes([x / WIDTH, y / height, w / WIDTH, h / height])

    return figure, add


def tint(color, share):
    return tuple(1 - share * (1 - np.array(to_rgb(color))))


def title(figure, letter, text, x, y):
    """Letter and title of a panel at a position in inches."""
    h = figure.get_size_inches()[1]
    figure.text(x / WIDTH, y / h, letter, fontsize=LETTER, fontweight="bold")
    figure.text((x + 0.125) / WIDTH, y / h, text, fontsize=TITLE, fontweight=600)


def curve(ax, x, y, style, lw=1.15, ms=4.0, label=None, z=3):
    color, marker, line = style
    ax.plot(x, y, color=color, ls=line, lw=lw, marker=marker, ms=ms, mfc=tint(color, 0.45),
            mec=color, mew=0.8, label=label, zorder=z)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=MIST, lw=0.5)
    ax.set_axisbelow(True)


def legend(ax, *args, **options):
    """Legend with a white background below the curves."""
    ax.legend(*args, **{**WHITE_BOX, **options}).set_zorder(0.9)


def interval(x, n=4000, seed=0):
    """95% confidence interval of the mean if the values are resampled."""
    rng, x = np.random.default_rng(seed), np.asarray(x)
    return np.quantile(x[rng.integers(0, len(x), (n, len(x)))].mean(1), [0.025, 0.975])


def save(figure, name):
    make_folders()
    figure.savefig(FIGURES / f"{name}.pdf")
    plt.close(figure)
    print(FIGURES / f"{name}.pdf")
