"""Fig. 4: estimates for single devices with a sampling period of four median
event durations."""
import re

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from style import *
from offbeat.evaluation import median_duration, scale, signals
from offbeat.likelihood import QUANTILES

KINDS = {"Appliance": (NAVY, "o"), "Compressor": (TEAL, "s"), "Door/motion": (PLUM, "^"),
         "Activity": (GOLD, "D"), "Contact": (WINE, "v"), "EV charger": (BLUE, "P")}
SENSORS = {"DV_eletric": "Load valve", "Towers": "Dryer tower", "LPS": "Low pressure",
           "COMP": "Intake valve", "MPG": "Start signal", "Oil_level": "Oil level",
           "Caudal_impulses": "Air flow", "Pressure_switch": "Pressure sw."}
TICKS = np.array([1, 2, 5, 10, 20, 60, 120, 300, 600, 1200, 3600, 7200, 18000, 36000, 86400]) / 60


def label(name):
    """Short name of a signal."""
    words = name.split()
    if name.startswith("charger"):
        return "EV user"
    if name.startswith("school"):
        return "Badge"
    if name.startswith("MetroPT"):
        return SENSORS[words[1]]
    if "activity" in words:
        return words[-1].replace("_", " ").capitalize()
    if "door" in words or "motion" in words:
        place = ("museum" if words[0] == "museum" else "stairs" if words[0].startswith("stair")
                 else "office" if words[0][:2] in ("ac", "sc") else "home")
        return f"{'Door' if 'door' in words else 'Motion'}, {place}"
    text = re.sub(r" \d$", "", " ".join(words[1:]).replace("kitchen ", ""))
    text = re.sub(r"room \d ", "", text).capitalize()
    return {"Washing machine": "Washer", "Tv": "TV", "Hifi": "Hi-fi"}.get(text, text)


def unit(minutes):
    if minutes < 0.95:
        return f"{minutes * 60:.0f} s"
    return f"{minutes:.0f} min" if minutes < 55 else f"{minutes / 60:.0f} h"


def density(x, grid):
    return np.exp(-0.5 * ((grid[:, None] - x[None]) / 0.2) ** 2).mean(1)


def spread(quantiles):
    """Values that represent a distribution given by its quantiles."""
    return np.interp(np.linspace(0.01, 0.99, 300), QUANTILES, quantiles)


d = main_results()
d = d[d.period == 4]
data, quantiles = signals(), np.load(RESULTS / "quantiles.npz")
figure, add = new_figure(2.52)

# (a) The two signals of each type whose error is closest to the median error
ours = d[(d.schedule == "doubling") & (d.method == "OFFBEAT") & (d.repetition == 1)]
periodic = set(d[d.schedule == "periodic"].signal)
low, width, gap, height, top = 0.20, 0.703, 0.087, 0.97, 2.38
upper = low + height + 0.185
for i, (kind, (color, marker)) in enumerate(KINDS.items()):
    g = ours[(ours.kind == kind) & ours.signal.isin(periodic)]
    g = g.assign(distance=(g.duration - g.duration.median()).abs().round(9))
    names = g.sort_values("distance", kind="stable").signal.tolist()
    same = kind in ("EV charger", "Contact")
    second = next((n for n in names[1:] if same or label(n) != label(names[0])), None)
    for j, name in enumerate(n for n in (names[0], second) if n):
        ax = add(0.07 + i * (width + gap), upper if j == 0 else low, width, height)
        period = 4 * median_duration(data[name])
        start, end, _ = scale(data[name], period)
        true = np.log((end - start) * period)
        found = quantiles[f"OFFBEAT|doubling|{name}"] + np.log(period)
        counted = quantiles[f"Uncorrected|periodic|{name}"] + np.log(period)
        x0 = min(np.quantile(true, 0.03), found[0]) - 0.6
        x1 = max(np.quantile(true, 0.97), counted[-4], found[-2]) + 0.6
        x = np.linspace(x0, x1, 240)
        curves = [density(true, x), density(spread(counted), x), density(spread(found), x)]
        largest = max(c.max() for c in curves)
        ax.fill_between(x, 0, curves[0] / largest, color=tint(color, 0.34), lw=0)
        ax.plot(x, curves[1] / largest, color=STONE, lw=1.05, ls=SHORT)
        ax.plot(x, curves[2] / largest, color=RUST, lw=1.5)
        ax.plot([np.log(period)] * 2, [0, 0.13], color=INK, lw=1.6, solid_capstyle="butt")
        ax.set_xlim(x0, x1)
        ax.set_ylim(0, 1.24)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        inside = [t for t in np.log(TICKS) if x0 + 0.25 < t < x1 - 0.3]
        far = [t for t in inside if inside[-1] - t > 0.62 * (x1 - x0)]
        ticks = [max(far, default=inside[0]), inside[-1]]
        ax.set_xticks(ticks, [unit(np.exp(t)) for t in ticks])
        for text, t in zip(ax.get_xticklabels(), ticks):
            place = (t - x0) / (x1 - x0)
            text.set_ha("right" if place > 0.82 else "left" if place < 0.18 else "center")
        if ticks[1] - ticks[0] < 0.62 * (x1 - x0):
            ax.get_xticklabels()[0].set_ha("right")
        ax.text(0, 0.99, label(name), transform=ax.transAxes, fontweight=500, va="top",
                color=OCHRE if color == GOLD else color)
        ax.plot([0.055], [0.80], transform=ax.transAxes, marker=marker, ms=3.8,
                mfc=tint(color, 0.5), mec=color, mew=0.8)
title(figure, "a", "Event durations of twelve devices", 0.06, top)
h = figure.get_size_inches()[1]
for x, w, text, kind in ((2.10, 0.17, "truth", "area"), (2.625, 0.19, "periodic samples", "dashed"),
                         (3.77, 0.19, "OFFBEAT", "line"), (4.565, 0.05, "period", "mark")):
    if kind in ("area", "mark"):
        left, size = (x, w) if kind == "area" else (x + 0.02, 0.022)
        figure.add_artist(Rectangle((left / WIDTH, (top - 0.004) / h), size / WIDTH, 0.085 / h,
                                    fc=tint(NAVY, 0.34) if kind == "area" else INK, ec="none"))
    else:
        line = kind == "line"
        figure.add_artist(Line2D([x / WIDTH, (x + w) / WIDTH], [(top + 0.038) / h] * 2,
                                 color=RUST if line else STONE, lw=1.6 if line else 1.15,
                                 ls="-" if line else SHORT))
    figure.text((x + w + 0.035) / WIDTH, top / h, text)

# (b), (c) True and estimated numbers of events per day
true = {}
for name in ours.signal:
    period = 4 * median_duration(data[name])
    start, _, T = scale(data[name], period)
    true[name] = len(start) / (T * period) * 1440
bottom, limits = 0.355, np.array([0.2, 12000])
for j, (letter, method, schedule) in enumerate((("b", "GRU-D", "periodic"),
                                                ("c", "OFFBEAT", "doubling"))):
    ax = add(5.27, upper if j == 0 else bottom, 1.83, height if j == 0 else 1.15 - bottom)
    ax.fill_between(limits, limits / 1.5, limits * 1.5, color=tint(GOLD, 0.16), lw=0, zorder=0)
    ax.plot(limits, limits, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    g = d[(d.method == method) & (d.schedule == schedule)]
    for i, kind in enumerate(("Activity", "Appliance", "Contact", "Door/motion", "Compressor",
                              "EV charger")):
        color, marker = KINDS[kind]
        q = g[(g.kind == kind) & (g.repetition == 1) & g.signal.isin(true)]
        x = q.signal.map(true)
        ax.scatter(x, x * np.exp(q.ratio), s=7.5, marker=marker, fc=tint(color, 0.45), ec=color,
                   lw=0.55, zorder=3 + 0.1 * i, clip_on=False)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(limits)
    ax.set_ylim(0.05 if j == 0 else 0.2, 12000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1k"] if j else [""] * 4)
    ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1k"])
    ax.minorticks_off()
    share = 100 * (g.ratio.abs() < np.log(1.5)).mean()
    ax.text(1.0, 0.04, f"{share:.0f}% within 1.5×", transform=ax.transAxes, ha="right",
            va="bottom", fontweight=500)
    name = "GRU-D, periodic" if j == 0 else "OFFBEAT"
    title(figure, letter, name, 5.03, top if j == 0 else low + height + 0.035)
ax.set_xlabel("true events per day")
figure.text(4.90 / WIDTH, (bottom + upper + height) / 2 / h, "estimated events per day",
            rotation=90, ha="center", va="center", fontsize=LABEL)
save(figure, "fig4_devices")
