"""Fig. 3: accuracy on the signals of the main comparison."""
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from style import *
from offbeat.config import SCHEDULES

KINDS = {"Activity": "Activity", "Appliance": "Appli-\nance", "Compressor": "Com-\npressor",
         "Contact": "Contact", "Door/motion": "Door,\nmotion", "EV charger": "EV\ncharger"}
d = main_results()
by_signal = d.groupby(["schedule", "method", "signal"]).duration.mean()
mean = by_signal.groupby(["schedule", "method"]).mean()
order = mean["doubling"].sort_values().index.tolist()
n = len(order)
figure, add = new_figure(2.66)
bottom, height, top = 0.355, 2.09, 2.505

# (a) Two schedules
ax = add(0.96, bottom, 1.62, height)
for i, method in enumerate(order):
    y = n - 1 - i
    ax.plot([mean["doubling", method], mean["periodic", method]], [y, y], color=tint(STONE, 0.32),
            lw=2.6, solid_capstyle="butt", zorder=2)
    for schedule in ("periodic", "doubling"):
        color, marker, _ = SCHEDULE[schedule]
        x = mean[schedule, method]
        low, high = interval(by_signal[schedule, method].values)
        ax.scatter([x], [y], s=15, marker=marker, fc=tint(color, 0.4), ec=color, lw=0.8, zorder=5)
        ax.errorbar([x], [y], xerr=[[x - low], [high - x]], color=INK, lw=0.75, capsize=1.5,
                    capthick=0.75, zorder=6)
ax.set_ylim(-0.6, n - 0.4)
ax.set_yticks(range(n), order[::-1])
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.25, mean.max() * 1.05)
ax.set_xticks([0.5, 1, 1.5])
ax.set_xlabel("duration error")
grid(ax, "x")
keys = [Line2D([], [], lw=0, marker=SCHEDULE[s][1], ms=4, mfc=tint(SCHEDULE[s][0], 0.4),
               mec=SCHEDULE[s][0], mew=0.8) for s in ("doubling", "periodic")]
ax.legend(keys, ["doubling", "periodic"], loc="lower left", bbox_to_anchor=(0.60, 0.72),
          handlelength=0.8, **WHITE_BOX)
title(figure, "a", "Two schedules, equal samples", 0.06, top)

# (b) Six device types with the doubling schedule
values = (d[d.schedule == "doubling"].groupby(["method", "kind"]).duration.mean().unstack()
          .reindex(order)[list(KINDS)].values)
ax = add(2.70, bottom, 2.19, height)
scale = mpl.colors.PowerNorm(0.55, 0.28, 2.0)
for i in range(n):
    for j in range(6):
        v, y = values[i, j], n - 1 - i
        ax.add_patch(Rectangle((j + 0.02, y - 0.47), 0.96, 0.94, fc=CELLS(scale(v)), ec="none"))
        ax.text(j + 0.5, y - 0.04, f"{v:.2f}", ha="center", va="center",
                fontweight=700 if v == np.nanmin(values[:, j]) else 400)
ax.set_xlim(0, 6)
ax.set_ylim(-0.6, n - 0.4)
for j, label in enumerate(KINDS.values()):
    for q, text in enumerate(label.split("\n")):
        ax.annotate(text, (j + 0.5, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -9.2 - 9.2 * q), textcoords="offset points", ha="center")
ax.set_xticks([])
ax.set_yticks([])
ax.spines[:].set_visible(False)
title(figure, "b", "Six device types, doubling", 2.67, top)

# (c) Five schedules
ax = add(5.34, 1.66, 1.70, 0.785)
for q, (method, style) in enumerate((("Transformer", NETWORK), ("Semi-Markov", SEMI_DOUBLING),
                                     ("OFFBEAT", OFFBEAT))):
    color, marker, _ = style
    for i, schedule in enumerate(SCHEDULES):
        x = i + (q - 1) * 0.24
        ax.plot([x, x], interval(by_signal[schedule, method].values), color=color, lw=0.9, zorder=2)
        ax.plot([x], [mean[schedule, method]], marker=marker, ms=4.2, mfc=tint(color, 0.45),
                mec=color, mew=0.8, lw=0, zorder=3, label=method if i == 0 else None)
ax.set_xticks(range(5), ["\n" * (i % 2) + s for i, s in enumerate(SCHEDULES)], linespacing=1.12)
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(0.3, 1.14)
ax.set_yticks([0.4, 0.6, 0.8])
ax.set_ylabel("duration error")
legend(ax, loc="upper right", bbox_to_anchor=(1.02, 1.07), labelspacing=0.04, handlelength=0.8)
grid(ax)
title(figure, "c", "Five schedules", 4.98, top)

# (d) Ratio of the estimated to the true event rate
ax = add(5.04, bottom, 2.06, 0.80)
x = np.linspace(-2.9, 1.26, 240)
for i, (schedule, method, color, text) in enumerate((
        ("periodic", "Uncorrected", STONE, "uncorrected, periodic"),
        ("periodic", "Semi-Markov", NAVY, "semi-Markov, periodic"),
        ("doubling", "Semi-Markov", TEAL, "semi-Markov, doubling"),
        ("doubling", "OFFBEAT", RUST, "OFFBEAT"))):
    r = d[(d.schedule == schedule) & (d.method == method)]
    r = r.groupby(["signal", "period"]).ratio.mean().values
    density = np.exp(-0.5 * ((x[:, None] - r[None]) / 0.11) ** 2).mean(1)
    density, y = density / density.max() * 0.92, 3 - i
    ax.fill_between(x, y, y + density, color=tint(color, 0.32), lw=0, zorder=3 + i)
    ax.plot(x, y + density, color=color, lw=1.0, zorder=3 + i)
    ax.text(5.95, y + 0.34, text, color=color, fontweight=500, ha="right", va="center", zorder=12)
ax.plot([0, 0], [0, 4], color=INK, lw=0.6, ls=(0, (3, 2)), zorder=9)
ax.set_xlim(-2.9, 5.95)
ax.set_ylim(0, 4.02)
ax.set_yticks([])
ax.set_xticks(np.log([0.1, 0.3, 1, 3]), ["0.1×", "0.3×", "1×", "3×"])
ax.set_xlabel("estimated / true events", x=0.29)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_bounds(-2.9, 1.26)
title(figure, "d", "Event counts", 4.98, 1.20)
save(figure, "fig3_comparison")
