"""Fig. 7: detection of frequent cycling in refrigeration devices."""
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from style import *
from offbeat.detection import detection_rate, relative_rates, select
from offbeat.evaluation import signals

NAME, EXAMPLE = "REFIT-1 Fridge", "KTH kitchen fridge 1"
LINES = (("Uncorrected", "periodic", UNCORRECTED, 1.1),
         ("Semi-Markov", "periodic", SEMI_PERIODIC, 1.1),
         ("Semi-Markov", "doubling", SEMI_DOUBLING, 1.1), ("OFFBEAT", "doubling", OFFBEAT, 1.6))
LABELS = ("uncorrected, periodic", "semi-Markov, periodic", "semi-Markov, doubling", "OFFBEAT")
FACTORS = (1.25, 1.5, 2.0, 3.0)
d = relative_rates(read("frequent_cycling"))
figure, add = new_figure(2.26)
top = 2.10

# (a) A refrigerator with twice as many starts and the estimates of two weeks each
data = signals()[EXAMPLE]
first = np.searchsorted(data["start"], data["start"][0] + 60 * 24 * 60)
start, end = (data[k][first:first + 60] - data["start"][first] for k in ("start", "end"))
length = 19 * np.median(np.diff(data["start"]))
ax = add(0.44, 1.52, 2.86, 0.40)
for y, factor, color, text in ((1.2, 1, NAVY, "intact"), (0.0, 2, RUST, "faulty")):
    for s, e in zip(start / factor, end / factor):
        if s < length:
            ax.add_patch(Rectangle((s, y), min(e, length) - s, 0.8, fc=tint(color, 0.5), ec=color,
                                   lw=0.45))
    ax.plot([0, length], [y, y], color=INK, lw=0.6)
    ax.text(-0.006 * length, y + 0.4, text, ha="right", va="center", color=color, fontweight=500)
ax.set_xlim(0, length)
ax.set_ylim(-0.12, 2.12)
ax.axis("off")
title(figure, "a", "Refrigerator starting twice as often", 0.06, top)
one = d[(d.signal == NAME) & (d.per_hour == 1)]
fault = (int(one[one.factor == 1].window.max()) + 1) // 2


def series(method, schedule):
    """Estimated and true starts per day before and after the fault."""
    g = one[(one.method == method) & (one.schedule == schedule)]
    before = g[(g.factor == 1) & (g.window < fault)]
    after = g[(g.factor == 2) & (2 * g.window >= fault)]
    x = np.r_[before.window, fault + after.window - after.window.min()]
    return x, *(24 * np.exp(np.r_[before[c], after[c]]) for c in ("log_rate", "true"))


ax = add(0.44, 0.375, 2.86, 1.02)
x, _, true = series("OFFBEAT", "doubling")
ax.plot(x, true, color=INK, lw=1.0, ls=(0, (3, 2)), label="truth", zorder=2)
for i in (3, 1, 0):
    method, schedule, (color, marker, line), _ = LINES[i]
    t, estimate, _ = series(method, schedule)
    ax.plot(t, estimate, color=color, lw=0.8, ls=line, marker=marker, ms=3.2, mew=0.65,
            mfc=tint(color, 0.45), mec=color, label=LABELS[i], zorder=4 if i == 3 else 3)
ax.axvline(fault - 0.5, color=INK, lw=0.7)
ax.text(fault - 0.1, 31.5, "fault")
ax.set_ylim(0, 35)
ax.set_yticks([0, 10, 20, 30])
ax.set_xlim(-0.6, x.max() + 0.6)
weeks = np.arange(0, x.max() + 1, 6)
ax.set_xticks(weeks, [f"{2 * w:.0f}" for w in weeks])
ax.set_xlabel("time, weeks")
ax.set_ylabel("starts per day")
grid(ax)
legend(ax, loc="upper left", bbox_to_anchor=(0.0, 1.05), labelspacing=0.1)

# (b) Detection rate for 5% false alarms
ax = add(3.80, 0.375, 1.42, 1.29)
for i, (method, schedule, style, lw) in enumerate(LINES):
    g = select(d, method, schedule)
    rates = np.array([detection_rate(g, f) for f in FACTORS])
    curve(ax, range(4), rates[:, 0], style, lw, 4.0, z=4 if i == 3 else 3)
    if i in (1, 3):
        for j, (_, low, high) in enumerate(rates):
            ax.plot([j + (0.05 if i == 3 else -0.05)] * 2, [low, high], color=style[0], lw=0.8,
                    alpha=0.75, zorder=2)
ax.axhline(5, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
ax.set_xticks(range(4), ["1.25×", "1.5×", "2×", "3×"])
ax.set_xlim(-0.28, 3.15)
ax.set_xlabel("increase in starts")
title(figure, "b", "Detection rate", 3.42, top)
axes = [ax]

# (c) More periodic samples per hour for twice as many starts
ax = add(5.63, 0.375, 1.40, 1.29)
per_hour = (1, 2, 3, 4, 6)
for method, style in (("Uncorrected", UNCORRECTED), ("Semi-Markov", SEMI_PERIODIC)):
    rates = [detection_rate(select(d, method, "periodic", k), 2.0)[0] for k in per_hour]
    curve(ax, range(5), rates, style, 1.1)
rate = detection_rate(select(d, "OFFBEAT", "doubling"), 2.0)[0]
ax.plot([0, 4.25], [rate] * 2, color=RUST, lw=0.9, ls=(0, (4, 2)), zorder=2)
curve(ax, [0], [rate], OFFBEAT, 1.6, 4.6, z=5)
ax.text(0.1, rate + 3.2, "OFFBEAT, 1 per hour", color=RUST, fontweight=500)
ax.set_xticks(range(5), per_hour)
ax.set_xlim(-0.3, 4.3)
ax.set_xlabel("periodic samples per hour")
title(figure, "c", "More periodic samples", 5.27, top)
for ax in [*axes, ax]:
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("detected, %", labelpad=0.4)
    grid(ax)
keys = [Line2D([], [], color=c, marker=m, ls=s, ms=3.8, lw=lw, mfc=tint(c, 0.45), mec=c, mew=0.8)
        for _, _, (c, m, s), lw in LINES]
figure.legend(keys, LABELS, loc="upper left", bbox_to_anchor=(3.80 / WIDTH, 2.045 / 2.26), ncol=2,
              columnspacing=1.4, labelspacing=0.14)
save(figure, "fig7_starts")
