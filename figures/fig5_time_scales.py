"""Fig. 5: unknown time scales and smaller numbers of samples."""
from style import *
from offbeat.config import ALL_PERIODS

LEGEND = dict(loc="upper left", bbox_to_anchor=(0.02, 1.01), handlelength=2.1)
d = read("time_scales")
d = d[d.method != "Without short components"]
figure, add = new_figure(2.18)
bottom, height, top = 0.345, 1.62, 2.025


def best_periodic(d, error):
    """Rows of the estimator with the smallest mean error for each period."""
    d = d[d.schedule == "periodic"]
    best = d.groupby(["period", "method"])[error].mean().unstack().idxmin(axis=1)
    return d[d.method == d.period.map(best)]


def band(ax, d, error, style, lw, label, z=3):
    """Mean error with its 95% confidence interval."""
    g = d.groupby("period")[error]
    mean, half = g.mean(), 1.96 * g.sem()
    x = np.log2(mean.index)
    ax.fill_between(x, mean - half, mean + half, color=style[0], alpha=0.13, lw=0, zorder=1)
    curve(ax, x, mean.values, style, lw, 3.8, label, z)
    return mean


def period_axis(ax):
    ax.set_xlabel("period / median duration")
    ax.set_xticks(np.log2(ALL_PERIODS), ["½", "1", "2", "4", "8", "16", "32", "64"])


# (a), (b) Three schedules with the OFFBEAT estimator and the best one for periodic samples
for j, (letter, error, text) in enumerate((("a", "duration", "Event durations"),
                                           ("b", "count", "Event counts"))):
    ax = add((0.40, 2.17)[j], bottom, 1.36, height)
    band(ax, best_periodic(d, error), error, SCHEDULE["periodic"], 1.1, "best periodic")
    for i, schedule in enumerate(("paired", "constant", "doubling")):
        band(ax, d[(d.method == "OFFBEAT") & (d.schedule == schedule)], error, SCHEDULE[schedule],
             1.6 if schedule == "doubling" else 1.1, schedule, 3.1 + 0.1 * i)
    period_axis(ax)
    ax.set_ylabel(f"{error} error", labelpad=1.0)
    grid(ax)
    title(figure, letter, text, (0.06, 1.84)[j], top)
    if j == 0:
        ax.set_ylim(0.28, 1.62)
        ax.set_yticks([0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
        legend(ax, **LEGEND)
    else:
        ax.set_ylim(0, 2.42)
        ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])

# (c) Semi-Markov likelihood with doubling and constant intervals
semi, other = d[d.method == "Semi-Markov"], read("follow_up_intervals")
mean = pd.DataFrame({
    "constant, 0.03": other[other.intervals == "Constant, 0.03"].groupby("period").duration.mean(),
    "constant, 0.12": semi[semi.schedule == "constant"].groupby("period").duration.mean(),
    "constant, 0.48": other[other.intervals == "Constant, 0.48"].groupby("period").duration.mean(),
    "doubling": semi[semi.schedule == "doubling"].groupby("period").duration.mean()})
excess = 100 * (mean.div(mean.min(axis=1), axis=0) - 1)
ax = add(3.95, bottom, 1.32, height)
for name, style in zip(mean, ((GOLD, "D", MIXED), (PLUM, "^", LONG), (BLUE, "s", SHORT), OFFBEAT)):
    main = name == "doubling"
    curve(ax, np.log2(excess.index), excess[name], style, 1.6 if main else 1.1, 3.8, name,
          4 if main else 3)
ax.set_ylim(-1.5, 52)
ax.set_yticks([0, 10, 20, 30, 40])
period_axis(ax)
ax.set_ylabel("error above best, %", labelpad=0.8)
grid(ax)
legend(ax, **LEGEND)
title(figure, "c", "Doubling or constant", 3.62, top)

# (d) The same recordings with fewer samples
d = read("fewer_samples")
ax = add(5.71, bottom, 1.40, height)
best = band(ax, best_periodic(d, "duration"), "duration", SCHEDULE["periodic"], 1.1,
            "best periodic")
ours = band(ax, d[(d.schedule == "doubling") & (d.method == "OFFBEAT")], "duration", OFFBEAT, 1.6,
            "OFFBEAT", 4)
if 8.0 in ours:                              # periodic samples for the same error
    x = np.log2(best.index)
    needed = np.interp(ours[8.0], best.values, x)
    ax.annotate("", (needed, ours[8.0]), (3 - 0.22, ours[8.0]), zorder=2, arrowprops=dict(
        arrowstyle="<|-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=6.5))
    ax.text(4.12, 0.2, f"{2 ** (3 - needed):.0f}× as many\nsamples", ha="right", va="center",
            linespacing=1.05)
ax.set_xticks(range(-3, 5), ["8", "4", "2", "1", "½", "¼", "⅛", "1/16"])
ax.set_xlabel("samples / median duration")
ax.set_ylabel("duration error", labelpad=1.0)
ax.set_ylim(0, 1.62)
ax.set_yticks([0, 0.4, 0.8, 1.2, 1.6])
grid(ax)
legend(ax, **LEGEND)
title(figure, "d", "Fewer samples", 5.38, top)
save(figure, "fig5_scales")
