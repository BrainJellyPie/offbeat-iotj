"""Fig. 6: practical conditions, simulated devices, and unseen recordings."""
from matplotlib.lines import Line2D

from style import *

LINES = (("best periodic", SEMI_PERIODIC, 1.05), ("Semi-Markov", SEMI_DOUBLING, 1.05),
         ("OFFBEAT", OFFBEAT, 1.5))
figure, add = new_figure(2.62)


def panel(column, row, letter, text):
    title(figure, letter, text, 0.06 + column * 1.79, (2.485, 1.185)[row])
    ax = add(0.42 + column * 1.79, (1.665, 0.365)[row], 1.30, 0.775)
    ax.set_ylabel("duration error")
    grid(ax)
    return ax


def errors(d, method):
    """Mean duration error. For periodic samples, that of the best estimator."""
    if method == "best periodic":
        return d[d.schedule == "periodic"].groupby("method").duration.mean().min()
    return d[(d.schedule == "doubling") & (d.method == method)].duration.mean()


def lines(ax, tables, ticks, label, upper):
    for method, style, lw in LINES:
        curve(ax, range(len(tables)), [errors(t, method) for t in tables], style, lw, 3.6)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_xlabel(label)
    ax.set_ylim(0.25, upper)
    values = (0.4, 0.8, 1.2) if upper > 1.4 else (0.4, 0.6, 0.8, 1.0)
    ax.set_yticks([v for v in values if v < upper - 0.05])


def bars(ax, values, ticks, colors):
    ax.bar(range(4), values, 0.62, color=[tint(c, 0.4) for c in colors], ec=colors, lw=0.7)
    ax.set_xticks(range(4), ticks, linespacing=0.95)
    ax.set_ylim(0, 0.66)
    ax.set_yticks([0, 0.2, 0.4, 0.6])


d = read("practical_conditions")
level = {c: g for c, g in d.groupby("condition")}
correct = level["wrong readings"][level["wrong readings"].level == 0]

# (a) One sampling period for all signals
ax, one = panel(0, 0, "a", "One period for all"), read("one_period")
one = one[one.step.isna()]
one = one[~((one.schedule == "doubling") & one.method.isin(["mTAN", "GRU-D", "Transformer"]))]
lines(ax, [one[one.minutes == m] for m in (5, 15, 60)], ["5 min", "15 min", "1 h"],
      "sampling period", 1.62)
ax.set_xlim(-0.2, 2.2)

# (b) Wrong readings
ax, g = panel(1, 0, "b", "Wrong readings"), level["wrong readings"]
rates = (0.0, 0.001, 0.003, 0.01, 0.03)
lines(ax, [g[g.level == r] for r in rates], ["0", "0.1", "0.3", "1", "3"], "wrong readings, %",
      0.86)
p = read("persistent_errors")
p = p[(p.schedule == "doubling") & (p.method == "Error rate assumed")
      & np.isclose(p.assumed, p.level)]
curve(ax, range(5), [errors(correct, "Semi-Markov")] + [p[p.level == r].duration.mean()
                                                        for r in rates[1:]],
      (GOLD, "D", DOTTED), 1.05, 3.2)
ax.text(4.1, 0.555, "persistent errors", color=OCHRE, fontweight=500, ha="right", va="center")

# (c) Lost messages
ax, g = panel(2, 0, "c", "Lost messages"), level["lost messages"]
lines(ax, [correct] + [g[g.level == s] for s in (0.05, 0.1, 0.2, 0.4)],
      ["0", "5", "10", "20", "40"], "lost messages, %", 1.14)
keys = [Line2D([], [], color=c, marker=m, ls=s, ms=3.6, lw=1.1, mfc=tint(c, 0.45), mec=c)
        for _, (c, m, s), _ in LINES]
legend(ax, keys, ["best periodic", "semi-Markov, doubling", "OFFBEAT"], loc="upper left",
       bbox_to_anchor=(0.0, 1.04), labelspacing=0.06, handlelength=1.6)

# (d) Longer shortest intervals
ax, slow = panel(3, 0, "d", "Slower wake-up"), read("slow_sensors")
main = main_results()
four = main[main.period == 4].groupby(["schedule", "method", "signal"]).duration.mean()
four = four.groupby(["schedule", "method"]).mean()
for method, style, lw in LINES[1:]:
    values = [slow[(slow.delta == x) & (slow.method == method)].duration.mean()
              for x in (0.06, 0.12)]
    curve(ax, range(3), [four["doubling", method], *values], style, lw, 3.6)
ax.axhline(four["periodic"].min(), color=NAVY, lw=1.05, ls=LONG)
ax.set_xticks(range(3), ["0.03", "0.06", "0.12"])
ax.set_xlim(-0.2, 2.2)
ax.set_ylim(0.25, 0.86)
ax.set_yticks([0.4, 0.6, 0.8])
ax.set_xlabel("shortest interval, periods")

# (e) Shorter recordings
ax, g = panel(0, 1, "e", "Shorter recordings"), level["samples"]
lines(ax, [g[g.level == n] for n in (500, 1000, 2000, 4000)] + [correct],
      ["500", "1k", "2k", "4k", "8k"], "largest number of samples", 0.86)

# (f) Ranges of the simulated devices
ax, r = panel(1, 1, "f", "Simulated devices"), read("simulated_ranges")
first = main[(main.schedule == "doubling") & (main.repetition == 1)]
first = first.groupby(["method", "signal"]).duration.mean().groupby("method").mean()
r = r[r.method == "OFFBEAT"].groupby(["devices", "signal"]).duration.mean()
r = r.groupby("devices").mean()
bars(ax, [first["OFFBEAT"], r["Single log-normal family"], r["Long events only"],
          r["Short events only"]], ["all", "one\nfamily", "only\nlong", "only\nshort"],
     [RUST, GOLD, GOLD, GOLD])
ax.axhline(first["Semi-Markov"], color=TEAL, lw=1.05, ls=SHORT)
ax.text(3.42, first["Semi-Markov"] + 0.05, "without simulation", color=TEAL, fontweight=500,
        ha="right", va="center")

# (g) Use of the proposal
ax, u = panel(2, 1, "g", "Use of the proposal"), read("use_of_proposal")
u = u.groupby(["in_prior", "as_start", "signal"]).duration.mean()
u = u.groupby(["in_prior", "as_start"]).mean()
bars(ax, [u[False, False], u[True, False], u[False, True], u[True, True]],
     ["not\nused", "prior\nonly", "start\nonly", "both"], [GOLD, GOLD, GOLD, RUST])

# (h) Second set of recordings
ax, s = panel(3, 1, "h", "Unseen recordings"), read("second_set")
s["set"] = s.kind.map({"Activity": "activities", "Hospital": "hospital"}).fillna("sensors")
s = s.groupby(["schedule", "method", "set", "signal"]).duration.mean()
s = s.groupby(["schedule", "method", "set"]).mean().unstack()[["activities", "sensors", "hospital"]]
for j, (method, (color, *_), _) in enumerate(LINES):
    v = s.loc["periodic"].min() if j == 0 else s.loc[("doubling", method)]
    ax.bar(np.arange(3) + (j - 1) * 0.27, v, 0.25, color=tint(color, 0.4), ec=color, lw=0.7,
           hatch=("......", "//////", None)[j])
ax.set_xticks(range(3), ["activities", "sensors", "hospital"])
ax.set_ylim(0, 1.0)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
save(figure, "fig6_practice")
