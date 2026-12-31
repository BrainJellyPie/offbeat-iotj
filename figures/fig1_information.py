"""Fig. 1: information in sampled states."""
import json

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from style import *
from offbeat.baselines import uncorrected
from offbeat.config import DELTA
from offbeat.evaluation import apply, make_case, median_duration, signals

NAME, WINDOW = "REFIT-11 Kettle", (1412.0, 1478.0)
with open(RESULTS / "information.json") as f:
    DATA = json.load(f)
figure, add = new_figure(2.56)


class Serial:
    """Runs the calculations for a single case without further processes."""

    @staticmethod
    def map(function, items, chunksize=1):
        return [function(i) for i in items]


# (a) A kettle and two schedules with the same number of samples
signal = signals()[NAME]
period = 4 * median_duration(signal)
cases = {s: make_case(NAME, signal, s, 4.0, 0) for s in ("periodic", "doubling")}
start = (signal["start"] - signal["start"][0]) / period
end = (signal["end"] - signal["start"][0]) / period
low, high = WINDOW
ax = add(0.62, 1.64, 4.78, 0.72)
ax.set_xlim(low, high)
ax.set_ylim(-0.35, 3.0)
ax.axis("off")
for s, e in zip(start, end):
    if e > low and s < high:
        x, w = max(s, low), min(e, high) - max(s, low)
        ax.add_patch(Rectangle((x, 2.15), w, 0.72, fc=tint(NAVY, 0.5), ec=NAVY, lw=0.6))
        ax.add_patch(Rectangle((x, 0), w, 2.1, fc=tint(NAVY, 0.13), ec="none", zorder=0))
ax.plot(WINDOW, [2.15] * 2, color=INK, lw=0.65)
for schedule, y in (("periodic", 1.45), ("doubling", 0.35)):
    t, b, length = cases[schedule]["samples"]
    m = (t > low) & (t < high)
    t, b, length = t[m], b[m], length[m]
    ax.plot(WINDOW, [y] * 2, color=MIST, lw=0.8, zorder=1)
    for state, size, face, edge in ((0, 9, "white", NAVY), (1, 11, tint(RUST, 0.65), RUST)):
        ax.scatter(t[b == state], [y] * (b == state).sum(), s=size, fc=face, ec=edge, lw=0.8,
                   zorder=3 + state, clip_on=False)
    for i in np.flatnonzero(length[1:] == 0) + 1:        # arcs to follow-up samples
        a, w = np.linspace(0, np.pi, 20), t[i] - t[i - 1]
        ax.plot((t[i] + t[i - 1]) / 2 - w / 2 * np.cos(a),
                y + 0.14 + np.sin(a) * (0.2 + 0.5 * min(w, 1.2)), color=RUST, lw=0.85, zorder=2)
    print(schedule, "samples shown", len(t))
hours = np.arange(np.ceil(low * period / 60) * 60, high * period + 0.01, 60) / period
for x in hours:
    ax.plot([x] * 2, [-0.17, -0.05], color=INK, lw=0.6, clip_on=False)
ax.plot(WINDOW, [-0.05] * 2, color=INK, lw=0.6)
durations, T = cases["doubling"]["durations"], cases["doubling"]["T"]
values = {"true": (np.log(len(durations) / T), np.log(durations.mean())),
          "counted": uncorrected(*cases["periodic"]["samples"])[1:],
          "OFFBEAT": apply("OFFBEAT", [cases["doubling"]], "doubling", Serial)[0][1:]}
for y, left, right, color in ((2.5, "kettle", "true", NAVY), (1.45, "periodic", "counted", NAVY),
                              (0.35, "doubling", "OFFBEAT", RUST)):
    rate, mean = values[right]
    ax.text(low - 0.8, y, left, ha="right", va="center", color=color, fontweight=500)
    ax.text(high + 1.2, y, right, va="center", color=color, fontweight=500)
    ax.text(high + 12.6, y, f"{np.exp(rate) * 1440 / period:.1f} per day", ha="center",
            va="center")
    ax.text(high + 20.4, y, f"{np.exp(mean) * period:.1f} min", ha="center", va="center")
title(figure, "a", "Events shorter than the sampling period", 0.06, 2.42)
hour = 60 / period / (high - low) * 4.78
keys = ((3.10, 0, "sample, off", dict(marker="o", ms=3.5, mfc="white", mec=NAVY, mew=0.8)),
        (3.92, 0, "sample, on", dict(marker="o", ms=3.5, mfc=tint(RUST, 0.65), mec=RUST, mew=0.8)),
        (4.72, hour, "1 h", dict(marker="|", ms=4.5, mew=0.7, color=INK, lw=0.7)))
for x, w, text, style in keys:
    figure.add_artist(Line2D([x / WIDTH, (x + w) / WIDTH], [2.457 / 2.56] * 2, **style))
    figure.text((x + w + 0.06) / WIDTH, 2.42 / 2.56, text)

# (b) Periodic samples of two devices and (c) a second sample
bottom, height, top = 0.345, 1.045, 1.45
devices = (("few long", NAVY, -0.2, "o", "-", None), ("many short", RUST, 0.2, "s", LONG, "//////"))
left = add(0.42, bottom, 1.12, height)
right = add(2.02, bottom, 1.22, height)
for name, color, shift, marker, line, hatch in devices:
    d = DATA["two_devices"][name]
    left.bar(np.arange(1, 4) + shift, 100 * np.array(d["runs"]), 0.37, color=tint(color, 0.4),
             ec=color, lw=0.7, hatch=hatch, label=name)
    right.plot(d["fine"], 100 * np.array(d["expected"]), color=color, lw=1.3, ls=line)
    right.scatter(d["interval"], 100 * np.array(d["off_again"]), s=12, marker=marker,
                  fc=tint(color, 0.4), ec=color, lw=0.8, zorder=4)
few, many = (DATA["two_devices"][n] for n in ("few long", "many short"))
left.set_yscale("log")
left.set_ylim(0.15, 900)
left.set_yticks([1, 10, 100], ["1", "10", "100"])
left.set_xticks([1, 2, 3])
left.minorticks_off()
left.set_xlabel("consecutive positive readings")
left.set_ylabel("share, %")
left.legend(loc="upper right", handlelength=0.9, labelspacing=0.08, bbox_to_anchor=(1.03, 1.0))
left.text(1.02, 0.60, f"{many['rate'] / few['rate']:.0f}× as\nmany events", ha="right",
          va="center", color=RUST, fontweight=500, linespacing=0.95, transform=left.transAxes)
right.fill_between(few["fine"], 100 * np.array(few["expected"]), 100 * np.array(many["expected"]),
                   color=tint(GOLD, 0.11), lw=0, zorder=0)
right.set_xscale("log")
right.set_xlim(0.027, 1.1)
right.set_ylim(0, 104)
right.set_xticks([0.03, 0.1, 0.3, 1], ["0.03", "0.1", "0.3", "1"])
right.minorticks_off()
right.set_xlabel("interval, periods")
right.set_ylabel("off again, %")
right.text(0.031, 99, "many\nshort", color=RUST, fontweight=500, va="top", linespacing=1.0)
right.text(1.0, 14, "few long", color=NAVY, fontweight=500, ha="right", va="center")
title(figure, "b", "Equal periodic samples", 0.06, top)
title(figure, "c", "Second sample", 1.68, top)

# (d) Information of the follow-up samples of one detection
mean = np.exp(np.linspace(np.log(0.03), np.log(10), 160))
phase = (np.arange(40) + 0.5) / 40


def doubling_information(m):
    after = DELTA * 2.0 ** (phase[:, None] + np.arange(14)[None])
    before = np.c_[np.zeros(len(phase)), after[:, :-1]]
    x = (after - before) / m
    return (np.exp(-before / m) * x * x / np.expm1(np.minimum(x, 500))).sum(1).mean()


ax = add(3.68, bottom, 1.42, height)
for step, color, line in ((0.48, BLUE, SHORT), (0.12, PLUM, LONG), (0.03, GOLD, MIXED)):
    x = step / mean / 2
    ax.plot(mean, 100 * (x / np.sinh(x)) ** 2, color=color, lw=1.2, ls=line)
ax.plot(mean, [100 * doubling_information(m) for m in mean], color=RUST, lw=1.8, zorder=5)
ax.set_ylabel("information, %")
labels = ((9.4, 83, "doubling", RUST, "right"), (0.036, 22, "0.12", PLUM, "left"),
          (0.36, 48, "constant 0.48", BLUE, "left"), (0.075, 109, "0.03", OCHRE, "left"))
title(figure, "d", "Information per detection", 3.26, top)

# (e) Information for equal numbers of samples
both = [(ax, labels)]
ax = add(5.59, bottom, 1.40, height)
for name, color, line in (("periodic", NAVY, DOTTED), ("constant, 0.48", BLUE, SHORT),
                          ("constant, 0.12", PLUM, LONG), ("constant, 0.03", GOLD, MIXED),
                          ("doubling", RUST, "-")):
    ax.plot(DATA["equal_samples"]["mean"], 100 * np.array(DATA["equal_samples"]["share"][name]),
            color=color, ls=line, lw=1.8 if name == "doubling" else 1.2)
ax.set_ylabel("share of best, %")
labels = ((9.4, 110, "doubling", RUST, "right"), (0.75, 50, "0.03", OCHRE, "left"),
          (0.27, 108.5, "0.12", PLUM, "center"), (0.036, 33, "0.48", BLUE, "left"),
          (0.45, 16, "periodic", NAVY, "left"))
title(figure, "e", "Equal number of samples", 5.25, top)
for ax, labels in [*both, (ax, labels)]:
    ax.set_xscale("log")
    ax.set_xlim(0.03, 10)
    ax.set_ylim(0, 118)
    ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10], ["0.03", "0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.set_xlabel("mean event duration, periods")
    for x, y, text, color, side in labels:
        ax.text(x, y, text, color=color, fontweight=500, ha=side, va="center")
for ax in (right, *[a for a in figure.axes[-2:]]):
    ax.set_yticks([0, 20, 40, 60, 80, 100])
save(figure, "fig1_information")
