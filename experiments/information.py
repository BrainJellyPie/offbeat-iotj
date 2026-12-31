"""Information in the samples of simulated devices (Fig. 1) and a numerical check
of Proposition 1. Writes results/information.json.
Usage: python experiments/information.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offbeat.config import RESULTS, make_folders
from offbeat.schedules import sample

SCHEDULES = {"periodic": ("periodic", {}), "doubling": ("doubling", {}),
             "constant, 0.03": ("constant", dict(step=0.03)),
             "constant, 0.12": ("constant", dict(step=0.12)),
             "constant, 0.48": ("constant", dict(step=0.48))}


def merged_events(rate, duration, T, rng):
    """Events of equal duration that start at random times and merge if they overlap."""
    s = np.sort(rng.random(rng.poisson(rate * (T + 5))) * (T + 5) - 5)
    e = s + duration
    new = np.r_[True, s[1:] > np.maximum.accumulate(e)[:-1]]
    end = np.zeros(new.sum())
    np.maximum.at(end, np.cumsum(new) - 1, e)
    return s[new], end


def state(start, end, t):
    i = np.searchsorted(start, t, side="right") - 1
    return (i >= 0) & (t < end[np.maximum(i, 0)])


def two_devices(rng, T=200_000):
    """Few long and many short events with the same on-time ratio."""
    out = {}
    for name, rate, duration in (("few long", 0.1, 0.8), ("many short", 0.8, 0.1)):
        start, end = merged_events(rate, duration, T, rng)
        _, b, _ = sample("periodic", start, end, T, np.random.default_rng(3))
        change = np.flatnonzero(np.diff(np.r_[0, b, 0]))
        runs = np.bincount(np.diff(change)[0::2], minlength=4)[1:4] / (len(change) / 2)
        t = rng.random(20 * T) * (T - 2)            # random times in the on state
        t, u = t[state(start, end, t)], end - start
        g = np.exp(np.linspace(np.log(0.03), 0, 11))
        fine = np.exp(np.linspace(np.log(0.03), 0, 60))
        out[name] = dict(
            rate=float((start > 0).sum() / T), runs=runs.tolist(), interval=g.tolist(),
            off_again=[float(1 - state(start, end, t + h).mean()) for h in g],
            fine=fine.tolist(),
            expected=[float(np.minimum(u, h).mean() / u.mean()) for h in fine])
    return out


def information(schedule, mean, ratio, T, seed):
    """Fisher information about the log mean duration per sampling period for
    exponential durations and pauses with a given on-time ratio."""
    rng = np.random.default_rng(seed)
    n = int(T / (mean / ratio) * 1.15) + 50
    on = rng.exponential(mean, n)
    off = rng.exponential(mean * (1 - ratio) / ratio, n)
    start = np.cumsum(off + np.r_[0, on[:-1]])
    keep = start < T
    name, settings = SCHEDULES[schedule]
    t, b, _ = sample(name, start[keep], (start + on)[keep], T, np.random.default_rng(seed + 1),
                     **settings)
    g, before = np.diff(t), b[:-1] == 1
    k = 1 / (mean * (1 - ratio))
    e = np.exp(-k * g)
    other = np.where(before, 1 - ratio, ratio)      # stationary share of the other state
    p, d = other * (1 - e), other * k * g * e       # probability of a change, derivative
    with np.errstate(all="ignore"):
        info = np.where(p > 1e-14, d * d / np.maximum(p * (1 - p), 1e-300), 0)
    return float(info.sum() / T)


def equal_samples(ratio=0.05, T=150_000):
    means = np.geomspace(0.03, 10, 28)
    values = {s: [float(np.mean([information(s, m, ratio, T, seed) for seed in (0, 7, 14)]))
                  for m in means] for s in SCHEDULES}
    best = np.max(list(values.values()), 0)
    return dict(mean=means.tolist(),
                share={s: (np.array(v) / best).tolist() for s, v in values.items()})


def proposition_1(rng, T=2_000_000):
    """Two devices with different numbers of events whose periodic samples have the
    same distribution. Compares the frequencies of all patterns of four readings
    and the share of samples that are off 0.05 periods after a positive one."""
    rate, other_rate, mean = 0.5, 2.0, 1.3
    h = [rate * mean * (np.exp(-k / mean) - np.exp(-(k + 1) / mean)) for k in range(60)]
    a = (h[0] - h[1]) / (other_rate - h[1])
    durations = np.r_[a, np.arange(1, 61)]
    survival = np.r_[h[1], h[1:]] / other_rate
    draws = {
        "exponential": (rate, lambda v: -mean * np.log(1 - v)),
        "more events": (other_rate, lambda v: durations[np.minimum(
            np.searchsorted(-survival, v - 1), len(durations) - 1)])}
    patterns, off, starts = [], {}, {}
    for name, (r, draw) in draws.items():
        n = rng.poisson(r * (T + 50))
        s = np.sort(rng.random(n) * (T + 50) - 50)
        u = draw(rng.random(n))
        latest = np.maximum.accumulate(s + u)

        def on(t):
            i = np.searchsorted(s, t, side="right") - 1
            return (i >= 0) & (latest[np.maximum(i, 0)] > t)

        t = np.arange(T)
        b = on(t).astype(int)
        code = b[:-3] + 2 * b[1:-2] + 4 * b[2:-1] + 8 * b[3:]
        patterns.append(np.bincount(code, minlength=16) / (T - 3))
        off[name], starts[name] = float(1 - on(t + 0.05)[b == 1].mean()), r
    return dict(starts_per_period=starts, off_after_0_05=off,
                largest_difference=float(np.abs(patterns[0] - patterns[1]).max()))


if __name__ == "__main__":
    make_folders()
    out = dict(two_devices=two_devices(np.random.default_rng(11)), equal_samples=equal_samples(),
               proposition_1=proposition_1(np.random.default_rng(5)))
    with open(RESULTS / "information.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["proposition_1"], indent=1))
