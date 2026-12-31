"""Quantities of the doubling schedule that matter for a sensor node.

Counts the samples, the readings that differ from the previous one, and the
samples in short windows, and compares the estimated with the true on-time
ratio (results/node_statistics.csv). Then, the sampling times of messages with
100 samples are reconstructed from the state of the schedule, the readings, and
the random numbers of each message alone (results/messages.csv).
Usage: python experiments/sensor_node.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offbeat.config import DELTA, PERIODS, RESULTS, make_folders
from offbeat.evaluation import copies, generator, make_cases, median_duration, scale, signals
from offbeat.schedules import on_time_ratio, sample

MESSAGE = 100


def statistics(case):
    t, b, length = case["samples"]
    window = {f"most_samples_{w}": int((np.searchsorted(t, t + w) - np.arange(len(t))).max())
              for w in (1, 10)}
    moved = (length[1:] > 0) & (np.abs(np.diff(t) - DELTA) < 1e-9)
    return dict(signal=case["signal"], T=case["T"], samples=len(t),
                changed=float(np.mean(np.diff(b) != 0)), base=int((length > 0).sum()),
                moved=int(moved.sum()), estimated=on_time_ratio(b, length),
                true=case["on_time"], **window)


def slot_length(state):
    base, follow, tau = state[:3]
    c = (follow + 2.0) / (base + 8.0)
    return (1 + c) * np.exp(np.clip((base + follow - tau) / 60.0, -0.7, 0.7))


def run_schedule(read, T, u, state, samples=None):
    """Doubling schedule that can continue from any state.

    read(t, i) returns the reading of the i-th sample. The state consists of the
    numbers of base and follow-up samples, the start of the next slot, the
    position in the random numbers u, the time of the last sample, its reading,
    and the index of the next follow-up sample (0 outside a sequence)."""
    base, follow, tau, q, last, reading, index = state
    times, states = [], []
    while samples is None or len(times) < samples:
        now = (base, follow, tau, q, last, reading, index)
        if index == 0:
            length = slot_length(now)
            t = tau + length * u[q]
            if t >= T:
                break
            if base + follow and t < last + DELTA:
                t = last + DELTA
            y = read(t, len(times))
            q, tau, base = q + 1, tau + length, base + 1
            if y == 1 and reading == 0:
                q, index = q + 1, 1
        else:
            v = u[q - 1]
            detection = last if index == 1 else last - DELTA * 2 ** (v + index - 2)
            t = detection + DELTA * 2 ** (v + index - 1)
            c = (follow - (index - 1) + 2.0) / (base - 1 + 8.0)
            if t >= tau + (1 + c) * 0.5 or t >= T:
                q, index = q + 1, 0
                continue
            y = read(t, len(times))
            follow += 1
            q, index = (q + 1, 0) if y == 0 else (q, index + 1)
        times.append(t)
        states.append(now)
        last, reading = t, y
    return np.array(times), states


def check_messages(signal, name, period, longest=1500):
    """Largest deviation of the reconstructed times for each message."""
    scaled = scale(signal, period * median_duration(signal))
    if scaled is None:
        return []
    start, end, T = scaled
    T = min(T, longest)
    t, b, _ = sample("doubling", start, end, T, generator(name, period, "doubling", "msg"))
    u = generator(name, period, "doubling", "msg").random(4 * T + 64)

    def state(x, i):
        j = np.searchsorted(start, x, side="right") - 1
        return int(j >= 0 and x < end[j])

    times, states = run_schedule(state, T, u, (0, 0, 0.0, 0, 0.0, 0, 0))
    assert len(times) == len(t) and np.allclose(times, t, atol=1e-9)
    out = []
    for first in range(MESSAGE, len(t) - MESSAGE, MESSAGE):
        bits = b[first:first + MESSAGE]
        found, _ = run_schedule(lambda x, i: int(bits[i]), T, u, states[first], MESSAGE)
        deviation = (np.abs(found - t[first:first + MESSAGE]).max() if len(found) == MESSAGE
                     else np.inf)
        out.append(dict(signal=name, period=period, first=first,
                        within_sequence=states[first][6] > 0, deviation=deviation))
    return out


def main():
    make_folders()
    data = signals()
    left_out = copies()
    names = [n for n in data if n not in left_out]
    table = [dict(repetition=r + 1, period=p, **statistics(c)) for r in range(3) for p in PERIODS
             for c in make_cases(data, names, "doubling", p, r)]
    d = pd.DataFrame(table)
    d.to_csv(RESULTS / "node_statistics.csv", index=False)
    first = d[d.repetition == 1]
    print(f"samples per sampling period {first.samples.sum() / first['T'].sum():.4f}, "
          f"changed readings {first.changed.mean():.3f}, "
          f"moved base samples per case {100 * (d.moved / d.base).mean():.1f}%, "
          f"on-time ratio {100 * (d.estimated.sum() / d.true.sum() - 1):.1f}%")
    m = pd.DataFrame([row for n in names[::4] for p in PERIODS
                      for row in check_messages(data[n], n, p)])
    m.to_csv(RESULTS / "messages.csv", index=False)
    print(f"{len(m)} messages, {m.within_sequence.sum()} of them begin within a sequence of "
          f"follow-up samples, largest deviation {m.deviation.max():.1e}")


if __name__ == "__main__":
    main()
