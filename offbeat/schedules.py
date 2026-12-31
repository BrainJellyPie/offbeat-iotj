"""Sampling schedules with one sample per unit of time on average.

A schedule only uses its earlier readings and random numbers. Each function
returns the sampling times, the readings (0 or 1), and for each base sample the
length of its slot, which is 0 for a follow-up sample. The on-time ratio is
estimated as sum(length * reading) / sum(length).
"""
import numba as nb
import numpy as np

from .config import CONSTANT_STEP, DELTA

CONSTANT, DOUBLING, ADAPTIVE_ONCE, ADAPTIVE_REPEATED = range(4)
MODES = {"constant": CONSTANT, "doubling": DOUBLING,
         "adaptive once": ADAPTIVE_ONCE, "adaptive repeated": ADAPTIVE_REPEATED}


@nb.njit(cache=True)
def _state(start, end, i, t):
    """State at the time t; i is the last event that has started so far."""
    while i + 1 < len(start) and start[i + 1] <= t:
        i += 1
    return i, (1 if i >= 0 and t < end[i] else 0)


@nb.njit(cache=True)
def _wrong(t, k, error_rate):
    """Pseudorandom reading error of the k-th reading of the sample at t."""
    h = np.sin(t * 7919.137 + 1.7 + 12.9898 * k) * 43758.5453
    return h - np.floor(h) < error_rate


@nb.njit(cache=True)
def _read(start, end, i, t, last, error_rate, readings):
    """One sample. A reading that differs from the last one is repeated, and
    the majority of the readings counts."""
    i, y = _state(start, end, i, t)
    if error_rate <= 0.0:
        return i, y
    r = 1 - y if _wrong(t, 0, error_rate) else y
    if r != last and readings > 1:
        votes = r
        for k in range(1, readings):
            votes += 1 - y if _wrong(t, k, error_rate) else y
        r = 1 if 2 * votes > readings else 0
    return i, r


@nb.njit(cache=True)
def _fixed(start, end, t, error_rate, readings):
    b = np.zeros(len(t), np.int8)
    i, last = -1, 0
    for j in range(len(t)):
        i, last = _read(start, end, i, t[j], last, error_rate, readings)
        b[j] = last
    return b


@nb.njit(cache=True)
def _score(h, on):
    """Derivative of the log-likelihood of one follow-up sample."""
    return h if on else -h * np.exp(-h) / (1 - np.exp(-h))


@nb.njit(cache=True)
def _reactive(start, end, T, u, mode, delta, factor, step, error_rate, readings,
              v, jitter, drift):
    """Base samples at random places of adjacent slots and follow-up samples
    after each detection. u are uniform random numbers for the schedule and v
    those for the deviations of the wake-up times."""
    cap = int(T * 1.3) + 64
    t, b, length = np.zeros(cap), np.zeros(cap, np.int8), np.zeros(cap)
    n, i, q, m = 0, -1, 0, len(u)
    base, follow, last, slot = 0, 0, 0, 0.0
    log_mean, updates = np.log(0.3), 0.0            # only for the adaptive modes
    while n < cap - 2:
        c = (follow + 2.0) / (base + 8.0)           # follow-up per base sample
        balance = min(max((n - slot) / 60.0, -0.7), 0.7)
        B = (1.0 + c) * np.exp(balance)
        x = slot + B * u[q % m]
        q += 1
        if x >= T:
            break
        if n and x < t[n - 1] + delta:
            x = t[n - 1] + delta
        slot += B
        real = x * (1 + drift) + jitter * (2 * v[n % len(v)] - 1)
        i, y = _read(start, end, i, real, last, error_rate, readings)
        t[n], b[n], length[n] = x, y, B
        n += 1
        base += 1
        detection = y == 1 and last == 0
        last = y
        if not detection:
            continue
        limit = slot + (1.0 + c) * 0.5              # middle of the next slot
        if mode == CONSTANT or mode == DOUBLING:
            offset = delta * factor ** u[q % m]
            q += 1
        else:
            interval = max(1.6 * np.exp(log_mean), delta)
            offset = interval
        taken = 0
        while n < cap - 2:
            w = x + offset
            if w >= limit or w >= T:
                break
            real = w * (1 + drift) + jitter * (2 * v[n % len(v)] - 1)
            i, y = _read(start, end, i, real, last, error_rate, readings)
            t[n], b[n] = w, y
            n += 1
            follow += 1
            taken += 1
            last = y
            if mode == ADAPTIVE_ONCE or mode == ADAPTIVE_REPEATED:
                updates += 1
                rate = 0.65 * max(1.0, min(updates + 1.0, 60.0))
                s = _score(interval / np.exp(log_mean), y == 1)
                log_mean = min(max(log_mean + s / rate, -3.9), 2.3)
            if y == 0 or mode == ADAPTIVE_ONCE:
                break
            if mode == DOUBLING:
                offset *= factor
            elif mode == CONSTANT:
                offset += step
                if taken >= 24:
                    break
            else:
                offset += interval
                if taken >= 24:
                    break
        q += 1                                      # one number stays unused
    return t[:n].copy(), b[:n].copy(), length[:n].copy()


def sample(schedule, start, end, T, rng, *, delta=DELTA, factor=2.0,
           step=CONSTANT_STEP, error_rate=0.0, readings=1, jitter=0.0, drift=0.0):
    """Observe the events [start, end) during T sampling periods."""
    start, end, T = np.asarray(start, float), np.asarray(end, float), int(T)
    if schedule in MODES:
        size = 4 * T + 64
        u = rng.random(2 * size if jitter or drift else size)
        u, v = (u[:size], u[size:]) if jitter or drift else (u, np.zeros(1) + 0.5)
        return _reactive(start, end, float(T), u, MODES[schedule], delta, factor, step,
                         error_rate, readings, v, jitter, drift)
    if schedule == "periodic":
        t = np.arange(T) + rng.random()
    elif schedule == "random":
        t = np.arange(T) + rng.random(T)
        t = t[np.r_[True, np.diff(t) > 1e-6]]
    elif schedule == "paired":
        pairs = T // 2
        gap = np.exp(rng.uniform(np.log(delta), 0.0, pairs))
        first = 2 * np.arange(pairs) + rng.random(pairs) * (2 - gap)
        t = np.c_[first, first + gap].ravel()
    else:
        raise ValueError(schedule)
    return t, _fixed(start, end, t, error_rate, readings), np.ones(len(t))


def on_time_ratio(b, length):
    return float((length * b).sum() / length.sum())
