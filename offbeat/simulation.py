"""Simulated devices, which provide the only training data of all networks."""
import numpy as np

from .config import MAX_LENGTH, MIN_LENGTH

DURATION_RANGE, PAUSE_RANGE = (0.03, 8.0), (0.15, 300.0)


def _mixture(rng, low, high, spread=1.6):
    """Medians (log), standard deviations, and weights of 1 to 3 components."""
    k = rng.choice([1, 2, 3], p=[0.45, 0.35, 0.2])
    m = rng.uniform(np.log(low), np.log(high)) + np.r_[0, rng.normal(0, spread, k - 1)]
    return m, rng.uniform(0.06, 1.4, k), rng.dirichlet(np.ones(k) * 1.5)


def _draw(rng, mixture, n):
    m, s, w = mixture
    c = rng.choice(len(w), n, p=w)
    return np.exp(m[c] + s[c] * rng.normal(size=n))


def _observe(x, y, T):
    """Events of the first T sampling periods for durations x and pauses y."""
    c = np.cumsum(np.c_[y, x].ravel())
    start, end = c[0::2], c[1::2]
    T = min(T, int(end[-1]) - 1)
    keep = start < T
    return start[keep], end[keep], T


def _length(rng):
    return int(np.exp(rng.uniform(np.log(MIN_LENGTH), np.log(MAX_LENGTH))))


def device(rng, duration_range=DURATION_RANGE, pause_range=PAUSE_RANGE):
    """Start and end times of the events of one device and its observation time."""
    n = 6000
    while True:
        durations, pauses = _mixture(rng, *duration_range), _mixture(rng, *pause_range)
        x, y = _draw(rng, durations, n), _draw(rng, pauses, n)
        if rng.random() < 0.5:                       # busy and quiet times
            r = np.exp(np.cumsum(rng.normal(0, 0.2, n)) * 0.5)
            y = y * np.clip(r / np.median(r), 0.1, 10)
        T = _length(rng)
        if rng.random() < 0.35:                      # nights
            day = np.exp(rng.uniform(np.log(24), np.log(1500)))
            index = np.floor(np.cumsum(x + y) / (day * 0.65))
            y[1:] += np.diff(index).clip(0, 3) * day * 0.35
        start, end, T = _observe(x, y, T)
        if T >= MIN_LENGTH and len(start) >= 25:
            return start, end, T


def simple_device(rng):
    """Device with log-normal durations and exponential pauses."""
    n = 6000
    while True:
        median = rng.uniform(np.log(0.03), np.log(8.0))
        x = np.exp(median + rng.uniform(0.06, 1.0) * rng.normal(size=n))
        y = np.exp(rng.uniform(np.log(0.5), np.log(100.0))) * rng.exponential(size=n)
        start, end, T = _observe(x, y, _length(rng))
        if T >= MIN_LENGTH and len(start) >= 25:
            return start, end, T
