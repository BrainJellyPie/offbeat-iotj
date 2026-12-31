"""The 198 features of the duration network."""
import numpy as np

from .likelihood import (COMPONENTS, PAUSES, QUANTILES, duration_quantiles, em,
                         log_mean, log_rate, prepare)
from .schedules import on_time_ratio

INTERVALS = np.array([0, .045, .07, .11, .17, .26, .4, .6, .85, 1.15, 1.5, 2., 3., 1e9])
BOUNDS = np.array([0, .05, .09, .16, .28, .5, .85, 1.3, 2.1, 3.2, 5.5, 10., 25., 80., 1e9])
LAGS = (1, 2, 3, 4, 6, 8, 12, 24, 48, 96)


def _bounds(t, b, state):
    """Shortest and longest duration of each observed event or pause."""
    k = np.flatnonzero(b[1:] != b[:-1]) + 1
    if len(k) < 2:
        return np.zeros(0), np.zeros(0)
    s, e = k[:-1], k[1:]
    m = b[s] == state
    s, e = s[m], e[m]
    return t[e - 1] - t[s], t[e] - t[s - 1]


def sample_features(t, b, length):
    """125 values that are obtained directly from the samples."""
    b = b.astype(int)
    before, after = b[:-1], b[1:]
    n = len(INTERVALS) - 1
    i = np.clip(np.digitize(np.diff(t), INTERVALS) - 1, 0, n - 1)
    p, T, out = on_time_ratio(b, length), t[-1], []
    for state in (0, 1):                             # changes for each interval
        count = np.bincount(i, before == state, n)
        changed = np.bincount(i, (before == state) & (after != state), n)
        out += [np.log((changed + 0.25) / (count + 0.5)), np.log1p(count) / 8]
    for state in (0, 1):                             # bounds of the durations
        low, high = _bounds(t, b, state)
        m = len(low)
        out += [np.histogram(low, BOUNDS)[0] / max(1, m),
                np.histogram(high, BOUNDS)[0] / max(1, m), [np.log1p(m) / 8]]
    u = b[length > 0]                                # autocorrelation
    q = u.mean()
    z, m = u - q, len(u)
    out += [[(z[lag:] * z[:-lag]).mean() / (q * (1 - q) + 1e-6) if m > lag else 0.0
             for lag in LAGS]]
    out += [[np.log(p + 1e-5), np.log(1 - p + 1e-5), np.log(T) / 8,
             np.log(b.sum() + 1) / 8, len(u) / T]]
    return np.concatenate([np.atleast_1d(np.asarray(f, float)) for f in out])


def features(t, b, length):
    """Sample features, 73 values of the semi-Markov likelihood, and the log
    on-time ratio."""
    x = sample_features(t, b, length)
    w, v, n_on, n_off, ll = em(prepare(t, b), np.full(COMPONENTS, 0.3),
                               np.full(PAUSES, 0.3), iterations=12)
    mean = log_mean(w)
    ratio = np.log(on_time_ratio(b, length) + 1e-5)
    z = np.concatenate([duration_quantiles(w), np.log(w + 1e-4), np.log(v + 1e-4),
                        np.log1p(n_on), np.log1p(n_off),
                        [log_rate(w, v), mean, ratio - mean, ll / len(t),
                         np.log1p(n_on.sum())]])
    return x.astype(np.float32), z.astype(np.float32), np.float32(ratio)


def training_example(samples, start, end, T):
    """Features and true values of one simulated device."""
    x, z, ratio = features(*samples)
    u = end - start
    return dict(x=x, z=z, ratio=ratio,
                quantiles=np.log(np.quantile(u, QUANTILES)).astype(np.float32),
                mean=np.float32(np.log(u.mean())), rate=np.float32(np.log(len(u) / T)))
