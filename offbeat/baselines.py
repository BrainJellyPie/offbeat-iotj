"""Comparison methods without neural networks.

Each method receives the sampling times t, the readings b, and the lengths of
the slots, and returns an estimate as defined in estimator.py.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import lognorm, weibull_min

from .estimator import semi_markov
from .likelihood import QUANTILES
from .schedules import on_time_ratio


def _observed_events(t, b):
    """Times of the negative reading before, the first and last positive, and the
    negative reading after each observed event."""
    k = np.flatnonzero(b[1:] != b[:-1]) + 1
    s, e = k[:-1], k[1:]
    m = b[s] == 1
    s, e = s[m], e[m]
    if len(s) == 0:
        g = np.median(np.diff(t))
        return np.array([[0.0], [g], [g], [2 * g]])
    return np.stack([t[s - 1], t[s], t[e - 1], t[e]])


def _weighted_quantiles(u, w):
    i = np.argsort(u)
    u, w = u[i], w[i]
    return np.interp(QUANTILES, (np.cumsum(w) - 0.5 * w) / w.sum(), np.log(u))


def _log_ratio(b, length):
    return np.log(on_time_ratio(b, length) + 1e-9)


def _midpoints(t, b):
    before, first, last, after = _observed_events(t, b)
    return np.maximum(0.5 * ((after - before) + (last - first)), 1e-3)


def uncorrected(t, b, length):
    """Counts the observed events."""
    u = _midpoints(t, b)
    return _weighted_quantiles(u, np.ones(len(u))), np.log(len(u) / t[-1]), np.log(u.mean())


def inverse_weighting(t, b, length):
    """Weights each observed event with the inverse of its duration."""
    u = _midpoints(t, b)
    w = 1 / u
    mean = np.log((u * w).sum() / w.sum())
    return _weighted_quantiles(u, w), _log_ratio(b, length) - mean, mean


def turnbull(t, b, length, iterations=150):
    """Nonparametric maximum likelihood for interval-censored durations."""
    before, first, last, after = _observed_events(t, b)
    high, low = after - before, np.maximum(last - first, 1e-3)
    u = np.exp(np.linspace(np.log(0.01), np.log(high.max() * 1.01), 160))
    W = (u[None] >= low[:, None]) & (u[None] <= high[:, None])
    W[W.sum(1) == 0, 0] = True
    p = np.ones(len(u)) / len(u)
    for _ in range(iterations):
        q = W * p
        p = (q / (q.sum(1, keepdims=True) + 1e-300)).mean(0)
    return _weighted_quantiles(u, p + 1e-12), np.log(len(high) / t[-1]), np.log((p * u).sum())


def _nelder_mead(f, x0, iterations):
    options = dict(maxiter=iterations, xatol=1e-3, fatol=1e-3)
    return minimize(f, x0, method="Nelder-Mead", options=options).x


def markov(t, b, length):
    """Two-state Markov process in continuous time."""
    b = np.asarray(b).astype(int)
    g, before, after = np.diff(t), b[:-1], b[1:]

    def loss(x):
        start, stop = np.exp(np.clip(x, -12, 8))
        pi, e = start / (start + stop), np.exp(-(start + stop) * g)
        p = np.where(before == 1, pi + (1 - pi) * e, pi * (1 - e))
        return -np.log(np.clip(np.where(after == 1, p, 1 - p), 1e-12, 1)).sum()

    p = on_time_ratio(b, length)
    x = min((_nelder_mead(loss, [np.log(p + 0.001) + s, s], 250) for s in (0.0, 2.0)), key=loss)
    stop = np.exp(x[1])
    quantiles = np.log(-np.log(1 - QUANTILES) / stop)
    return quantiles, _log_ratio(b, length) + np.log(stop), -np.log(stop)


def _parametric(family):
    """Likelihood of the bounds of the observed events, in which each duration is
    weighted by the probability that the samples find an event of this duration."""

    def distribution(x):
        shape, scale = np.exp(np.clip(x[0], *family[1])), np.exp(np.clip(x[1], -5, 8))
        return family[0](shape, scale=scale)

    def estimate(t, b, length):
        events = _observed_events(t, b)
        n = events.shape[1]
        i = np.linspace(0, n - 1, min(400, n)).astype(int)
        before, first, last, after = events
        longest = max(4.0, (after - before).max()) * 2
        u = np.exp(np.linspace(np.log(0.01), np.log(longest), 160))
        g = np.diff(t)[:4000]
        found = 1 - np.maximum(0, g[None] - u[:, None]).sum(1) / g.sum()
        found = np.maximum(found, 1e-5)
        W = np.maximum(0, np.minimum(first[i, None], after[i, None] - u)
                       - np.maximum(before[i, None], last[i, None] - u))
        du = np.gradient(u)

        def loss(x):
            p = distribution(x).pdf(u) * du + 1e-14
            return -np.log(W @ p + 1e-14).sum() + len(i) * np.log((p * found).sum())

        start = [0.0, np.log(np.median(after - before) / 2 + 0.02)]
        d = distribution(_nelder_mead(loss, start, 150))
        mean = float(np.log(np.clip(d.mean(), 0.003, 1e4)))
        return np.log(np.maximum(d.ppf(QUANTILES), 1e-4)), _log_ratio(b, length) - mean, mean

    return estimate


CLASSICAL = {
    "Uncorrected": uncorrected,
    "Inverse weighting": inverse_weighting,
    "Turnbull": turnbull,
    "Weibull": _parametric((weibull_min, (-2, 3))),
    "Log-normal": _parametric((lognorm, (-3, 1.5))),
    "Markov": markov,
    "Semi-Markov": semi_markov,
}


def classical(args):
    """Estimate of a named method. If its optimization fails, the uncorrected
    estimate is used."""
    name, samples = args
    try:
        with np.errstate(all="ignore"):
            return CLASSICAL[name](*samples)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return uncorrected(*samples)
