"""OFFBEAT estimator: the proposal of the duration network determines the
starting weights and the pseudo-counts of the semi-Markov likelihood.

An estimate consists of the log quantiles of the event duration, the log event
rate, and the log mean duration, in units of the sampling period.
"""
import numpy as np
from scipy.optimize import nnls

from .features import features
from .likelihood import (COMPONENTS, DURATIONS, LEVELS, PAUSES, QUANTILES,
                         duration_quantiles, em, erlang_cdf, log_mean, prepare)
from .schedules import on_time_ratio

KAPPA = 1.0                            # events that the proposal corresponds to
SMALL, PAUSE_PRIOR, UPDATES = 0.02, 0.3, 20
_GRID = np.linspace(np.log(0.005), np.log(300.0), 80)
_CDF = erlang_cdf(np.exp(_GRID), DURATIONS)


def component_weights(quantiles):
    """Weights of the components that are closest to given log quantiles."""
    target = np.interp(_GRID, quantiles, QUANTILES, left=0.0, right=1.0)
    w, _ = nnls(np.r_[_CDF, 5 * np.ones((1, COMPONENTS))], np.r_[target, 5.0])
    w = w + 1e-4
    return w / w.sum()


def maximize_likelihood(t, b, quantiles, kappa=KAPPA, levels=LEVELS):
    """Log quantiles and log mean duration after the EM updates."""
    prior_on = kappa * component_weights(quantiles) + SMALL
    w, *_ = em(prepare(t, b, levels), prior_on, np.full(PAUSES, PAUSE_PRIOR),
               iterations=UPDATES, levels=levels)
    return duration_quantiles(w), log_mean(w)


def _features(samples):
    return features(*samples)


def _maximize(args):
    return maximize_likelihood(*args)


class Offbeat:
    """Estimator for a list of sample sequences (t, b, length)."""

    def __init__(self, networks, pool=None):
        self.networks, self.map = networks, (pool.map if pool else lambda f, x: list(map(f, x)))

    def proposal(self, samples):
        """Log quantiles, log mean duration, and log on-time ratio."""
        x, z, ratio = (np.stack(f) for f in zip(*self.map(_features, samples)))
        return (*self.networks(x, z), ratio)

    def __call__(self, samples, kappa=KAPPA, levels=LEVELS):
        proposal, _, ratio = self.proposal(samples)
        out = self.map(_maximize, [(t, b, q, kappa, levels)
                                   for (t, b, _), q in zip(samples, proposal)])
        return [(q, float(r - mean), mean) for (q, mean), r in zip(out, ratio)]


def semi_markov(t, b, length, prior_on=SMALL, prior_off=SMALL, iterations=30,
                error_rate=0.0, levels=LEVELS):
    """Semi-Markov likelihood that starts from equal weights."""
    prior_on = np.broadcast_to(np.asarray(prior_on, float), COMPONENTS)
    w, *_ = em(prepare(t, b, levels), prior_on, np.full(PAUSES, prior_off),
               iterations=iterations, error_rate=error_rate, levels=levels)
    ratio, mean = on_time_ratio(b, length), log_mean(w)
    if error_rate:
        ratio = max((ratio - error_rate) / (1 - 2 * error_rate), 1e-4)
    return duration_quantiles(w), float(np.log(ratio + (0 if error_rate else 1e-9)) - mean), mean
