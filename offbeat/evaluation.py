"""Signals, cases, and measures of error."""
import json
import pickle
import zlib

import numpy as np
import torch

from . import baselines, sequence_networks
from .config import (DELTA, MAX_LENGTH, MIN_EVENTS, MIN_LENGTH, MIN_POSITIVE, MODELS,
                     PROCESSED)
from .estimator import Offbeat
from .likelihood import QUANTILES
from .network import Ensemble
from .schedules import sample

torch.set_num_threads(1)
NETWORK_METHODS = ("mTAN", "GRU-D", "Transformer")
METHODS = ("OFFBEAT", "Semi-Markov", "mTAN", "GRU-D", "Transformer", "Log-normal", "Markov",
           "Weibull", "Inverse weighting", "Turnbull", "Uncorrected")

# Labels that determine the random numbers of each schedule.
SEED_LABELS = {"random": "jitter", "constant": "burst", "doubling": "offbeat",
               "adaptive once": "adaptive", "adaptive repeated": "offbeat"}


def signals(name="main"):
    """Dictionary with the kind and the start and end times (minutes) of the events."""
    with open(PROCESSED / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def copies():
    """Signals that are not evaluated because they repeat another signal."""
    with open(PROCESSED / "copies.json") as f:
        return set(json.load(f))


def select(names, n=None):
    """All names or, for a quick test, n of them at equal distances."""
    names = list(names)
    return names if not n else names[::max(1, len(names) // n)][:n]


def median_duration(signal):
    return np.median(signal["end"] - signal["start"])


def scale(signal, period, longest=MAX_LENGTH):
    """Events in units of the sampling period (minutes) and the observation time.
    Returns None if a condition for a case is not satisfied."""
    start = (signal["start"] - signal["start"][0]) / period
    end = (signal["end"] - signal["start"][0]) / period
    T = min(longest, int(end[-1]))
    keep = start < T
    start, end = start[keep], end[keep]
    if T < MIN_LENGTH or len(start) < MIN_EVENTS:
        return None
    return start, end, T


def generator(*labels):
    labels = [SEED_LABELS.get(a, a) if isinstance(a, str) else a for a in labels]
    return np.random.default_rng(zlib.crc32("|".join(map(str, labels)).encode()))


def make_case(name, signal, schedule, level, tag, period=None, longest=MAX_LENGTH,
              seed_schedule=None, **settings):
    """One case: the samples of one signal and its true values.

    level: sampling period in median event durations, or a label if the period
    is given in minutes. tag and seed_schedule: labels of the random numbers.
    """
    scaled = scale(signal, period or level * median_duration(signal), longest)
    if scaled is None:
        return None
    start, end, T = scaled
    rng = generator(name, level, seed_schedule or schedule, tag)
    samples = sample(schedule, start, end, T, rng, **settings)
    if samples[1].sum() < MIN_POSITIVE:
        return None
    on_time = float((np.minimum(end, T) - start).sum() / T)
    return dict(signal=name, kind=signal["kind"], samples=samples, durations=end - start, T=T,
                on_time=on_time)


def make_cases(data, names, schedule, level, tag, **settings):
    cases = (make_case(n, data[n], schedule, level, tag, **settings) for n in names)
    return [c for c in cases if c]


def errors(estimate, durations, T, limit=DELTA):
    """Errors of one estimate.

    duration: mean absolute error of the log quantiles, in which durations below
    limit are set to it; count: absolute error of the log event rate; ratio:
    signed error of the log event rate; mean: absolute error of the log mean
    duration; unlimited: duration error without the limit.
    """
    q, rate, mean = estimate
    true, low = np.log(np.quantile(durations, QUANTILES)), np.log(limit)
    ratio = float(rate - np.log(len(durations) / T))
    return dict(duration=float(np.abs(np.maximum(q, low) - np.maximum(true, low)).mean()),
                count=abs(ratio), ratio=ratio,
                mean=float(abs(mean - np.log(durations.mean()))),
                unlimited=float(np.abs(q - true).mean()))


def rows(cases, estimates, **labels):
    """One row of a result table for each case."""
    return [dict(labels, signal=c["signal"], kind=c["kind"], **errors(e, c["durations"], c["T"]))
            for c, e in zip(cases, estimates)]


def model_path(method, schedule, repetition=0):
    return MODELS / f"{method}_{schedule}_{repetition}.pt"


_loaded = {}


def _network(args):
    """Estimates of a comparison network, whose file is read once per process."""
    path, samples = args
    if path not in _loaded:
        _loaded[path] = sequence_networks.load(path)
    return _loaded[path].estimate(*samples)


def apply(method, cases, schedule, pool, repetition=0, **options):
    """Estimates of a named method for a list of cases."""
    samples = [c["samples"] for c in cases]
    if not samples:
        return []
    if method == "OFFBEAT":
        path = model_path(method, schedule, repetition)
        if path not in _loaded:
            _loaded[path] = Ensemble.load(path)
        return Offbeat(_loaded[path], pool)(samples, **options)
    if method in NETWORK_METHODS:
        path = model_path(method, schedule, repetition)
        return pool.map(_network, [(path, s) for s in samples], chunksize=4)
    return pool.map(baselines.classical, [(method, s) for s in samples], chunksize=4)
