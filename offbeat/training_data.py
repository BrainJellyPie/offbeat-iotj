"""Simulated devices observed with a schedule."""
import numpy as np

from .config import SIMULATED
from .features import training_example
from .likelihood import QUANTILES
from .schedules import sample
from .simulation import device, simple_device

FIRST_SEED, MIN_POSITIVE = 7_000_000, 6


def observed_device(seed, schedule, model=device, settings=None, **ranges):
    """Samples and events of one device with at least six positive readings."""
    rng = np.random.default_rng(seed)
    while True:
        start, end, T = model(rng, **ranges)
        samples = sample(schedule, start, end, T, rng, **(settings or {}))
        if samples[1].sum() >= MIN_POSITIVE:
            return samples, start, end, T


def _example(args):
    seed, schedule, model, settings, ranges = args
    return training_example(*observed_device(seed, schedule, model, settings, **ranges))


def _sequence(args):
    samples, start, end, _ = observed_device(*args)
    u = end - start
    return samples, np.log(np.quantile(u, QUANTILES)), np.log(u.mean())


def feature_set(pool, schedule, n, first=FIRST_SEED, simple=False, settings=None, **ranges):
    """Arrays with the features and the true values of n devices."""
    model = simple_device if simple else device
    jobs = [(first + i, schedule, model, settings, ranges) for i in range(n)]
    examples = pool.map(_example, jobs, chunksize=20)
    return {k: np.stack([e[k] for e in examples]) for k in examples[0]}


def sequences(pool, schedule, n, first=FIRST_SEED):
    """Samples, log quantiles, and log mean duration of the same devices."""
    return pool.map(_sequence, [(first + i, schedule) for i in range(n)], chunksize=20)


def path(schedule):
    return SIMULATED / f"{schedule}.npz"


def load(schedule):
    with np.load(path(schedule)) as f:
        return {k: f[k] for k in f.files}
