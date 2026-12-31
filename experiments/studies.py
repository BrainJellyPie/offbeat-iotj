"""Further studies of the paper and its supplementary material.

Writes results/<study>.csv with one row per method and case.
Usage: python experiments/studies.py [study ...] [--signals N]
Without arguments, all studies run one after the other: time_scales,
follow_up_intervals, fewer_samples, one_period, practical_conditions,
persistent_errors, long_gaps, clock_errors, slow_sensors, unprepared_appliances,
use_of_proposal, number_of_updates, weight_of_proposal, alternatives,
simulated_ranges, event_rate_intervals, reference_errors, second_set,
frequent_cycling.
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offbeat import training_data
from offbeat.config import (ALL_PERIODS, DELTA, DEVICES, MINUTES, PERIODS, RESULTS, WORKERS,
                            make_folders)
from offbeat.estimator import (KAPPA, PAUSE_PRIOR, SMALL, UPDATES, Offbeat, component_weights,
                               semi_markov)
from offbeat.evaluation import (METHODS, NETWORK_METHODS, apply, copies, generator, make_case,
                                make_cases, median_duration, model_path, rows, select, signals)
from offbeat.likelihood import (COMPONENTS, DURATIONS, LONG_LEVELS, PAUSES, QUANTILES,
                                duration_quantiles, em, em_update, log_mean, prepare)
from offbeat.network import Ensemble
from offbeat.schedules import on_time_ratio, sample

SEVEN = ("OFFBEAT", "Semi-Markov", *NETWORK_METHODS, "Inverse weighting", "Uncorrected")
REFRIGERATION = ("REFIT-1 Fridge", "REFIT-1 Freezer", "REFIT-1 Freezer 2", "REFIT-4 Fridge",
                 "REFIT-4 Freezer", "REFIT-4 Fridge-freezer", "REFIT-11 Fridge-freezer")
SHORT = 0.06                        # twice the shortest interval
ARGS = argparse.Namespace(signals=None)


class Study:
    """Collects the rows of a study and writes them after each step."""

    def __init__(self, name, pool, data=None):
        self.name, self.pool, self.table = name, pool, []
        self.data, left_out = data or signals(), copies()
        self.all_names = list(self.data)
        self.names = select([n for n in self.data if n not in left_out], ARGS.signals)
        self.begin = time.time()

    def write(self, *message):
        pd.DataFrame(self.table).to_csv(RESULTS / f"{self.name}.csv", index=False)
        print(self.name, *message, f"{time.time() - self.begin:.0f} s", flush=True)

    def compare(self, methods, cases, schedule, **labels):
        for method in methods:
            estimates = apply(method, cases, schedule, self.pool)
            self.table += rows(cases, estimates, method=method, schedule=schedule, **labels)

    def add(self, method, cases, estimates, schedule="doubling", **labels):
        self.table += rows(cases, estimates, method=method, schedule=schedule, **labels)

    def likelihood(self, cases, **options):
        """Estimates of the semi-Markov likelihood with other settings."""
        return self.pool.map(_likelihood, [(c["samples"], options) for c in cases], chunksize=4)

    def subset(self, n=120, seed=0):
        """The same number of signals of each kind, selected at random."""
        rng, kinds = np.random.default_rng(seed), {}
        for name in self.all_names:
            kinds.setdefault(self.data[name]["kind"], []).append(name)
        chosen = [k for names in kinds.values() for k in rng.permutation(names)[:n // len(kinds)]]
        return [k for k in chosen if k in self.names]

    def main_cases(self):
        """The 780 cases of the first repetition with the doubling schedule."""
        return [(period, make_cases(self.data, self.names, "doubling", period, 0))
                for period in PERIODS]


def _likelihood(args):
    samples, options = args
    return semi_markov(*samples, **options)


def without_short(limit=SHORT):
    """Pseudo-counts that exclude the components below a duration."""
    return np.where(DURATIONS < limit, 0.0, SMALL)


# ---------------------------------------------------------------- time scales

def time_scales(pool):
    s = Study("time_scales", pool)
    for schedule in ("doubling", "constant", "paired", "periodic"):
        for period in ALL_PERIODS:
            cases = make_cases(s.data, s.names, schedule, period, "scale", longest=4000)
            methods = SEVEN if schedule == "periodic" else ("OFFBEAT", "Semi-Markov")
            s.compare(methods, cases, schedule, period=period)
            if schedule == "doubling":
                s.add("Without short components", cases,
                      s.likelihood(cases, prior_on=without_short()), period=period)
            s.write(schedule, period)


def follow_up_intervals(pool):
    s = Study("follow_up_intervals", pool)
    variants = {"Constant, 0.03": ("constant", dict(step=0.03)),
                "Constant, 0.48": ("constant", dict(step=0.48)),
                "Adaptive, once": ("adaptive once", {}),
                "Adaptive, repeated": ("adaptive repeated", {}),
                "Factor 1.5": ("doubling", dict(factor=1.5)),
                "Factor 3": ("doubling", dict(factor=3.0)),
                "Factor 4": ("doubling", dict(factor=4.0))}
    for name, (schedule, settings) in variants.items():
        for period in ALL_PERIODS:
            cases = make_cases(s.data, s.names, schedule, period, "scale", longest=4000,
                               **settings)
            s.compare(("Semi-Markov",), cases, schedule, period=period, intervals=name)
        s.write(name)


def fewer_samples(pool):
    """The same recordings with 8,000 / period samples."""
    s = Study("fewer_samples", pool)
    names = [n for n in s.names if s.data[n]["start"][-1] - s.data[n]["start"][0]
             >= 4800 * median_duration(s.data[n])]
    methods = {"doubling": ("OFFBEAT", "Semi-Markov", "Transformer", "Markov"),
               "constant": ("OFFBEAT", "Semi-Markov"),
               "periodic": (*SEVEN, "Markov")}
    for schedule in methods:
        periods = PERIODS + (16.0,)
        if schedule == "periodic":
            periods = (0.125, 0.25, 0.5) + periods
        for period in periods:
            cases = make_cases(s.data, names, schedule, period, "budget",
                               longest=int(8000 / period))
            dense = ("Uncorrected", "Inverse weighting", "Semi-Markov")
            s.compare(dense if period < 1 else methods[schedule], cases, schedule, period=period)
            s.write(schedule, period)


def one_period(pool):
    """The same sampling period in minutes for all signals."""
    s = Study("one_period", pool)
    for minutes in MINUTES:
        for schedule in ("doubling", "periodic"):
            cases = make_cases(s.data, s.names, schedule, minutes, "minutes", period=minutes)
            methods = ("OFFBEAT", "Semi-Markov", *NETWORK_METHODS, "Uncorrected")
            s.compare(methods, cases, schedule, minutes=minutes)
            if schedule == "doubling":
                s.add("Without short components", cases,
                      s.likelihood(cases, prior_on=without_short()), minutes=minutes)
        for step in (0.03, 0.12, 0.48):
            cases = make_cases(s.data, s.names, "constant", minutes, "minutes", period=minutes,
                               seed_schedule="doubling", step=step)
            s.compare(("Semi-Markov",), cases, "constant", minutes=minutes, step=step)
        s.write(minutes, "min")


# ---------------------------------------------------------- practical sensors

def lose_messages(case, share, size=100):
    """Removes messages of 100 samples at random, except the first one."""
    t, b, length = case["samples"]
    received = generator(case["signal"], share).random(len(t) // size + 1) >= share
    keep = np.repeat(received, size)[:len(t)]
    keep[:size] = True
    return dict(case, samples=(t[keep], b[keep], length[keep]))


def practical_conditions(pool):
    s = Study("practical_conditions", pool)
    names, pair = s.subset(), ("OFFBEAT", "Semi-Markov")
    for schedule in ("doubling", "periodic"):
        methods = pair if schedule == "doubling" else (*pair, *NETWORK_METHODS)
        for rate in (0.0, 0.001, 0.003, 0.01, 0.03):
            cases = make_cases(s.data, names, schedule, 4.0, "robust", error_rate=rate, readings=5)
            s.compare(methods, cases, schedule, condition="wrong readings", level=rate)
        cases = make_cases(s.data, names, schedule, 4.0, "robust")
        for share in (0.05, 0.1, 0.2, 0.4):
            received = [lose_messages(c, share) for c in cases]
            received = [c for c in received if c["samples"][1].sum() >= 3]
            s.compare(methods, received, schedule, condition="lost messages", level=share)
        for longest in (500, 1000, 2000, 4000):
            cases = make_cases(s.data, names, schedule, 4.0, "robust", longest=longest)
            s.compare(methods, cases, schedule, condition="samples", level=longest)
        s.write(schedule)


def persistent_errors(pool):
    """Wrong readings that persist through all readings of a sample."""
    s = Study("persistent_errors", pool)
    names = s.subset()
    for schedule in ("doubling", "periodic"):
        for rate in (0.001, 0.003, 0.01, 0.03):
            cases = make_cases(s.data, names, schedule, 4.0, "robust", longest=4000,
                               error_rate=rate)
            s.add("Error rate ignored", cases, s.likelihood(cases), schedule, level=rate)
            factors = (1.0, 0.5, 2.0) if schedule == "doubling" and rate > 0.001 else (1.0,)
            for factor in factors:
                s.add("Error rate assumed", cases, s.likelihood(cases, error_rate=rate * factor),
                      schedule, level=rate, assumed=rate * factor)
            s.write(schedule, rate)


def long_gaps(pool):
    """Full length of the intervals without samples after lost messages."""
    s = Study("long_gaps", pool)
    cases = make_cases(s.data, s.subset(), "doubling", 4.0, "robust")
    offbeat = Offbeat(Ensemble.load(model_path("OFFBEAT", "doubling")), pool)
    for share in (0.1, 0.4):
        received = [lose_messages(c, share) for c in cases]
        for limited in (True, False):
            options = {} if limited else dict(levels=LONG_LEVELS)
            samples = [c["samples"] for c in received]
            s.add("OFFBEAT", received, offbeat(samples, **options), level=share, limited=limited)
            s.add("Semi-Markov", received, s.likelihood(received, **options), level=share,
                  limited=limited)
    s.write()


def clock_errors(pool):
    s = Study("clock_errors", pool)
    for jitter, drift in ((0.0, 0.0), (0.003, 1e-4), (0.009, 1e-4), (0.009, 1e-3)):
        cases = make_cases(s.data, s.subset(), "doubling", 4.0, "clockerr", jitter=jitter,
                           drift=drift)
        s.compare(("OFFBEAT", "Semi-Markov"), cases, "doubling", jitter=jitter, drift=drift)
    s.write()


def slow_sensors(pool):
    """Longer shortest intervals with networks for the respective schedule."""
    s = Study("slow_sensors", pool)
    for delta in (0.06, 0.12):
        settings = dict(delta=delta)
        data = training_data.feature_set(pool, "doubling", DEVICES // 2, settings=settings)
        offbeat = Offbeat(Ensemble.train(data), pool)
        for repetition in range(3):
            cases = make_cases(s.data, s.names, "doubling", 4.0, f"slow{repetition}", **settings)
            s.add("OFFBEAT", cases, offbeat([c["samples"] for c in cases]), delta=delta,
                  repetition=repetition + 1)
            s.add("Semi-Markov", cases, s.likelihood(cases), delta=delta,
                  repetition=repetition + 1)
        s.write(delta)


def unprepared_appliances(pool):
    """States of the appliances without closed pauses."""
    s, unprepared = Study("unprepared_appliances", pool), signals("unprepared")
    names = [n for n in s.names if s.data[n]["kind"] == "Appliance" and n in unprepared]
    for schedule in ("doubling", "periodic"):
        cases = [make_case(n, unprepared[n], schedule, 4.0, "raw",
                           period=4 * median_duration(s.data[n])) for n in names]
        s.compare(("OFFBEAT", "Semi-Markov", *NETWORK_METHODS), [c for c in cases if c], schedule)
    s.write()


# ------------------------------------------------------------ prior knowledge

def _start(args):
    """Use of the proposal in the pseudo-counts and as starting weights."""
    (t, b, length), proposal, ratio, in_prior, as_start = args
    w, equal = component_weights(proposal) + SMALL, np.full(COMPONENTS, SMALL)
    prior_on = KAPPA * component_weights(proposal) + SMALL if in_prior else equal
    start = w / w.sum() if as_start else np.full(COMPONENTS, 1 / COMPONENTS)
    pauses = np.full(PAUSES, PAUSE_PRIOR)
    w, *_ = em(prepare(t, b), prior_on, pauses, start=(start, pauses / pauses.sum()),
               iterations=UPDATES)
    return duration_quantiles(w), float(ratio - log_mean(w)), log_mean(w)


def use_of_proposal(pool):
    s = Study("use_of_proposal", pool)
    offbeat = Offbeat(Ensemble.load(model_path("OFFBEAT", "doubling")), pool)
    for period, cases in s.main_cases():
        proposals, _, ratios = offbeat.proposal([c["samples"] for c in cases])
        for in_prior in (False, True):
            for as_start in (False, True):
                jobs = [(c["samples"], q, r, in_prior, as_start)
                        for c, q, r in zip(cases, proposals, ratios)]
                s.add("OFFBEAT", cases, pool.map(_start, jobs, chunksize=4), period=period,
                      in_prior=in_prior, as_start=as_start)
    s.write()


def _updates(args):
    """Estimates after different numbers of updates without the stopping rule."""
    (t, b, length), prior_on, prior_off, ratio, kept = args
    record, out = prepare(t, b), []
    w, v = prior_on / prior_on.sum(), prior_off / prior_off.sum()
    for n in range(1, max(kept) + 1):
        w, v, _, _, ll = em_update(record, w, v, prior_on, prior_off)
        if n in kept:
            out.append((duration_quantiles(w), float(ratio - log_mean(w)), log_mean(w)))
    return out


def number_of_updates(pool):
    s, kept = Study("number_of_updates", pool), (5, 10, 20, 30, 50, 100)
    offbeat = Offbeat(Ensemble.load(model_path("OFFBEAT", "doubling")), pool)
    small, pauses = np.full(COMPONENTS, SMALL), np.full(PAUSES, PAUSE_PRIOR)
    for period, cases in s.main_cases():
        proposals, _, ratios = offbeat.proposal([c["samples"] for c in cases])
        for method in ("OFFBEAT", "Proposal not used", "Semi-Markov"):
            jobs = []
            for c, q, r in zip(cases, proposals, ratios):
                if method == "OFFBEAT":
                    job = KAPPA * component_weights(q) + SMALL, pauses, r
                elif method == "Proposal not used":
                    job = small, pauses, r
                else:
                    ratio = np.log(on_time_ratio(*c["samples"][1:]) + 1e-9)
                    job = small, np.full(PAUSES, SMALL), ratio
                jobs.append((c["samples"], *job, kept))
            for n, estimates in zip(kept, zip(*pool.map(_updates, jobs, chunksize=2))):
                s.add(method, cases, estimates, period=period, updates=n)
            s.write(period, method)


def weight_of_proposal(pool):
    s = Study("weight_of_proposal", pool)
    offbeat = Offbeat(Ensemble.load(model_path("OFFBEAT", "doubling")), pool)
    for period in (2.0, 8.0):
        cases = make_cases(s.data, s.names, "doubling", period, 0)
        for kappa in (0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
            s.add("OFFBEAT", cases, offbeat([c["samples"] for c in cases], kappa=kappa),
                  period=period, kappa=kappa)
    s.write()


def alternatives(pool):
    """Alternatives to the proposal of the network."""
    s = Study("alternatives", pool)
    offbeat = Offbeat(Ensemble.load(model_path("OFFBEAT", "doubling")), pool)
    simulated = training_data.load("doubling")["quantiles"][:4000]
    average = np.mean([component_weights(q) for q in simulated], 0)
    settings = {f"Equal, {c:g} per component": dict(prior_on=c, prior_off=max(c, SMALL))
                for c in (0.005, 0.02, 0.05, 0.077, 0.3, 1.0)}
    for weight in (1, 10):
        settings[f"Simulated average, weight {weight}"] = dict(
            prior_on=weight * average + SMALL, prior_off=PAUSE_PRIOR, iterations=UPDATES)
    settings["Without short components"] = dict(prior_on=without_short())
    for period, cases in s.main_cases():
        for name, options in settings.items():
            s.add(name, cases, s.likelihood(cases, **options), period=period)
        samples = [c["samples"] for c in cases]
        quantiles, means, ratios = offbeat.proposal(samples)
        s.add("Network without the likelihood", cases, list(zip(quantiles, ratios - means, means)),
              period=period)
        s.add("OFFBEAT", cases, offbeat(samples), period=period)
        s.write(period)
    for period in PERIODS:
        cases = make_cases(s.data, s.names, "periodic", period, 0)
        s.add("Without short components", cases, s.likelihood(cases, prior_on=without_short()),
              "periodic", period=period)
    s.write("periodic")


def simulated_ranges(pool):
    """Networks trained with narrower sets of simulated devices."""
    s = Study("simulated_ranges", pool)
    sets = {"Single log-normal family": dict(simple=True),
            "Long events only": dict(duration_range=(1.0, 30.0)),
            "Short events only": dict(duration_range=(0.01, 0.3))}
    main_cases = s.main_cases()
    for name, options in sets.items():
        data = training_data.feature_set(pool, "doubling", 4000, first=60_000_000, **options)
        offbeat = Offbeat(Ensemble.train(data, repetition=7), pool)
        for period, cases in main_cases:
            samples = [c["samples"] for c in cases]
            quantiles, means, ratios = offbeat.proposal(samples)
            s.add("Network without the likelihood", cases,
                  list(zip(quantiles, ratios - means, means)), period=period, devices=name)
            s.add("OFFBEAT", cases, offbeat(samples), period=period, devices=name)
        s.write(name)


# -------------------------------------------- uncertainty and reference errors

def _leave_out(args):
    """Log event rate and its standard error if each tenth of the samples is left
    out in turn."""
    (t, b, length), proposal = args
    prior_on = KAPPA * component_weights(proposal) + SMALL
    pauses, rates = np.full(PAUSES, PAUSE_PRIOR), []
    w, v, *_ = em(prepare(t, b), prior_on, pauses, iterations=UPDATES)

    def log_rate(w, b, length):
        return float(np.log(on_time_ratio(b, length) + 1e-9)) - log_mean(w)

    limits = np.linspace(0, len(t), 11).astype(int)
    for first, last in zip(limits[:-1], limits[1:]):
        keep = np.ones(len(t), bool)
        keep[first:last] = False
        if b[keep].sum() >= 3:
            part, *_ = em(prepare(t[keep], b[keep]), prior_on, pauses, start=(w, v), iterations=8)
            rates.append(log_rate(part, b[keep], length[keep]))
    n, rates = len(rates), np.array(rates)
    return log_rate(w, b, length), float(np.sqrt((n - 1) / n * ((rates - rates.mean()) ** 2).sum()))


def event_rate_intervals(pool):
    """Standard errors of the event rate for real signals and simulated devices."""
    s = Study("event_rate_intervals", pool)
    offbeat = Offbeat(Ensemble.load(model_path("OFFBEAT", "doubling")), pool)
    sets = {f"signals, period {p:g}": [(c["samples"], len(c["durations"]) / c["T"]) for c in
                                       make_cases(s.data, s.names, "doubling", p, "interval")]
            for p in (4.0, 2.0)}
    devices = 400 if ARGS.signals is None else ARGS.signals
    sets["simulated"] = [(samples, len(start) / T) for samples, start, _, T in (
        training_data.observed_device(55_000_000 + i, "doubling") for i in range(devices))]
    for name, cases in sets.items():
        samples = [c[0] for c in cases]
        jobs = list(zip(samples, offbeat.proposal(samples)[0]))
        for (_, rate), (found, error) in zip(cases, pool.map(_leave_out, jobs, chunksize=4)):
            s.table.append(dict(set=name, log_rate=found, standard_error=error,
                                true=float(np.log(rate))))
        s.write(name)
    # Deviation of the model that yields a coverage of 90% for the simulated devices
    d, z = pd.DataFrame(s.table), 1.645
    deviation = (d.log_rate - d.true).abs()

    def covered(rows, model):
        return deviation[rows] < z * np.sqrt(d.standard_error[rows] ** 2 + model**2)

    grid = np.arange(0, 2, 0.01)
    model = next(x for x in grid if covered(d.set == "simulated", x).mean() >= 0.9)
    print(f"deviation of the model {model:.2f}")
    for name in list(sets)[:2]:
        half = z * np.sqrt(d.standard_error[d.set == name] ** 2 + model**2)
        print(f"{name}: coverage {100 * covered(d.set == name, model).mean():.0f}%, "
              f"median factor {np.exp(half.median()):.1f}")


def reference_errors(pool):
    """Duration errors of a single distribution for all signals and of the closest
    mixture of the Erlang components."""
    s, limit = Study("reference_errors", pool), np.log(DELTA)

    def add(reference, cases, quantiles, **labels):
        for c, q in zip(cases, quantiles):
            true = np.log(np.quantile(c["durations"], QUANTILES))
            error = np.abs(np.maximum(q, limit) - np.maximum(true, limit)).mean()
            s.table.append(dict(reference=reference, signal=c["signal"], kind=c["kind"],
                                duration=float(error), **labels))

    def medians(cases, weights):
        """Weighted medians of the quantiles."""
        q = np.log([np.quantile(c["durations"], QUANTILES) for c in cases])
        order = np.argsort(np.maximum(q, limit), axis=0)
        total = np.cumsum(np.asarray(weights)[order], axis=0) / np.sum(weights)
        first = np.array([np.searchsorted(total[:, j], 0.5) for j in range(q.shape[1])])
        return q[order[first, range(q.shape[1])], range(q.shape[1])]

    cases = [c for _, cs in s.main_cases() for c in cs]
    count = pd.Series([c["signal"] for c in cases]).value_counts()
    single = medians(cases, [1 / count[c["signal"]] for c in cases])
    add("single distribution", cases, [single] * len(cases))
    closest = [duration_quantiles(component_weights(np.log(np.quantile(c["durations"], QUANTILES))))
               for c in cases]
    add("closest mixture", cases, closest)
    for minutes in MINUTES:
        cases = make_cases(s.data, s.names, "doubling", minutes, "minutes", period=minutes)
        add("single distribution", cases, [medians(cases, np.ones(len(cases)))] * len(cases),
            minutes=minutes)
    s.write()
    d = pd.DataFrame(s.table).fillna({"minutes": 0})
    print(d.groupby(["reference", "minutes", "signal"]).duration.mean()
          .groupby(["reference", "minutes"]).mean().round(2).to_string())


# ----------------------------------------------------- unseen recordings, faults

def second_set(pool):
    """All sensors and badges and 117 activities of the second set."""
    data = signals("second")
    s = Study("second_set", pool, data)
    activities = [n for n in data if data[n]["kind"] == "Activity"]
    chosen = np.random.default_rng(0).permutation(len(activities))[:117]
    chosen = {activities[i] for i in chosen}
    names = [n for n in s.names if data[n]["kind"] != "Activity" or n in chosen]
    for schedule in ("doubling", "periodic"):
        for period in PERIODS:
            cases = make_cases(data, names, schedule, period, "extra")
            s.compare(METHODS, cases, schedule, period=period)
            s.write(schedule, period)


def cycling_cases(data, schedule, factors, per_hour=1, *labels):
    """Windows of two weeks of the refrigerators and freezers. The recordings are
    compressed in time by a factor, which multiplies the number of starts."""
    period, length, cases = 60.0 / per_hour, 336 * per_hour, []
    for name in REFRIGERATION:
        start = (data[name]["start"] - data[name]["start"][0]) / period
        end = (data[name]["end"] - data[name]["start"][0]) / period
        windows = int(end[-1] // length)
        for factor in factors:
            for window in range(int(windows // factor)):
                a = window * length * factor
                keep = (start >= a) & (start < a + length * factor)
                s = (start[keep] - a) / factor
                e = np.minimum((end[keep] - a) / factor, length)
                if len(s) < 40:                     # gap in the recording
                    continue
                rng = generator(name, schedule, factor, window, "cool", *labels)
                samples = sample(schedule, s, e, length, rng)
                if samples[1].sum() >= 5:
                    cases.append(dict(signal=name, factor=factor, window=window, samples=samples,
                                      rate=len(s) / length))
    return cases


def frequent_cycling(pool):
    s = Study("frequent_cycling", pool)
    factors = (1.0, 1.25, 1.5, 2.0, 3.0)
    settings = [("doubling", factors, 1, SEVEN[:2] + ("Uncorrected",)),
                ("periodic", factors, 1, tuple(m for m in SEVEN if m != "Inverse weighting"))]
    settings += [("periodic", (1.0, 2.0), k, ("Semi-Markov", "Uncorrected")) for k in (2, 3, 4, 6)]
    settings += [(c, (1.0, 2.0), 1, ("Semi-Markov", "Uncorrected")) for c in ("random", "paired")]
    for schedule, used, per_hour, methods in settings:
        labels = () if len(used) == 5 else (per_hour,)
        cases = cycling_cases(s.data, schedule, used, per_hour, *labels)
        for method in methods:
            for c, e in zip(cases, apply(method, cases, schedule, pool)):
                s.table.append(dict(method=method, schedule=schedule, per_hour=per_hour,
                                    signal=c["signal"], factor=c["factor"], window=c["window"],
                                    log_rate=float(e[1]), true=float(np.log(c["rate"]))))
        s.write(schedule, per_hour, "per hour")


STUDIES = (time_scales, follow_up_intervals, fewer_samples, one_period, practical_conditions,
           persistent_errors, long_gaps, clock_errors, slow_sensors, unprepared_appliances,
           use_of_proposal, number_of_updates, weight_of_proposal, alternatives,
           simulated_ranges, event_rate_intervals, reference_errors, second_set,
           frequent_cycling)

if __name__ == "__main__":
    known = {f.__name__: f for f in STUDIES}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("studies", nargs="*", choices=[*known, []], metavar="study",
                        help=", ".join(known))
    parser.add_argument("--signals", type=int, metavar="N", help="use only N signals (test)")
    ARGS = parser.parse_args()
    make_folders()
    with mp.Pool(WORKERS) as pool:
        for name in ARGS.studies or known:
            known[name](pool)
