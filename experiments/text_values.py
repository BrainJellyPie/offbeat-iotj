"""Calculates values that appear in the text of the supplementary material but not
in its tables.

Writes results/text_values.csv with the section, a description, and the value.
Sections whose results are missing are left out. The sections S-VII and S-IX also
use the prepared signals and the networks for the doubling schedule.
Usage: python experiments/text_values.py [--signals N]
"""
import argparse
import multiprocessing as mp
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import erlang, lognorm, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from information import equal_samples
from offbeat.config import DELTA, PERIODS, RESULTS, WORKERS, make_folders
from offbeat.detection import counts, relative_rates
from offbeat.detection import select as select_rows
from offbeat.estimator import KAPPA, PAUSE_PRIOR, SMALL, Offbeat, component_weights
from offbeat.evaluation import (apply, copies, make_cases, median_duration, model_path, select,
                                signals)
from offbeat.likelihood import COMPONENTS, PAUSES, QUANTILES, em_update, prepare
from offbeat.network import Ensemble
from tables import best_periodic, equal_error_factor

SHORT = 2 * DELTA
RESOLUTION = {"Appliance": 8 / 60, "Compressor": 13 / 60, "Contact": 20 / 60,
              "EV charger": 1.0}                       # minutes
ESTIMATORS = ("Uncorrected", "Semi-Markov", "mTAN", "GRU-D", "Transformer", "OFFBEAT")
ARGS = argparse.Namespace(signals=None)


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def names_of(data):
    left_out = copies()
    return select([n for n in data if n not in left_out], ARGS.signals)


def by_signal(d, error="duration"):
    """Mean error of each method and schedule, first averaged for each signal."""
    keys = ["schedule", "method"]
    return d.groupby([*keys, "signal"])[error].mean().groupby(keys).mean()


# --------------------------------------------------------------- S-I, information

def end_time_share(distribution):
    """Information of the follow-up samples of the doubling schedule divided by that
    of the end time for a distribution of the event duration."""
    x = np.exp(np.linspace(np.log(1e-6), np.log(4000.0), 40_001)) * distribution.mean()
    step, survival = np.log(x[1] / x[0]), distribution.sf(x)
    density = survival / distribution.mean()           # of the remaining duration
    left = np.cumsum((density * x)[::-1])[::-1] * step - density * x * step / 2
    keep = left > 1e-13
    log_left = np.where(keep, np.log(np.maximum(left, 1e-300)), 0)
    slope = np.where(keep, -density * x / np.maximum(left, 1e-300), 0)
    end = ((1 - x * distribution.pdf(x) / np.maximum(survival, 1e-300)) ** 2
           * density * x)[survival > 1e-12].sum() * step
    shift = round(np.log(2) / step)                    # samples at x and 2 * x
    a, b = slice(None, -shift), slice(shift, None)
    on = np.where(keep[b], np.exp(np.minimum(log_left[b] - log_left[a], 0)), 0)
    score = on * (slope[b] - slope[a])
    information = np.where(on > 0, score**2 / np.maximum(on * (1 - on), 1e-300), 0)
    return (left[a] * information).sum() * step / np.log(2) / end


def section_1(pool):
    out, n = {}, np.arange(1, 200_000)
    for r in (1.5, 2, 3, 4):
        out[f"factor {r:g}: information relative to the end time, %"] = (
            100 * (1 / (n + 1 / (r - 1)) ** 2).sum() / np.log(r))
        out[f"factor {r:g}: additional samples for ten times the duration"] = (
            np.log(10) / np.log(r))
    for name, d in (("Erlang", erlang(4)), ("log-normal, 0.5", lognorm(0.5)),
                    ("log-normal, 1", lognorm(1.0))):
        out[f"{name}: information relative to the end time, %"] = 100 * end_time_share(d)
    for ratio in (0.01, 0.2):
        for schedule, share in equal_samples(ratio)["share"].items():
            out[f"on-time ratio {100 * ratio:g}%, {schedule}: smallest share of the best "
                "schedule, %"] = 100 * min(share)
    return out


# ------------------------------------------------- S-V to S-VII, main comparison

def with_minutes(d):
    """Adds the sampling period in minutes and the resolution of the recording."""
    median = {n: median_duration(s) for n, s in signals().items()}
    return d.assign(minutes=d.period * d.signal.map(median),
                    resolution=d.kind.map(RESOLUTION).fillna(0.0))


def errors_of_subset(d, name):
    mean = by_signal(d)
    return {f"{name}: duration error of OFFBEAT": mean["doubling", "OFFBEAT"],
            f"{name}: smallest duration error with periodic samples": mean["periodic"].min()}


def first_cases(d):
    return d[(d.schedule == "doubling") & (d.method == "OFFBEAT") & (d.repetition == 1)]


def section_5(pool):
    d = with_minutes(read("main"))
    fine, cases = DELTA * d.minutes >= d.resolution, first_cases(d)
    return {"cases": len(cases),
            "excluded combinations": len(PERIODS) * cases.signal.nunique() - len(cases),
            "cases with a shortest interval below the resolution": int((~fine)[cases.index].sum()),
            **errors_of_subset(d[fine], "other cases")}


def section_6(pool):
    out, d = {}, read("time_scales")
    d = d[d.method == "Semi-Markov"]
    parts = [d[d.schedule == "doubling"].assign(intervals="Doubling"),
             d[d.schedule == "constant"].assign(intervals="Constant, 0.12"),
             read("follow_up_intervals")]
    table = pd.concat(parts).pivot_table(index="signal", columns=["intervals", "period"],
                                         values="duration")
    names = ["Doubling", "Constant, 0.03", "Constant, 0.12", "Constant, 0.48"]
    x = np.stack([table[n].values for n in names])       # intervals, signals, periods

    def summary(i):
        mean = np.nanmean(x[:, i], 1)
        return mean.mean(1), (mean / mean.min(0) - 1).max(1)

    rng = np.random.default_rng(0)
    sets = [summary(rng.integers(0, x.shape[1], x.shape[1])) for _ in range(4000)]
    mean, excess = (np.array(s) for s in zip(*sets))
    for j, name in enumerate(names[1:], 1):
        low, high = np.quantile(mean[:, j] - mean[:, 0], [0.025, 0.975])
        out[f"{name} minus doubling, mean duration error: lower limit"] = low
        out[f"{name} minus doubling, mean duration error: upper limit"] = high
    out["resampled sets in which doubling has the smallest excess, %"] = (
        100 * (excess.argmin(1) == 0).mean())

    d = read("one_period")
    d = d[d.step.isna()]
    for minutes, g in d.groupby("minutes"):
        error = g.set_index(["schedule", "method", "signal"]).unlimited
        ours, other = error["doubling", "OFFBEAT"], error["periodic", "mTAN"]
        both = ours.index.intersection(other.index)
        out[f"{minutes:g} min, reduction without the limit, %"] = (
            100 * (1 - ours.mean() / other.mean()))
        out[f"{minutes:g} min, reduction for the same signals, %"] = (
            100 * (1 - ours[both].mean() / other[both].mean()))

    d = read("fewer_samples")
    number = d[(d.method == "OFFBEAT")].groupby(["schedule", "signal"]).period.nunique().unstack(0)
    complete = number.index[(number.doubling == 5) & (number.periodic == 5)]
    out["signals with all numbers of samples"] = len(complete)
    d = d[d.signal.isin(complete)]
    ours = d[(d.schedule == "doubling") & (d.method == "OFFBEAT")].groupby("period")
    for error in ("duration", "count", "unlimited"):
        for period, factor in equal_error_factor(best_periodic(d, error),
                                                 ours[error].mean()).items():
            out[f"factor for equal errors for these signals, {error}, period {period:g}"] = factor

    d = read("alternatives")
    d = d[(d.schedule == "periodic") & (d.method == "Without short components")]
    main = read("main")
    main = main[(main.schedule == "periodic") & (main.method == "Semi-Markov")]
    change = d.groupby("period").duration.mean() - main.groupby("period").duration.mean()
    for period, value in change.items():
        out[f"without short components, periodic, change for period {period:g}"] = value
    out["without short components, periodic, duration error"] = by_signal(d).iloc[0]
    return out


def time_on_air(payload):
    """Symbols of a LoRaWAN message with a spreading factor of 7."""
    return 12.25 + 8 + 5 * np.ceil((8 * (payload + 13) - 4 * 7 + 44) / (4 * 7))


def section_7(pool):
    out, d = {}, read("node_statistics")
    first = d[d.repetition == 1]
    deviation = (first.samples - first["T"]).abs()
    changed = first.changed.mean()
    out["additional samples of all cases, %"] = 100 * (first.samples.sum() / first["T"].sum() - 1)
    out["cases within 2%, %"] = 100 * (100 * deviation <= 2 * first["T"]).mean()
    out["largest deviation, %"] = 100 * (deviation / first["T"]).max()
    out["readings that differ from the previous one"] = changed
    wake_up, reading, message = 0.45, 3.0, 57.5          # energies in mJ
    for size, periodic, doubling in ((100, 13, 34), (400, 50, 71)):
        unit = message / time_on_air(13) / size
        a = wake_up + reading + unit * time_on_air(periodic)
        b = wake_up + (1 + 2 * changed) * reading + unit * time_on_air(doubling)
        out[f"{size} samples per message: energy of a periodic sample, mJ"] = a
        out[f"{size} samples per message: energy of a sample with doubling, mJ"] = b
        out[f"{size} samples per message: additional energy, %"] = 100 * (b / a - 1)
    out["additional time on air of a message with 100 samples, %"] = (
        100 * (time_on_air(34) / time_on_air(13) - 1))
    main = with_minutes(read("main"))
    for name, rows in (("period of at most 7 min", main.minutes <= 7),
                       ("longer period", main.minutes > 7)):
        out[f"{name}: cases"] = len(first_cases(main[rows]))
        out.update(errors_of_subset(main[rows], name))
    out["moved base samples of a case, %"] = 100 * (d.moved / d.base).mean()
    out["sum of the estimated on-time ratios relative to the true ones, %"] = (
        100 * (d.estimated.sum() / d.true.sum() - 1))
    out["deviation of the on-time ratio of a case, %"] = (
        100 * (d.estimated / d.true - 1).abs().mean())
    data, found = signals(), {1: [], 10: []}
    for period in PERIODS:
        for case in make_cases(data, names_of(data), "doubling", period, 0):
            t = case["samples"][0]
            for width, windows in found.items():
                windows.append(np.searchsorted(t, t + width) - np.arange(len(t)))
    for width, windows in found.items():
        windows = np.concatenate(windows)
        out[f"samples in {width} sampling period(s), limit of 99% of the windows"] = (
            np.quantile(windows, 0.99))
        out[f"samples in {width} sampling period(s), maximum"] = windows.max()
    return out


# --------------------------------------------------- S-VIII and S-XII, practice

def section_8(pool):
    out = {}
    for rate, readings in ((0.03, 5), (0.05, 7), (0.07, 9)):
        n = readings - 1
        wrong = sum(comb(n, k) * rate**k * (1 - rate) ** (n - k) for k in range(n // 2, n + 1))
        out[f"accepted wrong change, rate {100 * rate:g}%, {readings} readings, %"] = (
            100 * rate * wrong)
    d = read("persistent_errors")
    d["factor"] = (d.assumed / d.level).round(3)
    d = d[d.schedule == "doubling"].groupby(["method", "level", "factor"], dropna=False)
    for (method, level, factor), value in d.duration.mean().items():
        assumed = "" if np.isnan(factor) else f", {factor:g} times the rate"
        out[f"persistent errors, {100 * level:g}%, {method.lower()}{assumed}"] = value
    d = read("unprepared_appliances")
    main = read("main")
    main = main[(main.period == 4) & (main.schedule == "doubling") & (main.method == "OFFBEAT")
                & main.signal.isin(d.signal)]
    for error in ("duration", "count"):
        mean = by_signal(d, error)
        best = mean["periodic"].idxmin()
        out[f"appliances, {error} error of OFFBEAT, prepared"] = by_signal(main, error).iloc[0]
        out[f"appliances, {error} error of OFFBEAT, unprepared"] = mean["doubling", "OFFBEAT"]
        out[f"appliances, {error} error, unprepared, periodic, {best}"] = mean["periodic", best]
    return out


def section_12(pool):
    d = read("clock_errors")
    d = d[d.method == "OFFBEAT"].groupby(["jitter", "drift"]).duration.mean()
    return {f"deviation of {100 * jitter / DELTA:.0f}% and {1e6 * drift:.0f} ppm, duration error":
            value for (jitter, drift), value in d.items()}


# ------------------------------------------------------------- S-IX, simulated devices

def share_of_short(quantiles):
    """Share of the events below twice the shortest interval according to the log
    quantiles. A share below the lowest level of the quantiles counts as 0."""
    return np.interp(np.log(SHORT), quantiles, QUANTILES, left=0.0)


def _log_likelihoods(args):
    """Log-likelihoods after 20 and 100 updates from the proposal and from equal
    weights."""
    (t, b, _), proposal = args
    record, equal, out = prepare(t, b), np.full(COMPONENTS, SMALL), []
    for prior_on in (KAPPA * component_weights(proposal) + SMALL, equal):
        prior_off = np.full(PAUSES, PAUSE_PRIOR)
        w, v = prior_on / prior_on.sum(), prior_off / prior_off.sum()
        for n in range(101):
            new_w, new_v, _, _, value = em_update(record, w, v, prior_on, prior_off)
            if n in (20, 100):
                out.append(value)                       # of the weights after n updates
            w, v = new_w, new_v
    return out


def section_9(pool):
    out, data = {}, signals()
    names, values = names_of(data), []
    offbeat = Offbeat(Ensemble.load(model_path("OFFBEAT", "doubling")), pool)
    for period in PERIODS:
        cases = make_cases(data, names, "doubling", period, 0)
        samples = [c["samples"] for c in cases]
        if period == 1:
            over = []
            for t, b, length in samples:
                k = np.flatnonzero((length[:-1] > 0) & (length[1:] == 0)) + 1
                over.append(np.mean(b[k] == 0))
            out["period 1, detections that are over at the first follow-up sample, %"] = (
                100 * np.mean(over))
            true = [np.log(np.quantile(c["durations"], QUANTILES)) for c in cases]
            out["period 1, short events, true share, %"] = 100 * np.mean(
                [share_of_short(q) for q in true])
            for method in ("OFFBEAT", "Semi-Markov"):
                out[f"period 1, short events, {method}, %"] = 100 * np.mean(
                    [share_of_short(e[0]) for e in apply(method, cases, "doubling", pool)])
        values += pool.map(_log_likelihoods, list(zip(samples, offbeat.proposal(samples)[0])),
                           chunksize=2)
    values = np.array(values)
    for j, updates in enumerate((20, 100)):
        difference = values[:, j] - values[:, j + 2]
        out[f"{updates} updates, likelihood from the proposal at least as large, % of cases"] = (
            100 * (difference >= 0).mean())
        out[f"{updates} updates, median difference of the log-likelihoods"] = np.median(difference)

    main = read("main")
    main = main[main.schedule == "doubling"]
    restricted = read("alternatives")
    restricted = restricted[(restricted.schedule == "doubling")
                            & (restricted.method == "Without short components")]
    first = main[(main.repetition == 1) & (main.method == "OFFBEAT")]
    for error in ("duration", "count"):
        a, b = (d.groupby("signal")[error].mean() for d in (restricted, first))
        out[f"without short components and OFFBEAT, {error}: p"] = wilcoxon((a - b).dropna()).pvalue
    for table, key, name in (("time_scales", "period", "period"), ("one_period", "minutes", "min")):
        d = read(table)
        d = d[d.schedule == "doubling"].groupby([key, "method"])[["duration", "count"]].mean()
        for value in d.index.levels[0]:
            if table == "one_period" or value >= 16:
                a, b = d.loc[value, "Without short components"], d.loc[value, "OFFBEAT"]
                for error in ("duration", "count"):
                    out[f"without short components, {name} {value:g}, excess {error} error, %"] = (
                        100 * (a[error] / b[error] - 1))
    d = read("weight_of_proposal").groupby(["kappa", "signal"]).duration.mean().unstack(0)
    out["weight of the proposal, signals"] = len(d)
    out["weights 1 and 0 of the proposal: p"] = wilcoxon(d[0.0] - d[1.0]).pvalue
    d = main[(main.repetition == 1) & (main.method == "Semi-Markov") & main.period.isin([2, 8])]
    out["semi-Markov, duration error for the same signals"] = by_signal(d).iloc[0]
    return out


# ----------------------------------------------- S-X, second set, S-XI, frequent cycling

def section_10(pool):
    d = read("second_set")
    d["close"] = 100.0 * (d.ratio.abs() < np.log(1.5))
    mean = d.groupby(["schedule", "method", "signal"])[["duration", "close"]].mean()
    share = mean.close.groupby(["schedule", "method"]).mean()
    out = {"signals": d.signal.nunique(),
           "cases": len(d[(d.schedule == "doubling") & (d.method == "OFFBEAT")]),
           "within a factor of 1.5, OFFBEAT, %": share["doubling", "OFFBEAT"],
           "within a factor of 1.5, best with periodic samples, %": share["periodic"].max()}
    duration = mean.duration["doubling"]
    differences = {m: duration[m] - duration["OFFBEAT"]
                   for m in d.method.unique() if m != "OFFBEAT"}
    out["largest p of the differences to OFFBEAT"] = max(
        wilcoxon(x).pvalue for x in differences.values())
    x = differences["Semi-Markov"]
    unit = ["hospital" if n.startswith("hospital") else n.split()[0] for n in x.index]
    units = x.groupby(np.array(unit)).mean()
    out["homes and ward"] = len(units)
    out["homes and ward with a smaller error than semi-Markov"] = int((units > 0).sum())
    out["homes and ward: p"] = wilcoxon(units).pvalue
    return out


def detected_in_both_directions(table, factor=2.0):
    """Detection rate in percent for 2.5% false alarms in each direction."""
    hits = windows = 0
    for signal in table.signal.unique():
        others = table.change[(table.factor == 1) & (table.signal != signal)]
        low, high = np.quantile(others, [0.025, 0.975])
        x = table.change[(table.factor == factor) & (table.signal == signal)]
        hits, windows = hits + ((x < low) | (x > high)).sum(), windows + len(x)
    return 100 * hits / windows


def section_11(pool):
    d = relative_rates(read("frequent_cycling"))
    ours, out = select_rows(d, "OFFBEAT", "doubling"), {}
    for factor, n in ours.groupby("factor").size().items():
        out[f"windows for a factor of {factor:g}"] = n
    for factor in (1.0, 2.0):
        x = ours[ours.factor == factor]
        out[f"median of the estimated divided by the true starts, factor {factor:g}"] = (
            np.exp(x.log_rate - x.true).median())
    for name, factor in (("detected", 2.0), ("false alarms", 1.0)):
        hits, windows = counts(ours, factor).T
        out[f"single devices, {name}, smallest, %"] = 100 * (hits / windows).min()
        out[f"single devices, {name}, largest, %"] = 100 * (hits / windows).max()
    out["both directions, OFFBEAT, %"] = detected_in_both_directions(ours)
    for method in ESTIMATORS:
        x = select_rows(d, method, "periodic")
        hits, windows = counts(x, 2.0).T
        out[f"both directions, periodic, {method}, %"] = detected_in_both_directions(x)
        out[f"periodic, {method}: devices with detections in most windows"] = int(
            (hits / windows > 0.5).sum())
        out[f"periodic, {method}: devices without detections"] = int((hits == 0).sum())
    return out


SECTIONS = {"S-I": section_1, "S-V": section_5, "S-VI": section_6, "S-VII": section_7,
            "S-VIII": section_8, "S-IX": section_9, "S-X": section_10, "S-XI": section_11,
            "S-XII": section_12}


def main():
    make_folders()
    table = []
    with mp.Pool(WORKERS) as pool:
        for section, function in SECTIONS.items():
            try:
                values = function(pool)
            except (FileNotFoundError, KeyError) as error:
                print(f"{section} left out, missing results: {error}")
                continue
            for name, value in values.items():
                print(f"{section:7s} {name}: {value:.4g}", flush=True)
                table.append(dict(section=section, quantity=name, value=float(value)))
    pd.DataFrame(table).to_csv(RESULTS / "text_values.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--signals", type=int, metavar="N", help="use only N signals (test)")
    ARGS = parser.parse_args()
    main()
