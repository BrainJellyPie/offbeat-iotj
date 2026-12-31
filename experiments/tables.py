"""Calculates the tables of the paper from the results.

Writes results/tables/<number>_<name>.csv for the numbers of the tables in the
paper and its supplementary material. Tables whose results are missing are left out.
Usage: python experiments/tables.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offbeat.config import RESULTS, SCHEDULES, TABLES, make_folders
from offbeat.detection import area, counts, detection_rate, relative_rates, select
from offbeat.evaluation import METHODS, median_duration, signals

KINDS = ["Activity", "Appliance", "Compressor", "Contact", "Door/motion", "EV charger"]
NETWORKS = ["mTAN", "GRU-D", "Transformer"]
ERRORS = ["duration", "count"]
SOURCES = {"REFIT": "REFIT", "KTH": "KTH student apartment", "charger": "EV charging in Norway",
           "school": "High school contacts", "MetroPT": "MetroPT-3 compressor",
           "hospital": "Hospital contacts"}


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def main_results():
    d = read("main")
    d["kind"] = d.kind.replace("Office", "Door/motion")
    d["close"] = 100.0 * (d.ratio.abs() < np.log(1.5))
    return d


def signal_means(d, *columns):
    """Averages over periods and repetitions first and then over the signals."""
    keys = ["schedule", "method"]
    return d.groupby([*keys, "signal"])[list(columns)].mean().groupby(keys).mean()


def ordered(table):
    return table.reindex([m for m in METHODS if m in table.index])


def by_schedule(d, error):
    table = signal_means(d, error)[error].unstack(0)
    return ordered(table.reindex(columns=[s for s in SCHEDULES if s in table]))


# ----------------------------------------------------------- main comparison

def table_2_signals():
    """Signals, cases, events, and range of the median event duration in minutes."""
    d, data = main_results(), signals()
    d = d[(d.schedule == "doubling") & (d.method == "OFFBEAT") & (d.repetition == 1)]
    used = d.drop_duplicates("signal")
    used = used.assign(events=[len(data[n]["start"]) for n in used.signal],
                       median=[median_duration(data[n]) for n in used.signal])
    table = used.groupby("kind").agg(signals=("signal", "size"), events=("events", "sum"),
                                     smallest=("median", "min"), largest=("median", "max"))
    table.insert(1, "cases", d.groupby("kind").size())
    table.loc["All"] = [*table[["signals", "cases", "events"]].sum(), used["median"].min(),
                        used["median"].max()]
    return table.astype(dict(signals=int, cases=int, events=int))


def table_S01_sources():
    """Numbers of homes or devices, activities, and other signals of each source."""
    parts = {}
    for name in ("main", "second_set"):
        d = read(name).drop_duplicates("signal")
        place = d.signal.str.split().str[0]
        source = [next((v for k, v in SOURCES.items() if n.startswith(k)), "CASAS office buildings"
                       if kind == "Office" else "CASAS smart homes")
                  for n, kind in zip(d.signal, d.kind)]
        activity = d.kind == "Activity"
        table = pd.DataFrame(dict(source=source, place=place, activity=activity, other=~activity))
        parts[name] = table.groupby("source").agg(
            places=("place", "nunique"), activities=("activity", "sum"), others=("other", "sum"))
    return pd.concat(parts)


def table_3_accuracy():
    s = signal_means(main_results(), "duration", "count", "close").unstack(0)
    order = [(e, c) for c in ("doubling", "periodic") for e in ("duration", "count", "close")]
    return ordered(s[order])


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1)
    return out


def interval(x, group=None, n=10_000):
    """95% confidence interval of the mean if signals or groups are resampled."""
    rng, x = np.random.default_rng(0), np.asarray(x)
    if group is None:
        means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    else:
        _, index = np.unique(group, return_inverse=True)
        total, size = np.bincount(index, x), np.bincount(index)
        i = rng.integers(0, len(total), (n, len(total)))
        means = total[i].sum(1) / size[i].sum(1)
    return np.quantile(means, [0.025, 0.975])


def group_of(signal):
    """Home, building, user, or experiment that a signal belongs to."""
    if signal.startswith("school"):
        return "badges"
    if signal.startswith("MetroPT"):
        return "compressor"
    return signal if signal.startswith("charger") else signal.split()[0]


def differences(d, error, method, schedule):
    mean = d.groupby(["schedule", "method", "signal"])[error].mean()
    return (mean[(schedule, method)] - mean[("doubling", "OFFBEAT")]).dropna()


def table_S03_differences():
    d, parts = main_results(), []
    for error in ERRORS:
        out = {}
        for method in METHODS[1:]:
            x = differences(d, error, method, "doubling")
            low, high = interval(x)
            out[method] = dict(difference=x.mean(), low=low, high=high,
                               better=100 * (x > 0).mean(), p=wilcoxon(x).pvalue)
        table = pd.DataFrame(out).T
        table["p"] = holm(table.p)
        parts.append(table)
    return pd.concat(parts, axis=1, keys=ERRORS)


def table_S04_groups():
    d, out = main_results(), {}
    rows = [(m, "doubling") for m in METHODS[1:]]
    for method, schedule in rows + [("Semi-Markov", "periodic"), ("OFFBEAT", "periodic")]:
        for error in ERRORS:
            x = differences(d, error, method, schedule)
            group = np.array([group_of(s) for s in x.index])
            low, high = interval(x, group)
            means = x.groupby(group).mean()
            values = dict(low=low, high=high, better=(means > 0).sum(), groups=len(means),
                          p=wilcoxon(means).pvalue)
            out.setdefault((method, schedule), {}).update(
                {(error, k): v for k, v in values.items()})
    return pd.DataFrame(out).T


def table_S05_schedules_duration():
    return by_schedule(main_results(), "duration")


def table_S06_schedules_count():
    return by_schedule(main_results(), "count")


def _kinds(error):
    d = main_results()
    d = d[d.schedule.isin(["doubling", "periodic"])]
    d = d.groupby(["schedule", "kind", "method", "signal", "period"])[error].mean()
    return ordered(d.groupby(["schedule", "kind", "method"]).mean().unstack([0, 1])
                   .sort_index(axis=1))


def table_S07_kinds_duration():
    return _kinds("duration")


def table_S08_kinds_count():
    return _kinds("count")


def _periods(schedule):
    d = main_results()
    d = d[d.schedule == schedule].groupby(["method", "period", "signal"])[ERRORS].mean()
    return ordered(d.groupby(["method", "period"]).mean().unstack())


def table_S09_periods_doubling():
    return _periods("doubling")


def table_S10_periods_periodic():
    return _periods("periodic")


def table_S11_repetitions():
    d = main_results()
    d = d[d.schedule == "doubling"].groupby(["method", "repetition", "signal"])[ERRORS].mean()
    return ordered(d.groupby(["method", "repetition"]).mean().unstack())


def table_S12_without_limit():
    d = main_results()
    d = d[d.schedule.isin(["doubling", "periodic"])]
    return ordered(signal_means(d, "unlimited", "mean").unstack(0))


# --------------------------------------------------- time scales, fewer samples

def best_periodic(d, error, key="period"):
    """Smallest mean error of the estimators for periodic samples."""
    d = d[d.schedule == "periodic"]
    return d.groupby([key, "method"])[error].mean().unstack().min(axis=1)


def number_of_signals(d, *keys, schedule="doubling"):
    """Numbers of signals that OFFBEAT evaluates with a schedule."""
    d = d[(d.schedule == schedule) & (d.method == "OFFBEAT")]
    return d.groupby(list(keys)).signal.nunique()


def _scales(error):
    d = read("time_scales")
    pair = d[d.method.isin(["OFFBEAT", "Semi-Markov"])]
    table = pair.groupby(["method", "schedule", "period"])[error].mean().unstack()
    table.loc[("Best of seven", "periodic"), :] = best_periodic(d, error)
    return table


def table_S13_time_scales():
    d, tables = read("time_scales"), [_scales("duration"), _scales("count")]
    x = d[d.method == "OFFBEAT"].pivot_table(index=["period", "signal"], columns="schedule",
                                             values="duration")
    p = {period: wilcoxon((g.doubling - g.constant).dropna()).pvalue
         for period, g in x.groupby("period")}
    tables.append(pd.DataFrame(
        [p, number_of_signals(d, "period")],
        index=pd.MultiIndex.from_tuples([("p", "doubling, constant"), ("signals", "doubling")])))
    return pd.concat(tables, keys=["duration", "count", "test"])


def table_S14_time_scales_without_limit():
    return _scales("unlimited").drop(index="Semi-Markov", level=0)


def equal_error_factor(best, offbeat):
    """Number of periodic samples divided by that of OFFBEAT for the same error."""
    x, out = np.log2(best.index.values), {}
    for period, error in offbeat.items():
        i = np.flatnonzero(best.values <= error).max()
        share = 0.0
        if i + 1 < len(best):
            share = (error - best.values[i]) / (best.values[i + 1] - best.values[i])
            share *= x[i + 1] - x[i]
        out[period] = 2 ** (np.log2(period) - x[i] - share)
    return out


def table_S15_fewer_samples():
    d = read("fewer_samples")
    sparse = d[d.period >= 1]
    table = sparse.groupby(["schedule", "method", "period"])[ERRORS].mean().unstack()
    for name, error in (("Factor for equal errors", "duration"),
                        ("Factor for equal errors", "count"),
                        ("Factor without a lower limit", "unlimited")):
        ours = d[(d.schedule == "doubling") & (d.method == "OFFBEAT")]
        factor = equal_error_factor(best_periodic(d, error),
                                    ours.groupby("period")[error].mean())
        for period, value in factor.items():
            column = "count" if error == "count" else "duration"
            table.loc[(name, ""), (column, period)] = value
    return table


def table_S21_follow_up_intervals():
    d = read("time_scales")
    d = d[d.method == "Semi-Markov"]
    parts = [d[d.schedule == "doubling"].assign(intervals="Doubling"),
             d[d.schedule == "constant"].assign(intervals="Constant, 0.12"),
             read("follow_up_intervals")]
    table = pd.concat(parts).groupby(["intervals", "period"]).duration.mean().unstack()
    best = table.loc[["Doubling", "Constant, 0.03", "Constant, 0.12", "Constant, 0.48"]].min()
    excess = 100 * (table / best - 1).max(axis=1)
    return table.assign(mean=table.mean(axis=1), largest_excess=excess)


def table_S22_one_period():
    d = read("one_period")
    d = d[(d.step.isna()) & (d.method != "Without short components")]
    d["close"] = 100.0 * (d.ratio.abs() < np.log(1.5))
    table = (d.groupby(["minutes", "method", "schedule"])[[*ERRORS, "close"]].mean().unstack()
             .swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False))
    for schedule in ("doubling", "periodic"):
        number = number_of_signals(d, "minutes", schedule=schedule)
        table[(schedule, "signals")] = table.index.get_level_values(0).map(number)
    return table


def table_S23_intervals_one_period():
    d = read("one_period")
    d = d[(d.method == "Semi-Markov") & (d.schedule != "periodic")]
    d["interval"] = np.where(d.step.isna(), "Doubling", "Constant, " + d.step.map("{:.2f}".format))
    return d.groupby(["interval", "minutes"])[ERRORS].mean().unstack()


# ------------------------------------------------------------ practical sensors

def table_S16_practical_conditions():
    d = read("practical_conditions")
    d = d[d.method.isin(["OFFBEAT", "Semi-Markov"])]
    table = d.groupby(["condition", "level", "schedule", "method"])[ERRORS].mean().unstack([2, 3])
    table[("signals", "doubling", "")] = number_of_signals(d, "condition", "level")
    return table


def table_S20_shortest_interval():
    d = main_results()
    d = d[(d.schedule == "doubling") & (d.period == 4)
          & d.method.isin(["OFFBEAT", "Semi-Markov"])]
    first = d.groupby(["method", "signal"])[ERRORS].mean().groupby("method").mean().unstack()
    table = read("slow_sensors").groupby(["delta", "method"])[ERRORS].mean().unstack()
    table.loc[0.03] = first
    return table.sort_index()


# ------------------------------------------------------------- prior knowledge

def first_repetition(d, *keys):
    """Averages over the periods and then over the signals."""
    d = d[d.schedule == "doubling"] if "schedule" in d else d
    return d.groupby([*keys, "signal"])[ERRORS].mean().groupby(list(keys)).mean()


def table_S17a_use_of_proposal():
    return first_repetition(read("use_of_proposal"), "in_prior", "as_start")


def table_S17b_number_of_updates():
    return first_repetition(read("number_of_updates"), "method", "updates").unstack()


def table_S17c_weight_of_proposal():
    return first_repetition(read("weight_of_proposal"), "kappa")[["duration"]].T


def _first_of(method):
    d = main_results()
    d = d[(d.schedule == "doubling") & (d.repetition == 1) & (d.method == method)]
    return first_repetition(d, "method").iloc[0]


def table_S18_alternatives():
    table = first_repetition(read("alternatives"), "method")
    table.loc["Equal, 0.02 per component"] = _first_of("Semi-Markov")
    table.loc["OFFBEAT"] = _first_of("OFFBEAT")
    return table


def table_S19_simulated_ranges():
    d = read("simulated_ranges")
    table = first_repetition(d[d.method == "OFFBEAT"], "devices")
    table.loc["Wide range"] = _first_of("OFFBEAT")
    table.loc["No simulated devices"] = _first_of("Semi-Markov")
    return table


# ---------------------------------------------------- second set, frequent cycling

def table_S24_second_set():
    d = read("second_set")
    d["set"] = d.kind.map({"Activity": "activities", "Hospital": "hospital"}).fillna("sensors")
    d["close"] = 100.0 * (d.ratio.abs() < np.log(1.5))
    mean = d.groupby(["schedule", "method", "set", "signal"])[[*ERRORS, "close"]].mean()
    table = mean.loc["doubling"].duration.groupby(["method", "set"]).mean().unstack()
    ours = mean.loc[("doubling", "OFFBEAT")].duration
    table["better"] = [100 * (mean.loc[("doubling", m)].duration > ours).mean()
                       for m in table.index]
    total = mean.groupby(["schedule", "method"]).mean().unstack(0)
    total.columns = [f"{e}, {s}" for e, s in total.columns]
    return ordered(table.join(total))


def table_S25_frequent_cycling():
    d, out = relative_rates(read("frequent_cycling")), {}
    for schedule, methods in (("periodic", ["Uncorrected", "Semi-Markov", *NETWORKS, "OFFBEAT"]),
                              ("doubling", ["Uncorrected", "Semi-Markov", "OFFBEAT"])):
        for method in methods:
            x = select(d, method, schedule)
            row = out.setdefault((schedule, method), {})
            for factor in (1.25, 1.5, 2.0, 3.0):
                rate, low, high = detection_rate(x, factor)
                row.update({("detected", factor): rate, ("low", factor): low,
                            ("high", factor): high, ("area", factor): area(x, factor)})
            for factor in (1.0, 2.0):
                x_ = x[x.factor == factor]
                row[("count error", factor)] = (x_.log_rate - x_.true).abs().mean()
    return pd.DataFrame(out).T.sort_index(axis=1)


def table_S26_sampling_rates():
    d, out = relative_rates(read("frequent_cycling")), {}
    for schedule, rate in [("periodic", k) for k in (1, 2, 3, 4, 6)] + [
            ("random", 1), ("paired", 1), ("doubling", 1)]:
        for method in ("Uncorrected", "Semi-Markov"):
            x = select(d, method, schedule, rate)
            hits, windows = counts(x, 1).T
            out.setdefault((schedule, rate), {}).update({
                (method, "detected"): detection_rate(x, 2)[0],
                (method, "false alarms"): 100 * hits.sum() / windows.sum(),
                (method, "area"): area(x, 2)})
    return pd.DataFrame(out).T


def main():
    make_folders()
    for name, function in list(globals().items()):
        if name.startswith("table_"):
            try:
                table = function()
            except (FileNotFoundError, KeyError) as error:
                print(f"{name[6:]} left out, missing results: {error}")
                continue
            table.to_csv(TABLES / f"{name[6:]}.csv", float_format="%.6g")
            print(name[6:])


if __name__ == "__main__":
    main()
