"""Detection of frequent cycling with thresholds from the other devices."""
import numpy as np

GROUP = ["schedule", "per_hour", "method", "signal"]


def relative_rates(table):
    """Adds the log rate relative to the median of the intact state."""
    intact = table[table.factor == 1].groupby(GROUP).log_rate.median().rename("intact")
    table = table.join(intact, on=GROUP)
    return table.assign(change=table.log_rate - table.intact)


def select(table, method, schedule, per_hour=1):
    return table[(table.method == method) & (table.schedule == schedule)
                 & (table.per_hour == per_hour)]


def counts(table, factor, level=0.95):
    """Detections and windows of each device. The threshold of a device allows
    1 - level false alarms in the intact windows of the other devices."""
    out = []
    for signal in sorted(table.signal.unique()):
        others = table.change[(table.factor == 1) & (table.signal != signal)]
        x = table.change[(table.factor == factor) & (table.signal == signal)]
        out.append(((x > np.quantile(others, level)).sum(), len(x)))
    return np.array(out)


def detection_rate(table, factor):
    """Share of the windows above the threshold in percent and its 95% interval,
    for which the devices are resampled."""
    hits, windows = counts(table, factor).T
    i = np.random.default_rng(0).integers(0, len(hits), (4000, len(hits)))
    low, high = np.quantile(hits[i].sum(1) / windows[i].sum(1), [0.025, 0.975])
    return 100 * hits.sum() / windows.sum(), 100 * low, 100 * high


def area(table, factor):
    """Area under the curve of detection rate against false alarm rate."""
    intact = table.change[table.factor == 1].values
    x = table.change[table.factor == factor].values[:, None]
    return float(np.mean(x > intact) + 0.5 * np.mean(x == intact))
