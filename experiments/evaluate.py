"""Main comparison: all methods for each schedule and four sampling periods.

Writes results/main.csv (one row per method and case) and results/quantiles.npz
(log quantiles of the methods that appear in Fig. 4).
Both files contain only the schedules and methods of the last run.
Usage: python experiments/evaluate.py [schedule ...] [--methods M ...] [--signals N]
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offbeat.config import PERIODS, REPETITIONS, RESULTS, SCHEDULES, WORKERS, make_folders
from offbeat.evaluation import METHODS, apply, copies, make_cases, rows, select, signals


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("schedules", nargs="*", default=SCHEDULES)
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS, metavar="M")
    parser.add_argument("--signals", type=int, metavar="N", help="use only N signals (test)")
    args = parser.parse_args()
    make_folders()
    data, left_out = signals(), copies()
    names = select([n for n in data if n not in left_out], args.signals)
    table, quantiles = [], {}
    with mp.Pool(WORKERS) as pool:
        for schedule in args.schedules:
            for repetition in range(REPETITIONS.get(schedule, 1)):
                begin = time.time()
                for period in PERIODS:
                    cases = make_cases(data, names, schedule, period, repetition)
                    for method in args.methods:
                        estimates = apply(method, cases, schedule, pool, repetition)
                        table += rows(cases, estimates, method=method, schedule=schedule,
                                      repetition=repetition + 1, period=period)
                        if period == 4 and repetition == 0:
                            for case, estimate in zip(cases, estimates):
                                key = f"{method}|{schedule}|{case['signal']}"
                                quantiles[key] = np.asarray(estimate[0])
                pd.DataFrame(table).to_csv(RESULTS / "main.csv", index=False)
                print(f"{schedule}, repetition {repetition + 1}: {time.time() - begin:.0f} s",
                      flush=True)
    np.savez_compressed(RESULTS / "quantiles.npz", **quantiles)


if __name__ == "__main__":
    main()
