"""Simulates the devices for each schedule and calculates their features.

Writes data/simulated/<schedule>.npz.
Usage: python experiments/simulate_devices.py [schedule ...] [--devices N]
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offbeat import training_data
from offbeat.config import DEVICES, SCHEDULES, WORKERS, make_folders

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("schedules", nargs="*", default=SCHEDULES)
    parser.add_argument("--devices", type=int, default=DEVICES)
    args = parser.parse_args()
    make_folders()
    with mp.Pool(WORKERS) as pool:
        for schedule in args.schedules:
            begin = time.time()
            data = training_data.feature_set(pool, schedule, args.devices)
            np.savez(training_data.path(schedule), **data)
            print(f"{schedule}: {args.devices} devices, {time.time() - begin:.0f} s", flush=True)
