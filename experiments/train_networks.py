"""Trains the duration networks of OFFBEAT and the comparison networks.

Writes models/<method>_<schedule>_<repetition>.pt.
Usage: python experiments/train_networks.py [schedule ...] [--methods M ...]
       [--devices N] [--updates-factor F]
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offbeat import sequence_networks, training_data
from offbeat.config import (DEVICES, NETWORK_UPDATES, REPETITIONS, SCHEDULES, SEQUENCE_UPDATES,
                            WORKERS, make_folders)
from offbeat.evaluation import NETWORK_METHODS, model_path
from offbeat.network import Ensemble

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("schedules", nargs="*", default=SCHEDULES)
    parser.add_argument("--methods", nargs="+", default=("OFFBEAT", *NETWORK_METHODS))
    parser.add_argument("--devices", type=int, default=DEVICES,
                        help="simulated devices for the comparison networks")
    parser.add_argument("--updates-factor", type=float, default=1,
                        help="factor for the number of updates")
    args = parser.parse_args()
    make_folders()
    sequence_methods = [m for m in args.methods if m != "OFFBEAT"]
    for schedule in args.schedules:
        examples = None
        if sequence_methods:
            with mp.Pool(WORKERS) as pool:
                examples = training_data.sequences(pool, schedule, args.devices)
        for repetition in range(REPETITIONS.get(schedule, 1)):
            for method in args.methods:
                begin, path = time.time(), model_path(method, schedule, repetition)
                if method == "OFFBEAT":
                    updates = max(200, round(args.updates_factor * NETWORK_UPDATES))
                    Ensemble.train(training_data.load(schedule), repetition, updates).save(path)
                else:
                    updates = round(args.updates_factor * SEQUENCE_UPDATES[method])
                    net = sequence_networks.train_sequence_network(method, examples, repetition,
                                                                   updates)
                    sequence_networks.save(net, path)
                print(f"{schedule}, {method}, repetition {repetition + 1}: "
                      f"{time.time() - begin:.0f} s", flush=True)
