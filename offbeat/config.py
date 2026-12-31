"""Folders and settings that all modules share.

The folders lie below the project folder unless the environment variable
OFFBEAT_ROOT names another one. All times are in units of the sampling period
unless a name says otherwise.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("OFFBEAT_ROOT", Path(__file__).resolve().parents[1]))
RAW = ROOT / "data" / "raw"                # downloaded recordings
PROCESSED = ROOT / "data" / "processed"    # start and end times of the events
SIMULATED = ROOT / "data" / "simulated"    # features of the simulated devices
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
WORKERS = int(os.environ.get("OFFBEAT_WORKERS", os.cpu_count() or 1))

# Schedules
SCHEDULES = ("periodic", "random", "paired", "constant", "doubling")
DELTA = 0.03                  # shortest interval between two samples
CONSTANT_STEP = 0.12          # interval of the constant schedule

# Evaluation
PERIODS = (1.0, 2.0, 4.0, 8.0)      # sampling period in median event durations
ALL_PERIODS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
MINUTES = (5.0, 15.0, 60.0)         # one sampling period for all signals
MAX_LENGTH, MIN_LENGTH = 8000, 300  # observation time
MIN_EVENTS, MIN_POSITIVE = 40, 5    # events and positive readings of a case
REPETITIONS = {"doubling": 3}       # the other schedules are evaluated once

# Training
DEVICES = 12_000                    # simulated devices for each schedule
NETWORKS, NETWORK_UPDATES = 3, 3000
SEQUENCE_UPDATES = {"Transformer": 240, "GRU-D": 750, "mTAN": 2300}


def make_folders():
    for folder in (RAW, PROCESSED, SIMULATED, MODELS, RESULTS, TABLES, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
