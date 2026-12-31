#!/bin/sh
# Runs all steps in the order of the README. Data have to be in data/raw.
set -e
cd "$(dirname "$0")"
python experiments/prepare_data.py
python experiments/simulate_devices.py
python experiments/train_networks.py
python experiments/evaluate.py
python experiments/studies.py
python experiments/information.py
python experiments/sensor_node.py
python experiments/tables.py
python experiments/text_values.py
for figure in figures/fig*.py; do python "$figure"; done
