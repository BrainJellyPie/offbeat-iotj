# OFFBEAT: event durations and event rates from sparse on/off samples

This package contains the code for the experiments of the paper on OFFBEAT, i.e., the sampling
schedules, the semi-Markov likelihood, the simulated devices, the duration network, the comparison
methods, and the evaluations of the paper and its supplementary material. Data, trained networks,
and results are not included. The recordings have to be downloaded, and the steps below create
everything else.

The package does not contain the experiments with which the settings in `offbeat/config.py` were
chosen. They used 116 other signals (Section S-II of the supplementary material), which are not
needed for the evaluation. Fig. 2 is a drawing without results and is not included either.

## Structure

| Path | Content |
| --- | --- |
| `offbeat/config.py` | folders and settings of the experiments |
| `offbeat/schedules.py` | periodic, random, paired, constant, doubling, and adaptive schedules, wrong readings, clock errors |
| `offbeat/likelihood.py` | semi-Markov likelihood and EM updates |
| `offbeat/simulation.py`, `features.py`, `training_data.py` | simulated devices and the 198 features of the duration network |
| `offbeat/network.py`, `estimator.py` | duration network and OFFBEAT estimator |
| `offbeat/baselines.py`, `sequence_networks.py` | comparison methods |
| `offbeat/evaluation.py`, `detection.py` | signals, cases, errors, and detection of frequent cycling |
| `experiments/` | scripts for each step |
| `run_all.sh` | all steps in the order given below |
| `figures/` | scripts for Figs. 1 and 3 to 7 |

## Environment

The code was tested with Python 3.13 on Linux and needs no GPU.

```
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

All paths are relative to this folder. The environment variable `OFFBEAT_ROOT` selects another folder
for data, networks, and results, and `OFFBEAT_WORKERS` sets the number of processes (default: all
cores).

## Input data

Create the folder `data/raw`, download the following public files, and save them there under the given
names.

| File in `data/raw` | Source |
| --- | --- |
| `CLEAN_House1.csv`, `CLEAN_House4.csv`, `CLEAN_House11.csv` | REFIT, doi:10.5281/zenodo.5063428 |
| `labeled_data.zip` | CASAS smart homes, doi:10.5281/zenodo.15708568 |
| `officedata.zip` | CASAS office buildings, doi:10.5281/zenodo.15713496 |
| `appliance_csv.zip` | KTH student apartment, doi:10.5281/zenodo.6480220 |
| `Dataset1_charging_reports.csv` | EV charging in Norway, doi:10.5281/zenodo.13896176 |
| `contact-high-school.txt` | High school contacts, doi:10.5281/zenodo.16837446 |
| `hospital-lyon.json` | Hospital contacts, doi:10.5281/zenodo.21935628 |
| `metropt3.zip` | MetroPT-3 compressor, doi:10.24432/C5VW3R (the downloaded ZIP file, renamed) |

The files have a total size of about 2.6 GB, and the archives remain compressed. The recordings are
subject to the terms of their sources. `prepare_data.py` reads the following content.

| File | Content that is read |
| --- | --- |
| `CLEAN_House*.csv` | columns `Unix` (seconds) and `Appliance1` to `Appliance9` (W) |
| `labeled_data.zip` | `labeled/<home>.csv` without a header: date, time, sensor, message (`ON`, `OFF`, `OPEN`, `CLOSE`), and in some lines a label such as `Sleep="begin"` |
| `officedata.zip` | `officedata/<building>.csv` in the same format without labels |
| `appliance_csv.zip` | `appliance_csv/<room>/<device>/<day>.csv` with one row per second, column `real_power` (W) |
| `Dataset1_charging_reports.csv` | columns `user_id`, `plugin_time`, and `plugout_time`, separated by semicolons |
| `contact-high-school.txt` | lines such as `1,2 {"time": "2013-12-02 11:00:20+00:00"}` for two badges in contact |
| `hospital-lyon.json` | `edges` with the time of each contact and `incidences` with its badges |
| `metropt3.zip` | `MetroPT3(AirCompressor).csv` with the column `timestamp` and eight digital signals |

The signals are selected and divided as in Section S-II:

- main comparison (`main.pkl`): 16 homes, nine office buildings, REFIT houses 1, 4, and 11, the student
  apartment, the compressor, the badges of the high school, and the EV users after the 40 users with
  the most sessions; signals that repeat another one are listed in `copies.json` and left out,
- second set (`second.pkl`): the other homes in `labeled_data.zip` and the hospital ward,
- appliances without closed pauses (`unprepared.pkl`).

A case is one signal that is observed with one sampling period, and it is evaluated if it satisfies the
conditions in `offbeat/config.py` (at least 300 sampling periods, 40 events, and five positive
readings). Errors are first averaged for each signal over its cases and then over the signals, except
for the results for single device types and single sampling periods, which are averages of the cases.

## Steps

Run the commands in this order in this folder. `sh run_all.sh` runs all of them.

| Command | Result |
| --- | --- |
| `python experiments/prepare_data.py` | `data/processed/`: start and end times of all events |
| `python experiments/simulate_devices.py` | `data/simulated/`: 12,000 simulated devices for each schedule |
| `python experiments/train_networks.py` | `models/`: networks for each schedule and repetition |
| `python experiments/evaluate.py` | `results/main.csv`, `results/quantiles.npz`: main comparison |
| `python experiments/studies.py` | `results/<study>.csv`: further studies |
| `python experiments/information.py` | `results/information.json`: information in the samples (Fig. 1), check of Proposition 1 |
| `python experiments/sensor_node.py` | `results/node_statistics.csv`, `results/messages.csv`: number of samples, reconstruction of the sampling times |
| `python experiments/tables.py` | `results/tables/`: tables of the paper |
| `python experiments/text_values.py` | `results/text_values.csv`: values that only appear in the text of the supplementary material |
| `python figures/fig1_information.py`, `fig3_...`, ..., `fig7_...` | `results/figures/`: figures as PDF files |

`simulate_devices.py`, `train_networks.py`, and `evaluate.py` accept the names of single schedules
(`periodic`, `random`, `paired`, `constant`, `doubling`). `evaluate.py` replaces `results/main.csv`, so
the file contains only the schedules of the last run, whereas the following steps require all of them.
`studies.py` accepts the names of single studies:

| Study | Used in |
| --- | --- |
| `time_scales`, `follow_up_intervals`, `fewer_samples` | Fig. 5, Tables S-XIII to S-XV and S-XXI |
| `one_period` | Fig. 6(a), Tables S-XXII and S-XXIII |
| `practical_conditions`, `persistent_errors`, `long_gaps`, `clock_errors` | Fig. 6(b), (c), (e), Table S-XVI, Sections S-VIII and S-XII |
| `slow_sensors`, `unprepared_appliances` | Fig. 6(d), Table S-XX, Section S-VIII |
| `use_of_proposal`, `number_of_updates`, `weight_of_proposal`, `alternatives` | Fig. 6(g), Tables S-XVII and S-XVIII |
| `simulated_ranges` | Fig. 6(f), Table S-XIX |
| `event_rate_intervals`, `reference_errors` | Section S-V (values are printed) |
| `second_set` | Fig. 6(h), Table S-XXIV |
| `frequent_cycling` | Fig. 7, Tables S-XXV and S-XXVI |

The file names in `results/tables` begin with the number of the table, e.g., `S13_time_scales.csv` for
Table S-XIII and `3_accuracy.csv` for Table III of the paper. Tables I and S-II contain no results.

## Result files

Each row of a result file belongs to one method and one case, i.e., one signal that is observed with one
schedule and one sampling period. The columns are

- `period`: sampling period in median event durations (`minutes`: sampling period in minutes),
- `duration`, `count`: duration error and count error of the paper,
- `ratio`: logarithm of the estimated divided by the true event rate,
- `mean`: absolute error of the log mean duration,
- `unlimited`: duration error without the lower limit of the durations.

## Quick test

The following commands test the main steps with few signals, devices, and updates in a separate folder.
The resulting numbers have no meaning. `tables.py` and `text_values.py` leave out the parts whose
results are missing.

```
export OFFBEAT_ROOT=/tmp/offbeat_test
mkdir -p $OFFBEAT_ROOT/data
ln -s "$PWD/data/raw" $OFFBEAT_ROOT/data/raw
python experiments/prepare_data.py
python experiments/simulate_devices.py --devices 400
python experiments/train_networks.py --devices 400 --updates-factor 0.1
python experiments/evaluate.py --signals 6
python experiments/studies.py time_scales use_of_proposal event_rate_intervals --signals 6
python experiments/tables.py
python experiments/text_values.py --signals 6
unset OFFBEAT_ROOT
```

## Reproducibility

All random numbers have fixed seeds, and the samples of each case do not depend on the order of the
calculations. The training of the networks is repeatable on one computer. On another processor, rounding
can lead to slightly different networks and to small differences of the errors. The comparison networks
of the paper were trained with about the numbers of updates that are given in `offbeat/config.py`, so
their errors also differ slightly.

The longer training of mTAN and the Transformer in Section S-IV uses about six times as many updates
for periodic samples and twice as many for the doubling schedule. It needs a separate folder, since it
would otherwise replace the networks of the main comparison:

```
export OFFBEAT_ROOT=/path/to/another/folder
mkdir -p $OFFBEAT_ROOT/data
ln -s "$PWD/data/processed" $OFFBEAT_ROOT/data/processed
python experiments/train_networks.py periodic --methods mTAN Transformer --updates-factor 6
python experiments/train_networks.py doubling --methods mTAN Transformer --updates-factor 2
python experiments/evaluate.py periodic doubling --methods mTAN Transformer
unset OFFBEAT_ROOT
```

On two CPU cores, the preparation of the data takes about five minutes, the simulation 15 to 30
minutes per schedule, `text_values.py` about 20 minutes, and the complete sequence of all steps several
hours.

The figures of the paper use the typeface Inter, whose files are not included. The scripts use it if
its TTF files are placed in `figures/fonts` and a font of the system otherwise.
