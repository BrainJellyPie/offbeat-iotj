"""Extracts the start and end times of all events from the public recordings.

Writes to data/processed: main.pkl (signals of the main comparison), second.pkl
(second set of recordings), unprepared.pkl (states of the appliances without
closed pauses), and copies.json (signals that are left out because they share
most of their events with another one). Usage: python experiments/prepare_data.py
"""
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offbeat.config import PROCESSED, RAW, make_folders

HOUSES = {  # appliances of the REFIT houses in the order of the columns
    1: ["Fridge", "Freezer", "Freezer 2", "Washer dryer", "Washing machine", "Dishwasher",
        "Computer", "TV", "Heater"],
    4: ["Fridge", "Freezer", "Fridge-freezer", "Washing machine", "Washing machine 2",
        "Computer", "TV", "Microwave", "Kettle"],
    11: ["Fridge", "Fridge-freezer", "Washing machine", "Dishwasher", "Computer", "Microwave",
         "Kettle", "Router", "HiFi"],
}
THRESHOLDS = {"Fridge": 40, "Freezer": 40, "Fridge-freezer": 40, "Freezer 2": 40, "Router": 40,
              "TV": 25, "HiFi": 25, "Computer": 25,
              "Kettle": 400, "Toaster": 400, "Microwave": 400, "Heater": 400}
FLUCTUATING = ("Washing machine", "Washer dryer", "Dishwasher", "TV", "Computer")
APARTMENT = {"fridge": 40, "kettle": 400, "coffee_machine": 400, "dishwasher": 30, "oven": 400,
             "stove": 200, "toaster": 400, "floor_lamp": 3, "laptop": 10, "study_lamp": 3,
             "hair_dryer": 200}
HOMES = ["hh101", "hh105", "hh109", "hh114", "hh118", "hh121", "hh123", "hh126", "hh130",
         "tm004", "tm010", "tm019", "ihs06", "rw106", "mva001", "mn57"]
OFFICES = ["ac1", "ac3", "ac4", "museum", "scone", "stair01", "stair02", "stair03", "stair04"]
ROOMS = ("Bathroom", "Kitchen", "Bedroom", "LivingRoom", "Hall", "WorkArea", "OtherRoom",
         "Office", "Lobby", "Stairs", "Entry")
COMPRESSOR = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level",
              "Caudal_impulses"]
THREE_DAYS = 24 * 60 * 3
WINDOW = 1 / 3                       # contacts are registered in windows of 20 s


class Signals(dict):
    """Collects the signals that satisfy the conditions."""

    def add(self, kind, name, start, end, shortest, need=150):
        start, end = np.asarray(start, float), np.asarray(end, float)
        keep = (end - start > shortest) & (end - start < THREE_DAYS)
        start, end = start[keep], end[keep]
        if len(start) < need:
            return
        order = np.argsort(start, kind="stable")
        start, end = start[order], end[order]
        keep = np.r_[True, start[1:] > np.maximum.accumulate(end)[:-1]]
        start, end = start[keep], end[keep]
        if len(start) >= need:
            self[name] = dict(kind=kind, start=start, end=end)


def events(t, on, longest_pause):
    """Events of a sampled state. Pauses of up to longest_pause are closed."""
    d = np.diff(np.r_[0, on.astype(int), 0])
    first, last = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    if len(first) == 0:
        return np.zeros(0), np.zeros(0)
    start, end = t[first], t[np.minimum(last + 1, len(t) - 1)]
    new = np.r_[True, start[1:] - end[:-1] > longest_pause]
    joined = np.zeros(new.sum())
    np.maximum.at(joined, np.cumsum(new) - 1, end)
    return start[new], joined


def changes(t, on):
    """Events of a sensor that reports each change of its state."""
    k = np.r_[True, on[1:] != on[:-1]]
    t, on = t[k], on[k]
    return t[:-1][on[:-1]], t[1:][on[:-1]]


def add_houses(signals, prepared=True):
    for house, names in HOUSES.items():
        columns = ["Unix"] + [f"Appliance{i}" for i in range(1, 10)]
        table = pd.read_csv(RAW / f"CLEAN_House{house}.csv", usecols=columns)
        t = table.Unix.values / 60.0
        t = t - t[0]
        for i, name in enumerate(names):
            base = name.split(" 2")[0]
            pause = 0.0 if not prepared else 5.0 if base in FLUCTUATING else 0.5
            on = table[f"Appliance{i + 1}"].values > THRESHOLDS.get(name, 30)
            signals.add("Appliance", f"REFIT-{house} {name}", *events(t, on, pause),
                        0.1 if prepared else 0.0)


def add_apartment(signals, prepared=True):
    """Student apartment, one file per day and device with one row per second."""
    archive, days = zipfile.ZipFile(RAW / "appliance_csv.zip"), {}
    for f in sorted(archive.namelist()):
        if f.endswith(".csv"):
            days.setdefault("/".join(f.split("/")[1:-1]), []).append(f)
    for device, files in days.items():
        threshold = [v for k, v in APARTMENT.items() if k in device]
        if not threshold:
            continue
        power = np.concatenate([pd.read_csv(archive.open(f), usecols=["real_power"])
                                .real_power.values for f in files])
        pause = 0.0 if not prepared else 5.0 if threshold[0] == 30 else 0.5
        name = "KTH " + device.replace("/", " ").replace("_", " ")
        signals.add("Appliance", name,
                    *events(np.arange(len(power)) / 60.0, power > threshold[0], pause),
                    0.1 if prepared else 0.0)


def add_building(signals, archive, path, name, kind, activities, motion_sensors):
    """Door and motion sensors and, for homes, the labeled activities."""
    with archive.open(path) as f:
        lines = [line.split(",") for line in f.read().decode(errors="ignore").splitlines()]
    lines = [a for a in lines if len(a) >= 4]
    time = pd.to_datetime(pd.Series([a[0] + " " + a[1] for a in lines]), errors="coerce",
                          format="mixed")
    table = pd.DataFrame(dict(time=time, sensor=[a[2] for a in lines],
                              value=[a[3].strip() for a in lines],
                              label=[a[4].strip() if len(a) > 4 else "" for a in lines]))
    table = table.dropna(subset=["time"])
    table["t"] = (table.time - table.time.iloc[0]).dt.total_seconds() / 60
    table = table.sort_values("t", kind="stable")
    used = 0
    for sensor, g in sorted(table.groupby("sensor"), key=lambda item: item[0]):
        g = g[g.value.isin(["OPEN", "CLOSE", "ON", "OFF"])]
        if len(g) < 300:
            continue
        start, end = changes(g.t.values, g.value.isin(["OPEN", "ON"]).values)
        start, end = start[:60000], end[:60000]
        if g.value.isin(["OPEN", "CLOSE"]).mean() > 0.5:
            signals.add(kind, f"{name} door {sensor}", start, end, 0.02)
        elif used < motion_sensors and sensor in ROOMS:
            used += 1
            signals.add(kind, f"{name} motion {sensor}", start, end, 0.02)
    if not activities:
        return
    begun, found = {}, {}
    for t, label in zip(table.t, table.label):
        part = label.replace('"', "").split("=")
        if len(part) == 2 and part[1] == "begin":
            begun[part[0]] = t
        elif len(part) == 2 and part[1] == "end" and part[0] in begun:
            found.setdefault(part[0], []).append((begun.pop(part[0]), t))
    for activity, times in found.items():
        if activity != "Other_Activity":
            times = np.array(sorted(times))
            signals.add("Activity", f"{name} activity {activity}", times[:, 0], times[:, 1], 0.1)


def add_compressor(signals):
    with zipfile.ZipFile(RAW / "metropt3.zip").open("MetroPT3(AirCompressor).csv") as f:
        table = pd.read_csv(f)
    t = pd.to_datetime(table.timestamp)
    t = ((t - t.iloc[0]).dt.total_seconds() / 60).values
    for column in COMPRESSOR:
        on = table[column].values > 0.5
        on = ~on if on.mean() > 0.5 else on
        for q in range(3):
            part = slice(q * len(t) // 3, (q + 1) * len(t) // 3)
            signals.add("Compressor", f"MetroPT-3 {column} part {q + 1}",
                        *events(t[part], on[part], 0.0), 0.05)


def add_chargers(signals, first=40, last=90):
    table = pd.read_csv(RAW / "Dataset1_charging_reports.csv", sep=";")
    plugin, plugout = pd.to_datetime(table.plugin_time), pd.to_datetime(table.plugout_time)
    table["start"] = (plugin - plugin.min()).dt.total_seconds() / 60
    table["end"] = (plugout - plugin.min()).dt.total_seconds() / 60
    users = table.dropna(subset=["start", "end"]).groupby("user_id")
    for user, g in sorted(users, key=lambda item: -len(item[1]))[first:last]:
        g = g.sort_values("start")
        signals.add("EV charger", f"charger {user}", g.start.values, g.end.values, 1.0)


def _contacts(windows):
    """Joins consecutive windows of one badge, given by their times in minutes."""
    windows = np.sort(windows)
    new = np.r_[True, np.diff(windows) > 0.34]
    last = np.r_[np.flatnonzero(new)[1:] - 1, len(windows) - 1]
    return windows[new] - WINDOW, windows[last]


def _minutes(times):
    times = sorted(times)
    parsed = pd.to_datetime(times)
    return dict(zip(times, (parsed - parsed[0]).total_seconds() / 60))


def add_school(signals):
    badges = {}
    with open(RAW / "contact-high-school.txt") as f:
        for line in f:
            pair, attributes = line.split(" ", 1)
            for badge in pair.split(","):
                badges.setdefault(badge, set()).add(attributes[10:29])
    minutes = _minutes({t for times in badges.values() for t in times})
    day = {t: int(m // 1440) for t, m in minutes.items()}
    shift, total = {}, 0                      # the school days follow one another
    for d in sorted(set(day.values())):
        m = [minutes[t] for t in minutes if day[t] == d]
        shift[d] = total - min(m)
        total += max(m) - min(m) + WINDOW
    for badge in sorted(badges, key=lambda b: -len(badges[b]))[:200:6]:
        windows = [minutes[t] + shift[day[t]] for t in badges[badge]]
        signals.add("Contact", f"school badge {badge}", *_contacts(windows), 0.05, need=120)


def add_hospital(signals):
    with open(RAW / "hospital-lyon.json") as f:
        data = json.load(f)
    times, badges = {e["edge"]: e["attrs"]["timestamp"] for e in data["edges"]}, {}
    for i in data["incidences"]:
        badges.setdefault(i["node"], set()).add(times[i["edge"]])
    minutes = _minutes({t for ts in badges.values() for t in ts})
    for badge in sorted(badges):
        windows = [minutes[t] for t in badges[badge]]
        signals.add("Hospital", f"hospital badge {badge}", *_contacts(windows), 0.05, need=120)


def copies(signals, limit=0.5):
    """Signals that share more than half of all their events with another one that
    has more events."""
    keys = {n: set(zip(np.round(s["start"], 2), np.round(s["end"], 2)))
            for n, s in signals.items()}
    kept, out = [], []
    for n in sorted(keys, key=lambda n: (-len(keys[n]), n)):
        shared = (len(keys[n] & keys[m]) / len(keys[n] | keys[m]) for m in kept)
        (out if any(s > limit for s in shared) else kept).append(n)
    return out


def write(signals, name):
    with open(PROCESSED / f"{name}.pkl", "wb") as f:
        pickle.dump(dict(signals), f)
    kinds = pd.Series([s["kind"] for s in signals.values()]).value_counts().to_dict()
    print(name, len(signals), kinds, flush=True)


def main():
    make_folders()
    homes = zipfile.ZipFile(RAW / "labeled_data.zip")
    offices = zipfile.ZipFile(RAW / "officedata.zip")
    signals = Signals()
    add_houses(signals)
    add_apartment(signals)
    for home in HOMES:
        add_building(signals, homes, f"labeled/{home}.csv", home, "Door/motion", True, 2)
    for office in OFFICES:
        add_building(signals, offices, f"officedata/{office}.csv", office, "Office", False, 4)
    add_compressor(signals)
    add_chargers(signals)
    add_school(signals)
    write(signals, "main")
    left_out = copies(signals)
    with open(PROCESSED / "copies.json", "w") as f:
        json.dump(left_out, f, indent=1)
    print("left out as copies", len(left_out))

    unprepared = Signals()
    add_houses(unprepared, prepared=False)
    add_apartment(unprepared, prepared=False)
    write(unprepared, "unprepared")

    second = Signals()
    files = sorted(n.split("/")[1][:-4] for n in homes.namelist() if n.endswith(".csv"))
    for home in files:
        if home not in HOMES:
            add_building(second, homes, f"labeled/{home}.csv", home, "Door/motion", True, 2)
    add_hospital(second)
    write(second, "second")


if __name__ == "__main__":
    main()
