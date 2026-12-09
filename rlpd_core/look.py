"""The simulator's look (colour of the road, camera exposure), changed for test drives and put back.

Unity's real_car.json holds the look (RealCarLook.cs of the Unity project): road_grey, road_color, exposure_ev,
exposure_fixed_ev, exposure_limit_min_ev, exposure_limit_max_ev. Unity looks at the file's time stamp once per
second, also while the RLPD bridge holds the simulation's time, reads the file when the stamp has changed, and
writes Logs/real_car_look.txt (the look it has in place) whenever it applies one.

    with applied(settings_file, {"road_color": "133 130 128", "road_grey": -1, ...}, note=run_dir / NOTE) as seen:
        ... drive ...          # seen: Unity's look log shows the new look (False: not within the wait)

The values that stood in the file are put back when the block ends, as the text they were (the file is the same
again byte for byte). While the block runs they are also kept in `note`; restore_interrupted(note) puts them back
when a process was killed inside the block. Training frames must never be collected with a test look: when Unity
showed the test look and does not show the old one again after the block, the block ends with an error.

Two things found with the real simulator on 2026-12-03:
  * the disk of the Unity project (exFAT) keeps a file's time in steps of two seconds. Two changes within the same
    step have the same stamp and Unity does not read the second one, so a write waits until the stamp will differ;
  * for the same reason the look log's time says nothing: what counts is what stands in it.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import yaml

KEYS = ("road_grey", "road_color", "exposure_ev", "exposure_fixed_ev", "exposure_limit_min_ev", "exposure_limit_max_ev")
TEXT = ("road_color",)
NOTE = "look_to_restore.json"
WAIT_S = 8.0
STAMP_S = 2.1
PATTERN = r'("%s"\s*:\s*)("[^"]*"|[^,\r\n]+)'
LOG_ROAD = re.compile(r"road_grey (\S+), road_color '([^']*)'")
LOG_EXPOSURE = re.compile(r"exposure_ev (\S+), exposure_fixed_ev (\S+) .*exposure_limit_min_ev / max (\S+) / (\S+)")


def read_raw(path):
    """{key: the text of its value as it stands in the file} for the look's keys."""
    text = Path(path).read_bytes().decode("utf-8")
    raw = {}
    for key in KEYS:
        found = re.findall(PATTERN % re.escape(key), text)
        if len(found) != 1:
            raise KeyError(f'"{key}" is not (once) in {path}')
        raw[key] = found[0][1].rstrip()
    return raw


def write_raw(path, raw):
    """Put the given value texts into the file; everything else of the file stays as it is. The write gets a time
    stamp that differs from the file's last one (see the top of the file)."""
    path = Path(path)
    text = path.read_bytes().decode("utf-8")
    for key, value in raw.items():
        if key not in KEYS:
            raise KeyError(f"{key} is not a part of the look")
        text, count = re.subn(PATTERN % re.escape(key), lambda m, v=value: m.group(1) + v, text)
        if count != 1:
            raise KeyError(f'"{key}" is not (once) in {path}')
    stamp = os.path.getmtime(path)
    time.sleep(max(0.0, stamp + STAMP_S - time.time()))
    for _ in range(4):
        path.write_bytes(text.encode("utf-8"))
        if STAMP_S <= 0 or os.path.getmtime(path) != stamp:
            return
        time.sleep(1.0)
    raise OSError(f"the time stamp of {path} does not change: Unity would not read the new values")


def read_values(path, keys):
    """{key: the text of its value as it stands in the file} for any keys of the settings file."""
    text = Path(path).read_bytes().decode("utf-8")
    raw = {}
    for key in keys:
        found = re.findall(PATTERN % re.escape(key), text)
        if len(found) != 1:
            raise KeyError(f'"{key}" is not (once) in {path}')
        raw[key] = found[0][1].rstrip()
    return raw


def write_values(path, raw):
    """As write_raw, for any keys of the settings file (the cone layout: rlpd_core/cones.py)."""
    path = Path(path)
    text = path.read_bytes().decode("utf-8")
    for key, value in raw.items():
        text, count = re.subn(PATTERN % re.escape(key), lambda m, v=value: m.group(1) + v, text)
        if count != 1:
            raise KeyError(f'"{key}" is not (once) in {path}')
    stamp = os.path.getmtime(path)
    time.sleep(max(0.0, stamp + STAMP_S - time.time()))
    for _ in range(4):
        path.write_bytes(text.encode("utf-8"))
        if STAMP_S <= 0 or os.path.getmtime(path) != stamp:
            return
        time.sleep(1.0)
    raise OSError(f"the time stamp of {path} does not change: Unity would not read the new values")


def render(key, value):
    """A value as it is to stand in the file."""
    if key in TEXT:
        if not isinstance(value, str) or '"' in value:
            raise ValueError(f"{key} must be text without quotes")
        return f'"{value}"'
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    return f"{value:g}"


def look_log(settings):
    """Unity's Logs/real_car_look.txt of the project the settings file belongs to (Assets/StreamingAssets/...)."""
    return Path(settings).resolve().parents[2] / "Logs" / "real_car_look.txt"


def shown(settings):
    """The look Unity says it has in place ({key: number or text}), or None when its log is not there or not readable."""
    try:
        text = look_log(settings).read_text(encoding="utf-8")
    except OSError:
        return None
    road, exposure = LOG_ROAD.search(text), LOG_EXPOSURE.search(text)
    if not road or not exposure:
        return None
    try:
        return dict(road_grey=float(road.group(1)), road_color=road.group(2), exposure_ev=float(exposure.group(1)),
                    exposure_fixed_ev=float(exposure.group(2)), exposure_limit_min_ev=float(exposure.group(3)),
                    exposure_limit_max_ev=float(exposure.group(4)))
    except ValueError:
        return None


def _is_shown(settings):
    """Does Unity's look log show what stands in the settings file now?"""
    have, raw = shown(settings), read_raw(settings)
    if have is None:
        return False
    for key in KEYS:
        if key in TEXT:
            if have[key] != raw[key].strip('"'):
                return False
        elif abs(have[key] - float(raw[key])) > 1e-6:
            return False
    return True


def _wait(settings, wait_s):
    """Until Unity shows the look that stands in the settings file, at most wait_s. True when it does."""
    end = time.time() + wait_s
    while True:
        if _is_shown(settings):
            time.sleep(min(0.3, max(wait_s, 0.0)))
            return True
        if time.time() >= end:
            return False
        time.sleep(0.1)


@contextmanager
def applied(settings, values, note=None, wait_s=None):
    """The look `values` ({key: number or text}) for the time of the block; see the top of the file."""
    before = read_raw(settings)
    change = {key: render(key, value) for key, value in values.items()}
    wait_s = WAIT_S if wait_s is None else wait_s
    if note is not None:
        Path(note).write_text(json.dumps(dict(settings=str(settings), raw=before), indent=1), encoding="utf-8")
    seen = False
    try:
        write_raw(settings, change)
        seen = _wait(settings, wait_s)
        yield seen
    finally:
        write_raw(settings, before)
        back = _wait(settings, 3 * wait_s if seen else wait_s)
        if note is not None:
            Path(note).unlink(missing_ok=True)
        if seen and not back:
            raise RuntimeError(f"Unity showed the test look and has not taken the old one back within {3 * wait_s:g} s "
                               f"({settings} holds the old values again): nothing must be collected like this")


def restore_interrupted(note):
    """Put back the look a killed process left changed. Returns the values put back, or None when there was nothing."""
    note = Path(note)
    if not note.is_file():
        return None
    kept = json.loads(note.read_text(encoding="utf-8"))
    write_raw(kept["settings"], kept["raw"])
    _wait(kept["settings"], WAIT_S)
    note.unlink()
    return kept["raw"]


def check_looks(looks, where):
    """Validate a list of looks [{name, some of KEYS}]."""
    if not isinstance(looks, list) or not looks:
        raise ValueError(f"{where}: no looks")
    names = [case.get("name") if isinstance(case, dict) else None for case in looks]
    if not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
        raise ValueError(f"{where}: every look needs its own name")
    for case in looks:
        values = {k: v for k, v in case.items() if k != "name"}
        if not values or set(values) - set(KEYS):
            raise ValueError(f"{where}: {case['name']}: give some of {', '.join(KEYS)}")
        for key, value in values.items():
            render(key, value)
    return looks


def load_training_looks(path):
    """The file of train_rlpd.py --looks (YAML):

        training_looks:
          settings: D:/SIMULATION/AutoDRIVE/Assets/StreamingAssets/real_car.json
          probability: 0.5        # share of the new training drives that get one of the looks below
          looks:
            - {name: grey 130, road_color: "133 130 128", road_grey: -1, exposure_limit_min_ev: -10, exposure_limit_max_ev: 9}
    """
    values = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("training_looks")
    if not isinstance(values, dict) or set(values) != {"settings", "probability", "looks"}:
        raise ValueError(f"{path}: training_looks needs settings, probability and looks")
    p = values["probability"]
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 < p <= 1:
        raise ValueError(f"{path}: probability must be in (0, 1]")
    check_looks(values["looks"], f"{path}: training_looks")
    return values


class TrainingLooks:
    """The look of each training drive: the one that stands in the settings file (the base), or for a share of the
    drives one of a few others. Evaluations and checks are driven with the base: use(None) before them.

    The base is read once, when this is made. While another look is in place the base is kept in `note` (see
    restore_interrupted). With a simulator that writes its look log, a look counts only when the log shows it:
    otherwise use() raises, and nothing is collected with a look nobody knows.
    """

    def __init__(self, settings, looks, probability, seed, note=None):
        self.settings, self.looks, self.probability, self.note = Path(settings), list(looks), float(probability), note
        self.rng = np.random.default_rng(seed)
        self.base = read_raw(self.settings)
        self.current = None
        self.strict = shown(self.settings) is not None

    def draw(self):
        """The look of the next drive: None (the base) or the name of one of the others."""
        if self.rng.random() >= self.probability:
            return None
        return self.looks[int(self.rng.integers(len(self.looks)))]["name"]

    def use(self, name):
        if name == self.current:
            return
        raw = dict(self.base)
        if name is not None:
            case = next(case for case in self.looks if case["name"] == name)
            raw.update({key: render(key, value) for key, value in case.items() if key != "name"})
            if self.note is not None:
                Path(self.note).write_text(json.dumps(dict(settings=str(self.settings), raw=self.base), indent=1),
                                           encoding="utf-8")
        write_raw(self.settings, raw)
        seen = _wait(self.settings, 2 * WAIT_S if self.strict else min(WAIT_S, 0.05))
        if self.strict and not seen:
            raise RuntimeError(f"Unity does not show the look {name or 'of the training (base)'} within {2 * WAIT_S:g} s")
        self.current = name
        if name is None and self.note is not None:
            Path(self.note).unlink(missing_ok=True)


def check_tests(tests, where="look_tests"):
    """Validate the look_tests section of a focus file: settings (file), every (steps), drives, looks [{name, keys}]."""
    if not isinstance(tests, dict) or set(tests) != {"settings", "every", "drives", "looks"}:
        raise ValueError(f"{where}: needs settings, every, drives and looks")
    if not (isinstance(tests["every"], int) and tests["every"] >= 1 and isinstance(tests["drives"], int) and tests["drives"] >= 1):
        raise ValueError(f"{where}: every and drives must be whole numbers of 1 or more")
    looks = tests["looks"]
    if not isinstance(looks, list) or not looks:
        raise ValueError(f"{where}: no looks")
    names = [case.get("name") if isinstance(case, dict) else None for case in looks]
    if not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
        raise ValueError(f"{where}: every look needs its own name")
    for case in looks:
        values = {k: v for k, v in case.items() if k != "name"}
        if not values or set(values) - set(KEYS):
            raise ValueError(f"{where}: {case['name']}: give some of {', '.join(KEYS)}")
        for key, value in values.items():
            render(key, value)
    return tests
