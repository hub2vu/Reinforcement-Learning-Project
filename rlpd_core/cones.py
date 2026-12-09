"""The zigzag's cones as the scene has them, or mirrored across the lane (left, right, ... becomes right, left, ...).

Unity's real_car.json: cones_mirror 0 / 1 for the groups named in cones_mirror_names (RealCarCones.cs of the Unity
project moves every cone of those groups to the other side of the lane's middle, and puts them back). Unity reads
the file once per second and after every scene load, and writes Logs/real_car_cones.txt: its first line says which
state is in place ("cones_mirror 1: ..."). The mirrored layout has its own line through the cones, so whoever
changes the layout also has to change the centerline the reward is computed with (train_rlpd.py --cone-layouts).

    layouts = ConeLayouts(settings_file, note=run_dir / NOTE)
    layouts.use(True)      # the next scene load has the cones mirrored; raises when Unity does not show it
    ...
    layouts.use(False)

While the mirrored layout is in place the fact is kept in `note`; restore_interrupted(note) puts the scene's own
layout back when a process was killed meanwhile.
"""
import json
from pathlib import Path
import re
import time

from . import look as looking

KEY = "cones_mirror"
NOTE = "cones_to_restore.json"
FIRST_LINE = re.compile(r"cones_mirror (\d+):")


def cones_log(settings):
    """Unity's Logs/real_car_cones.txt of the project the settings file belongs to."""
    return Path(settings).resolve().parents[2] / "Logs" / "real_car_cones.txt"


def shown(settings):
    """Which layout Unity says is in place: True (mirrored), False, or None when its log is not there."""
    try:
        found = FIRST_LINE.match(cones_log(settings).read_text(encoding="utf-8"))
    except OSError:
        return None
    return None if found is None else found.group(1) != "0"


def in_file(settings):
    """Which layout the settings file asks for."""
    return looking.read_values(settings, (KEY,))[KEY].strip() != "0"


def _wait(settings, mirrored, wait_s):
    end = time.time() + wait_s
    while True:
        if shown(settings) == mirrored:
            time.sleep(min(0.3, max(wait_s, 0.0)))
            return True
        if time.time() >= end:
            return False
        time.sleep(0.1)


class ConeLayouts:
    """Switches the cone layout of the simulator. `strict`: a simulator is there and says what it shows; a layout
    then counts only when its log shows it (otherwise use() raises: nothing is driven on a layout nobody knows)."""

    def __init__(self, settings, note=None):
        self.settings, self.note = Path(settings), note
        if in_file(self.settings):
            raise ValueError(f"{self.settings} asks for the mirrored cones already: put cones_mirror back to 0 first")
        self.current = False
        self.strict = shown(self.settings) is not None

    def use(self, mirrored):
        mirrored = bool(mirrored)
        if mirrored == self.current:
            return
        if mirrored and self.note is not None:
            Path(self.note).write_text(json.dumps(dict(settings=str(self.settings))), encoding="utf-8")
        looking.write_values(self.settings, {KEY: "1" if mirrored else "0"})
        seen = _wait(self.settings, mirrored, 2 * looking.WAIT_S if self.strict else min(looking.WAIT_S, 0.05))
        if self.strict and not seen:
            raise RuntimeError(f"Unity does not show the cones {'mirrored' if mirrored else 'as the scene has them'} "
                               f"within {2 * looking.WAIT_S:g} s")
        self.current = mirrored
        if not mirrored and self.note is not None:
            Path(self.note).unlink(missing_ok=True)


def restore_interrupted(note):
    """Put the scene's own cone layout back after a killed process. True when there was something to put back."""
    note = Path(note)
    if not note.is_file():
        return False
    settings = json.loads(note.read_text(encoding="utf-8"))["settings"]
    looking.write_values(settings, {KEY: "0"})
    _wait(settings, False, looking.WAIT_S)
    note.unlink()
    return True
