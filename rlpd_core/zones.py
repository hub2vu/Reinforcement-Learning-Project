"""Speed targets by stretch of the track.

The teacher drives each kind of stretch (zone) at its own speed: the cone zigzag 0.45 m/s, the cone corridor 0.45,
the sharp turns 0.50, the dark tunnel 0.60, the plain lane 0.9-1.1. A stage file may ask for the same of the
policy (section zone_speed, rlpd_core/stage2.py): in a zone with a target the reward's progress term is

    progress * (target - |v_progress - target|)        instead of        progress * v_progress

so it is what it was up to the target and falls again above it, by as much as it rose: the nearer the speed to
the target, the higher the reward, from both sides. Zones without a target (the plain lane) keep progress * v.

A stage file may also weigh the path terms more in chosen zones (section zone_path): there the distance from the
line counts with that zone's `lateral` weight and the heading error with its `heading` weight, instead of the
weights of the reward section. For a stretch where the car has to stay on the teacher's line (the cone zigzag:
the line passes the cones at 10 cm).

And it may charge for going too slowly in chosen zones (section zone_slow): below the speed `below` every step
costs  weight * (below - v_progress)  more, and a drive that ends there by standing still (a stall) costs
`stall_penalty` instead of the stall rule's own penalty. For a stretch where the policy took to standing still
because that was cheaper than touching a cone (2026-12-03: a stall cost 7.5 all in all, a crash 15).

Where the zones are:
  online   a file beside the centerline, <centerline>.zones.csv with start_s,end_s,zone (metres along the
           centerline, from the teacher's route for that scene: clean_sim/teacher/route.py `zone`);
  offline  the zone the teacher noted with every sample (samples.npz `zone`, numbers as in ZONE_NAMES).
The policy never gets the zone: it has to tell from what it sees.
"""
import csv
import math
from pathlib import Path

import numpy as np

ZONE_NAMES = {1: "lane", 2: "cones", 3: "cone corridor", 4: "tunnel", 5: "sharp turn"}


def tent(v, target):
    """What the progress weight multiplies in a zone with a target speed (see the top of the file)."""
    return target - abs(v - target)


def check_targets(targets, where="zone_speed"):
    """{zone name: target speed in m/s}, validated."""
    if not isinstance(targets, dict) or not targets:
        raise ValueError(f"{where}: targets must name at least one zone")
    known = set(ZONE_NAMES.values())
    for name, speed in targets.items():
        if name not in known:
            raise ValueError(f"{where}: unknown zone {name!r} (known: {sorted(known)})")
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not (math.isfinite(speed) and speed > 0):
            raise ValueError(f"{where}: the target speed of {name} must be a positive number")
    return {name: float(speed) for name, speed in targets.items()}


def target_of_zone_id(targets, zone_id):
    """The target speed of a sample the teacher noted with this zone number; None in a zone without a target."""
    return None if targets is None else targets.get(ZONE_NAMES.get(int(zone_id)))


def check_path(path, where="zone_path"):
    """{zone name: {"lateral": weight, "heading": weight}}, validated."""
    if not isinstance(path, dict) or not path:
        raise ValueError(f"{where}: must name at least one zone")
    known = set(ZONE_NAMES.values())
    out = {}
    for name, weights in path.items():
        if name not in known:
            raise ValueError(f"{where}: unknown zone {name!r} (known: {sorted(known)})")
        required = {"lateral", "heading"}
        proximity = {"proximity_peak", "proximity_radius_m"}
        if not isinstance(weights, dict) or set(weights) not in (required, required | proximity):
            raise ValueError(f"{where}: {name} needs lateral and heading")
        for key, value in weights.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{where}: {name}.{key} must be a number of 0 or more")
        if proximity <= weights.keys() and (weights["proximity_radius_m"] <= 0 or weights["lateral"] != 0):
            raise ValueError(f"{where}: proximity bonus needs a positive radius and zero lateral penalty")
        out[name] = {key: float(value) for key,value in weights.items()}
    return out


def path_of_zone_id(path, zone_id):
    """The path weights of a sample the teacher noted with this zone number; None where the reward's own apply."""
    return None if path is None else path.get(ZONE_NAMES.get(int(zone_id)))


def check_slow(slow, where="zone_slow"):
    """{zone name: {"below": m/s, "weight": per m/s and step, "stall_penalty": for a stall in that zone}}, validated."""
    if not isinstance(slow, dict) or not slow:
        raise ValueError(f"{where}: must name at least one zone")
    known = set(ZONE_NAMES.values())
    out = {}
    for name, rule in slow.items():
        if name not in known:
            raise ValueError(f"{where}: unknown zone {name!r} (known: {sorted(known)})")
        if not isinstance(rule, dict) or set(rule) != {"below", "weight", "stall_penalty"}:
            raise ValueError(f"{where}: {name} needs below, weight and stall_penalty")
        for key, value in rule.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{where}: {name}.{key} must be a number of 0 or more")
        out[name] = {key: float(rule[key]) for key in ("below", "weight", "stall_penalty")}
    return out


def slow_of_zone_id(slow, zone_id):
    """The rule for going too slowly of a sample the teacher noted with this zone number; None where there is none."""
    return None if slow is None else slow.get(ZONE_NAMES.get(int(zone_id)))


def zones_file(centerline_path):
    """Where the zones of a centerline CSV are kept: beside it, <name>.zones.csv."""
    path = Path(centerline_path)
    return path.with_name(path.stem + ".zones.csv")


class TrackZones:
    """The zones along one centerline: stretches [start_s, end_s) in driving order, without gaps, from 0."""

    def __init__(self, rows):
        rows = [(float(a), float(b), str(name)) for a, b, name in rows]
        if not rows or rows[0][0] != 0.0:
            raise ValueError("the zones must begin at 0 m")
        for (a, b, name), nxt in zip(rows, rows[1:] + [None]):
            if not (b > a and math.isfinite(b)) or name not in set(ZONE_NAMES.values()):
                raise ValueError(f"invalid zone row {a}, {b}, {name}")
            if nxt is not None and abs(nxt[0] - b) > 1e-9:
                raise ValueError(f"the zones leave a gap or overlap at {b} m")
        self.rows = rows
        self.starts = np.array([a for a, _, _ in rows])
        self.end = rows[-1][1]

    @classmethod
    def from_csv(cls, path):
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if set(reader.fieldnames or ()) != {"start_s", "end_s", "zone"}:
                raise ValueError(f"{path}: expected CSV header start_s,end_s,zone")
            return cls([(row["start_s"], row["end_s"], row["zone"]) for row in reader])

    def name_at(self, route_s):
        """The zone at route_s metres; beyond the last stretch (rounding at the lap's end) it is the last one."""
        if not (math.isfinite(route_s) and route_s >= 0):
            raise ValueError("route_s must be 0 or more")
        return self.rows[min(int(np.searchsorted(self.starts, route_s, side="right")) - 1, len(self.rows) - 1)][2]

    def names_at(self, route_s):
        index = np.clip(np.searchsorted(self.starts, np.asarray(route_s, np.float64), side="right") - 1, 0, len(self.rows) - 1)
        return [self.rows[i][2] for i in index]


class SpeedTargets:
    """What the stage asks by zone, for the environment: route_s -> target speed (or None), and route_s -> the
    path weights of that zone (or None). `targets` and `path` are the stage's zone_speed targets and zone_path;
    either may be missing."""

    def __init__(self, zones, targets=None, path=None, slow=None):
        if not targets and not path and not slow:
            raise ValueError("neither speed targets nor path weights nor a rule for going slowly by zone")
        self.zones = zones
        self.targets = check_targets(targets) if targets else {}
        self.path = check_path(path) if path else {}
        self.slow = check_slow(slow) if slow else {}

    @classmethod
    def for_centerline(cls, centerline_path, targets, length=None, path=None, slow=None):
        file = zones_file(centerline_path)
        if not file.is_file():
            raise FileNotFoundError(f"The stage has rules by zone, but the centerline has no zones file: {file}")
        zones = TrackZones.from_csv(file)
        if length is not None and abs(zones.end - length) > 0.1:
            raise ValueError(f"{file}: the zones end at {zones.end:.2f} m, the centerline is {length:.2f} m long")
        return cls(zones, targets, path, slow)

    def __call__(self, route_s):
        return self.targets.get(self.zones.name_at(route_s))

    def path_at(self, route_s):
        return self.path.get(self.zones.name_at(route_s))

    def slow_at(self, route_s):
        return self.slow.get(self.zones.name_at(route_s))

    def array(self, route_s):
        """Targets for many positions; NaN where there is none."""
        return np.array([self.targets.get(name, np.nan) for name in self.zones.names_at(route_s)], np.float64)
