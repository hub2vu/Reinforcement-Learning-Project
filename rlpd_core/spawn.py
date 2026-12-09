"""Start places other than the scene's own start, for a part of the training drives.

A spawn is a place on the centerline, given by its distance along the lap (route_s, metres). The car is put there
standing still, on the line and looking along it. Each new drive of the training begins at a spawn with that
spawn's probability and at the scene's start otherwise; evaluations always begin at the scene's start.

File (YAML):

    spawns:
      - name: zigzag_entry
        route_s: 16.2          # metres along the centerline given to train_rlpd.py
        probability: 0.4       # share of the new drives that begin here
        jitter_m: 0.2          # each time somewhere in route_s +- this (default 0)
        pass_route_s: 22.0     # reaching this place counts as "passed the section" in the run's statistics
        lateral_jitter_m: 0.2  # each time up to this far to the left or right of the line (default 0)
        yaw_jitter_deg: 12     # each time turned up to this much from the line's direction (default 0)
"""
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Spawn:
    name: str
    route_s: float
    probability: float
    jitter_m: float = 0.0
    pass_route_s: float | None = None
    lateral_jitter_m: float = 0.0
    yaw_jitter_deg: float = 0.0


def load_spawns(path):
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    spawns = [Spawn(**entry) for entry in values.get("spawns") or []]
    if not spawns:
        raise ValueError(f"{path}: no spawns")
    if len({s.name for s in spawns}) != len(spawns):
        raise ValueError(f"{path}: spawn names must differ")
    for s in spawns:
        numbers = [s.route_s, s.probability, s.jitter_m, s.lateral_jitter_m, s.yaw_jitter_deg] + (
            [] if s.pass_route_s is None else [s.pass_route_s])
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in numbers):
            raise ValueError(f"{path}: {s.name}: numbers must be finite")
        if not 0 < s.probability <= 1 or s.jitter_m < 0 or s.lateral_jitter_m < 0 or s.yaw_jitter_deg < 0:
            raise ValueError(f"{path}: {s.name}: probability must be in (0, 1] and the jitters 0 or more")
    if sum(s.probability for s in spawns) > 1 + 1e-9:
        raise ValueError(f"{path}: the probabilities add up to more than 1")
    return spawns


def pose_at(centerline, route_s):
    """(x, y, yaw) of the point route_s metres along the centerline, looking along it (y is Unity's z)."""
    if centerline.closed:
        route_s = route_s % centerline.length
    if not 0 <= route_s <= centerline.length:
        raise ValueError(f"route_s {route_s} is not on the centerline (0..{centerline.length:.2f} m)")
    i = min(int(np.searchsorted(centerline.distances, route_s, side="right")) - 1, len(centerline.starts) - 1)
    x, y = centerline.starts[i] + (route_s - centerline.distances[i]) * centerline.tangents[i]
    tx, ty = centerline.tangents[i]
    return float(x), float(y), math.atan2(ty, tx)


class Spawner:
    """Draws where the next drive begins: None (the scene's start) or a spawn with its pose."""

    def __init__(self, spawns, centerline, seed):
        self.spawns, self.centerline = list(spawns), centerline
        self.rng = np.random.default_rng(seed)
        for s in self.spawns:
            for edge in (s.route_s - s.jitter_m, s.route_s + s.jitter_m):
                pose_at(centerline, edge)

    def draw(self):
        u = self.rng.random()
        for s in self.spawns:
            if u < s.probability:
                route_s = s.route_s + (self.rng.uniform(-s.jitter_m, s.jitter_m) if s.jitter_m else 0.0)
                x, y, yaw = pose_at(self.centerline, route_s)
                pose = dict(name=s.name, route_s=float(route_s), pass_route_s=s.pass_route_s)
                if s.lateral_jitter_m or s.yaw_jitter_deg:
                    # beside the line (left of it is positive) and turned from its direction
                    left = float(self.rng.uniform(-s.lateral_jitter_m, s.lateral_jitter_m)) if s.lateral_jitter_m else 0.0
                    turn = float(self.rng.uniform(-s.yaw_jitter_deg, s.yaw_jitter_deg)) if s.yaw_jitter_deg else 0.0
                    x, y = x - left * math.sin(yaw), y + left * math.cos(yaw)
                    yaw += math.radians(turn)
                    pose.update(lateral_m=round(left, 3), yaw_deg=round(turn, 2))
                return dict(pose, x=x, y=y, yaw=yaw)
            u -= s.probability
        return None
