"""The text lines Unity's SimGroundTruth.cs sends, turned into numbers (no ROS in this file).

Unity connects to 127.0.0.1:<port> and sends one JSON line 50 times per second. Unity's ground plane is (x, z) with
directions as forward vectors; here it becomes the map frame of SimTruth.msg: X = x, Y = z, angles counter-clockwise.
"""
import json
import math
from dataclasses import dataclass, field

from ..unity_port import UnityPort


@dataclass
class Truth:
    sim_time: float
    x: float                 # middle of the rear axle
    y: float
    yaw: float
    speed: float             # along the heading
    yaw_rate: float          # left turn positive
    steering_deg: float      # left positive
    collisions: int
    red_light: bool
    cars: list = field(default_factory=list)   # (x, y, yaw) of every other car that is switched on


def no_vehicles(map_file):
    """[(x, y)] of what Unity counts as another car although it is none: it has the script of the other cars but no
    way to drive along (2026-11-29: the invisible parent object of a corridor of cones). From Unity's map file; an
    empty list when the file cannot be read."""
    try:
        with open(map_file, encoding='utf-8') as f:
            return [(c['x'], c['z']) for c in json.load(f)['cars'] if not c['waypoints']]
    except (OSError, ValueError, KeyError):
        return []


def parse_line(line):
    """One line of the stream -> Truth, or None if the line is damaged."""
    try:
        d = json.loads(line)
        fx, fz = float(d['fx']), float(d['fz'])
        cars = [(float(c[0]), float(c[1]), math.atan2(float(c[3]), float(c[2]))) for c in d.get('cars', []) if c and c[4]]
        return Truth(
            sim_time=float(d['t']), x=float(d['rx']), y=float(d['rz']), yaw=math.atan2(fz, fx),
            speed=float(d['vx']) * fx + float(d['vz']) * fz,
            yaw_rate=-float(d['wy']),                 # Unity turns clockwise for positive y rotation
            steering_deg=-float(d['steer_deg']),      # Unity's wheel angle is positive to the right
            collisions=int(d['collisions']), red_light=bool(d['red']), cars=cars)
    except (ValueError, KeyError, TypeError, IndexError):
        return None


class TruthLink:
    """Waits for Unity on a local port and hands out the lines that have arrived."""

    def __init__(self, port):
        self.unity = UnityPort(port)
        self.connection = 0          # the connection that `rest` came from
        self.rest = b''
        self.damaged = 0

    @property
    def connected(self):
        return self.unity.connected

    def poll(self):
        """All samples received since the last call, oldest first (empty list if nothing came)."""
        data = self.unity.read()
        if self.unity.connections != self.connection:
            self.connection, self.rest = self.unity.connections, b''
        *lines, self.rest = (self.rest + data).split(b'\n')
        out = []
        for line in lines:
            sample = parse_line(line)
            if sample is None:
                self.damaged += 1
            else:
                out.append(sample)
        return out

    def close(self):
        self.unity.close()
