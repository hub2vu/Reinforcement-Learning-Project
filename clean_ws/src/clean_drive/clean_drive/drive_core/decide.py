"""What drive_core does in one tick: which mode it is in and which command goes out (no ROS).

  WAIT_INPUTS  a picture, a scan, the speed or vesc_bridge's state has never arrived      -> speed 0, wheels straight
  HOLD         vesc_bridge reports DEADMAN or ESTOP: the operator holds the car           -> speed 0, wheels straight
  STALE        picture, scan or speed older than stale_s (camera or a driver hangs)       -> speed 0, wheels as they were
  DRIVE        the model's steering and speed
  RED_STOP     the model's steering, speed 0: the traffic-light guard sees red
  FAULT        the camera reports an error, or the model returned a number that is none   -> speed 0, wheels straight

A command goes out in every mode, so vesc_bridge's CMD_TIMEOUT means one thing only: this node is late or gone.
After WAIT_INPUTS, HOLD and FAULT the model starts with empty memory, like every drive it was trained and tested on.
STALE keeps the memory (the test drives did the same when the simulator stood still for a moment).
A model that takes the yaw rate (model.needs_yaw_rate) waits for it and goes STALE without it, like the other inputs.
"""
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from .model import Decision

WAIT_INPUTS, HOLD, STALE, DRIVE, RED_STOP, FAULT = 'WAIT_INPUTS', 'HOLD', 'STALE', 'DRIVE', 'RED_STOP', 'FAULT'
HELD_BY_OPERATOR = ('DEADMAN', 'ESTOP')       # vesc_bridge states (clean_drivers/vesc_bridge/safety.py)


@dataclass
class Inputs:
    """The newest of everything at one tick. *_t = time.monotonic() when it arrived, None = never."""
    now: float
    frame: Optional[np.ndarray] = None       # BGR uint8
    frame_t: Optional[float] = None
    ranges: Optional[np.ndarray] = None      # [m]
    ranges_t: Optional[float] = None
    speed_mps: Optional[float] = None
    speed_t: Optional[float] = None
    yaw_rate: Optional[float] = None         # [rad/s], left turn positive; only for a model that takes it
    yaw_rate_t: Optional[float] = None
    bridge_state: str = ''
    bridge_t: Optional[float] = None
    camera_error: str = ''


@dataclass
class Command:
    mode: str
    reason: str
    steering_rad: float
    speed_mps: float
    decision: Optional[Decision] = None      # set when the model was asked


class Driver:
    def __init__(self, model, stale_s=0.5, follow_bridge=True, bridge_stale_s=1.0):
        self.model = model
        self.stale_s, self.follow_bridge, self.bridge_stale_s = float(stale_s), bool(follow_bridge), float(bridge_stale_s)
        self.needs_yaw_rate = bool(getattr(model, 'needs_yaw_rate', False))
        self._start_empty = True
        self.steering = 0.0
        self.model_steps = 0
        self.stale_ticks = 0

    def _stand(self, mode, reason):
        self._start_empty = True
        self.steering = 0.0
        return Command(mode, reason, 0.0, 0.0)

    def _arrivals(self, i):
        times = [('picture', i.frame_t), ('scan', i.ranges_t), ('speed', i.speed_t)]
        return times + [('yaw rate', i.yaw_rate_t)] if self.needs_yaw_rate else times

    def tick(self, i: Inputs) -> Command:
        if i.camera_error:
            return self._stand(FAULT, f'camera: {i.camera_error}')
        missing = [name for name, t in self._arrivals(i) if t is None]
        if missing:
            return self._stand(WAIT_INPUTS, f'no {", ".join(missing)} yet')
        if self.follow_bridge:
            if i.bridge_t is None or i.now - i.bridge_t > self.bridge_stale_s:
                return self._stand(WAIT_INPUTS, 'no state from vesc_bridge')
            if i.bridge_state in HELD_BY_OPERATOR:
                return self._stand(HOLD, f'vesc_bridge: {i.bridge_state}')
        old = [f'{name} {i.now - t:.2f} s old' for name, t in self._arrivals(i) if i.now - t > self.stale_s]
        if old:
            self.stale_ticks += 1
            return Command(STALE, ', '.join(old), self.steering, 0.0)
        if self._start_empty:
            self.model.reset()
            self._start_empty = False
        if self.needs_yaw_rate:
            d = self.model.step(i.frame, i.ranges, i.speed_mps, i.yaw_rate)
        else:
            d = self.model.step(i.frame, i.ranges, i.speed_mps)
        self.model_steps += 1
        if not (math.isfinite(d.steering_rad) and math.isfinite(d.speed_mps)):
            return self._stand(FAULT, 'the model returned a number that is none')
        self.steering = d.steering_rad
        if d.stop:
            return Command(RED_STOP, 'red light', d.steering_rad, 0.0, d)
        return Command(DRIVE, '', d.steering_rad, max(0.0, d.speed_mps), d)
