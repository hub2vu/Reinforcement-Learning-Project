"""What the teacher decides at each tick: a steering angle and a speed (no ROS in this file).

It knows where the car really is (ground truth) and follows the route:

  steering   aim at the route point a short distance ahead (pure pursuit), from where the car will be when the
             command takes effect
  speed      the route's speed limit, lowered by two rules:
               red light   -> stop with the front bumper just before the stop line, go on when it is green
               car ahead   -> keep a gap; stop behind it if it stands

One decision is meant to hold until the next one (10 times per second), like the model that will learn from it.
"""
import math
from dataclasses import dataclass

import numpy as np

from .route import DS, SPEED_AHEAD, CarShape


@dataclass
class DrivingSettings:
    lookahead: float = 0.32          # [m] aim point distance at standstill
    lookahead_per_speed: float = 0.25    # [s] added per m/s
    reaction: float = 0.15           # [s] the pose is taken this far ahead before steering (command delay + servo)
    max_steer_deg: float = 25.0      # a little inside the car's 26.2 degrees
    stop_brake: float = 0.45         # [m/s^2] how hard to slow down for the stop line
    stop_tolerance: float = 0.04     # [m] closer than this to the stop point: stand still
    stop_overrun: float = 0.06       # [m] the car rolls this much further than asked (measured in Unity): ask earlier
    red_horizon: float = 4.0         # [m] a red light further away than this is ignored
    gap_keep: float = 0.45           # [m] bumper to bumper behind a car that stands
    gap_gain: float = 1.2            # [1/s] speed allowed per metre of extra gap
    gap_horizon: float = 3.0         # [m] cars further ahead than this are ignored
    lane_half_width: float = 0.45    # [m] a car this far off the route is not "ahead"
    other_car_half_length: float = 0.22


@dataclass
class Decision:
    steering: float      # [rad] wheel angle, left positive
    speed: float         # [m/s]
    s: float             # arc position of the car on the route
    offset: float        # [m] car left of the route
    reason: str          # what limits the speed: 'route', 'red light', 'car ahead'


class Teacher:
    def __init__(self, route, settings=None, car=None):
        self.route, self.st, self.car = route, settings or DrivingSettings(), car or CarShape()
        self.s = None

    def decide(self, x, y, yaw, speed, yaw_rate, red_light, cars):
        """x, y, yaw: rear axle in the map frame; cars: (x, y, yaw) of every other car that can be seen."""
        st, route = self.st, self.route
        self.s, offset = route.nearest(x, y, around=self.s)
        s = self.s

        # steering: where will the car be when this command acts?
        t = st.reaction
        px = x + speed * math.cos(yaw + 0.5 * yaw_rate * t) * t
        py = y + speed * math.sin(yaw + 0.5 * yaw_rate * t) * t
        pyaw = yaw + yaw_rate * t
        ps, _ = route.nearest(px, py, around=s)
        reach = st.lookahead + st.lookahead_per_speed * abs(speed)
        tx, ty = route.ahead(ps, reach)
        dx, dy = tx - px, ty - py
        local_y = -math.sin(pyaw) * dx + math.cos(pyaw) * dy          # aim point to the left of the car
        chord2 = max(dx * dx + dy * dy, 1e-6)
        steering = math.atan(self.car.wheelbase * 2.0 * local_y / chord2)
        limit = math.radians(st.max_steer_deg)
        steering = max(-limit, min(limit, steering))

        # speed
        i = route.index(s)
        target = float(min(route.speed[i], route.speed[route.index(s + SPEED_AHEAD)]))
        reason = 'route'
        if red_light and route.stop_s >= 0.0:
            to_stop = route.gap(s, route.stop_s) - st.stop_overrun
            if to_stop > route.length - 0.3:                           # a little past the stop point: still waiting there
                to_stop -= route.length
            if -0.3 < to_stop < st.red_horizon:
                allowed = 0.0 if to_stop < st.stop_tolerance else math.sqrt(2.0 * st.stop_brake * to_stop)
                if allowed < target:
                    target, reason = allowed, 'red light'
        for ox, oy, _ in cars:
            so, off = route.nearest(ox, oy)
            if abs(off) > st.lane_half_width:
                continue
            gap = route.gap(s, so) - self.car.front - st.other_car_half_length
            if gap > st.gap_horizon:
                continue
            allowed = max(0.0, st.gap_gain * (gap - st.gap_keep))
            if allowed < target:
                target, reason = allowed, 'car ahead'
        return Decision(steering=steering, speed=target, s=s, offset=offset, reason=reason)


def footprint(x, y, yaw, car):
    """The four corners of the car body (front left, front right, rear right, rear left)."""
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for forward, left in ((car.front, car.half_width), (car.front, -car.half_width), (-car.rear, -car.half_width), (-car.rear, car.half_width)):
        out.append((x + c * forward - s * left, y + s * forward + c * left))
    return out


def body_gap(x, y, yaw, car, qx, qy):
    """Distance from the car body to each of the points (qx, qy) (arrays); 0 inside the body."""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = qx - x, qy - y
    forward, left = c * dx + s * dy, -s * dx + c * dy
    return np.hypot(np.maximum(np.maximum(-car.rear - forward, forward - car.front), 0), np.maximum(np.abs(left) - car.half_width, 0))


def cone_gap(x, y, yaw, car, cones, half):
    """Distance from the car body to the nearest cone, each cone taken as the square it stands on
    (cones: (N, 2) centres, half: half the side of the square, sides along the map axes).
    Two shapes with corners are nearest at a corner of one of them: the squares' corners against the body,
    and the body's corners against the squares."""
    corners = np.concatenate([cones + (a, b) for a in (-half, half) for b in (-half, half)])
    best = float(np.min(body_gap(x, y, yaw, car, corners[:, 0], corners[:, 1])))
    for fx, fy in footprint(x, y, yaw, car):
        best = min(best, float(np.min(np.hypot(np.maximum(np.abs(cones[:, 0] - fx) - half, 0), np.maximum(np.abs(cones[:, 1] - fy) - half, 0)))))
    return best


__all__ = ['DrivingSettings', 'Decision', 'Teacher', 'footprint', 'body_gap', 'cone_gap', 'DS']
