"""teacher.driving: one decision, and a whole lap with a simple model of the car (no ROS)."""
import math

import pytest

from clean_sim.teacher import route as R
from clean_sim.teacher.driving import DrivingSettings, Teacher, cone_gap

from conftest import STOP_X


def on_route(route, s, left=0.0):
    """Pose on the route at arc position s, moved `left` metres sideways."""
    i = route.index(s)
    h = route.heading[i]
    return route.xy[i, 0] - math.sin(h) * left, route.xy[i, 1] + math.cos(h) * left, h


def decide(route, s, left=0.0, speed=0.6, red=False, cars=()):
    x, y, yaw = on_route(route, s, left)
    return Teacher(route).decide(x, y, yaw, speed, 0.0, red, list(cars))


def test_on_a_straight_it_goes_straight_at_the_route_speed(route):
    d = decide(route, 3.0, speed=0.8)
    assert d.steering == pytest.approx(0.0, abs=0.01)
    assert d.speed == pytest.approx(R.RouteSettings().cruise) and d.reason == 'route'


def test_it_steers_back_to_the_line(route):
    assert decide(route, 3.0, left=0.10).steering < -0.05           # left of the line: steer right
    assert decide(route, 3.0, left=-0.10).steering > 0.05
    limit = math.radians(DrivingSettings().max_steer_deg)
    assert decide(route, 3.0, left=0.40).steering == pytest.approx(-limit)


def test_red_light_slows_down_to_a_stop_at_the_stop_point(route):
    st = DrivingSettings()
    far = decide(route, route.stop_s - 5.0, red=True)
    assert far.reason == 'route'                                     # further than red_horizon: not yet
    near = decide(route, route.stop_s - 0.5, red=True)
    assert near.reason == 'red light'
    assert near.speed == pytest.approx(math.sqrt(2 * st.stop_brake * (0.5 - st.stop_overrun)), abs=0.02)
    assert decide(route, route.stop_s, speed=0.0, red=True).speed == 0.0
    assert decide(route, route.stop_s + 0.05, speed=0.0, red=True).speed == 0.0     # rolled a little too far: still waits
    assert decide(route, route.stop_s, speed=0.0, red=False).speed > 0.3           # green: go
    assert decide(route, route.stop_s + 1.0, red=True).reason == 'route'            # already past the line


def test_car_ahead_sets_the_speed_by_the_gap(route):
    car, st = R.CarShape(), DrivingSettings()
    s = 3.0

    def other(bumper_gap, left=0.0):
        x, y, yaw = on_route(route, s + car.front + st.other_car_half_length + bumper_gap, left)
        return [(x, y, yaw)]

    assert decide(route, s, cars=other(0.30)).speed == 0.0                          # closer than gap_keep: stand
    d = decide(route, s, cars=other(0.70))
    assert d.reason == 'car ahead' and d.speed == pytest.approx(st.gap_gain * (0.70 - st.gap_keep), abs=0.03)
    assert decide(route, s, cars=other(2.5)).reason == 'route'                      # far enough
    assert decide(route, s, cars=other(0.30, left=1.0)).reason == 'route'           # beside the lane
    assert decide(route, s, cars=other(-1.5)).reason == 'route'                     # behind


def test_a_lap_with_a_simple_car_stays_on_the_line_and_stops_at_red(route):
    """Bicycle model with a speed response of 0.25 s and a limited steering rate, decisions 10 times per second.
    (Where exactly the Unity car stops is tuned in Unity with stop_overrun; here it only has to be near the line.)"""
    car = R.CarShape()
    teacher = Teacher(route)
    x, y, yaw = on_route(route, 2.0, left=0.08)
    v = steer = 0.0
    dt, worst, stood_at, red_until, red_done, nearest_cone = 0.01, 0.0, None, None, False, 9.0
    decision = None
    t = 0.0
    travelled = 0.0
    while travelled < route.length + 1.0 and t < 150.0:
        ahead = route.gap(teacher.s if teacher.s is not None else 2.0, route.stop_s)
        if not red_done and red_until is None and ahead < 1.4:
            red_until = t + 5.0                                      # the light turns red as the car comes near
        red = red_until is not None and t < red_until
        if red_until is not None and t >= red_until:
            red_done = True
        if decision is None or round(t / dt) % 10 == 0:
            decision = teacher.decide(x, y, yaw, v, v * math.tan(steer) / car.wheelbase, red, [])
            if t > 3.0 and route.zone[route.index(decision.s)] != R.CONES:      # between the staggered cones the line asks for more than the car can do
                worst = max(worst, abs(decision.offset))
        v += (decision.speed - v) * dt / 0.25
        steer += max(-math.radians(200) * dt, min(math.radians(200) * dt, decision.steering - steer))
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += v * math.tan(steer) / car.wheelbase * dt
        travelled += v * dt
        nearest_cone = min(nearest_cone, cone_gap(x, y, yaw, car, route.cones, R.RouteSettings().cone_radius))
        if red and v < 0.01 and stood_at is None and t > 3.0:
            stood_at = x + car.front
        t += dt
    assert travelled >= route.length                                  # it came around
    assert worst < 0.06
    assert nearest_cone > 0.04                                        # body to the squares the cones stand on (straight through the band: 0.02)
    line = STOP_X + R.RouteSettings().stop_line_offset
    assert stood_at is not None and 0.0 < line - stood_at < 0.25      # bumper before the line while it was red
    print(f'worst {worst:.3f} m off the line, nearest cone {nearest_cone:.3f} m, stood {line - stood_at:.3f} m before the line')
