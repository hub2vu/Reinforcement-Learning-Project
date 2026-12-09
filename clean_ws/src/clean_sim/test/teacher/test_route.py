"""teacher.route: the line built from the map (no ROS)."""
import math

import numpy as np
import pytest

from clean_sim.teacher import route as R

from conftest import CORRIDOR_WIDTH, SLALOM, STOP_X, XL, XR, YB, YT, corridor_middle


def test_loop_is_closed_and_evenly_spaced(route):
    steps = np.hypot(*(np.roll(route.xy, -1, axis=0) - route.xy).T)
    assert steps.max() < 2.5 * R.DS and steps[:-1].min() > 0.5 * R.DS
    r = R.RouteSettings().turn_radius
    plain = 2 * (XR - XL) + 2 * (YT - YB) - 8 * r + 2 * math.pi * r     # rounded rectangle without the cone detours
    assert plain < route.length < plain + 0.6


def test_corners_are_arcs_the_car_can_drive(route):
    st = R.RouteSettings()
    corner = route.zone == R.SHARP_TURN
    assert np.abs(route.curvature[corner]).max() == pytest.approx(1.0 / st.turn_radius, rel=0.1)
    # the car's tightest circle; between the staggered cones the line asks for more on purpose (slalom_swing)
    assert np.abs(route.curvature[route.zone != R.CONES]).max() < 1.0 / 0.65
    assert route.speed[corner].max() <= st.turn_speed + 1e-9


def test_line_passes_the_staggered_cones_on_the_free_side(route):
    car, st = R.CarShape(), R.RouteSettings()
    top = route.xy[np.abs(route.xy[:, 1] - YT) < 1.0]
    for x, offsets in SLALOM:
        y = top[np.argmin(np.abs(top[:, 0] - x)), 1] - YT
        assert y * np.mean(offsets) < 0                                 # on the other side of the lane middle
        nearest_cone = min(offsets, key=abs)
        assert abs(nearest_cone - y) > car.half_width + st.cone_radius  # the body does not reach the cone
        s, _ = route.nearest(x, YT + y)
        assert route.zone[route.index(s)] == R.CONES


def test_line_follows_the_cone_corridor_out_of_the_lane(route):
    top = route.xy[(route.xy[:, 1] > YT - 1.5) & (route.xy[:, 0] > 1.5) & (route.xy[:, 0] < 10.5)]
    for x in (4.3, 4.0, 3.7):
        y = top[np.argmin(np.abs(top[:, 0] - x)), 1] - YT
        assert abs(y - corridor_middle(x)) < CORRIDOR_WIDTH / 2 - R.CarShape().half_width - R.RouteSettings().cone_radius
        s, _ = route.nearest(x, YT + y)
        assert route.zone[route.index(s)] == R.CORRIDOR
    assert abs(corridor_middle(4.0)) > R.RouteSettings().lane_width / 2   # there the corridor really is outside the lane


def test_cones_below_the_floor_are_ignored(route, sim_map):
    assert len(route.cones) == len(sim_map['cones']) - 1


def test_speed_comes_down_before_a_slower_stretch(route):
    st = R.RouteSettings()
    after = np.roll(route.speed, -1)
    assert np.all(route.speed ** 2 <= after ** 2 + 2 * st.brake * R.DS + 1e-9)
    assert route.speed.max() == pytest.approx(st.cruise) and route.speed.min() > 0.2


def test_a_practice_lane_slows_down_for_its_end_only_behind_brakes_for_end(route, sim_map):
    cone = lambda x, z: {'x': x, 'y': 0.1, 'z': z}
    lane = dict(sim_map, rear_axle_x=0.0, rear_axle_z=-20.0, car_fx=1.0, car_fz=0.0,          # the car stands 20 m beside the track
                cones=[cone(3.0 + 0.2 * i, -20.0 + side) for i in range(8) for side in (-0.45, 0.45)])
    line, st = R.build(lane, R.RouteSettings(), R.CarShape()), R.RouteSettings()
    assert not line.loop and route.brakes_for_end() == math.inf
    first_slower = line.index(line.brakes_for_end() + R.SPEED_AHEAD) + 1
    assert line.speed[:first_slower].min() == pytest.approx(st.cone_speed)                  # up to there: only the cones slow it down
    assert np.all(np.diff(line.speed[first_slower - 1:]) <= 0) and line.speed[first_slower] < st.cone_speed and line.speed[-1] == 0.0


def test_stop_point_puts_the_bumper_before_the_line(route):
    car, st = R.CarShape(), R.RouteSettings()
    x, y = route.xy[route.index(route.stop_s)]
    assert y == pytest.approx(YB, abs=0.01)
    assert x + car.front == pytest.approx(STOP_X + st.stop_line_offset - st.stop_gap, abs=R.DS)


def test_nearest_gives_arc_position_and_side(route):
    s, off = route.nearest(5.0, 0.10)                      # bottom row runs in +X: +Y is left
    assert off == pytest.approx(0.10, abs=0.005)
    s2, off2 = route.nearest(5.5, -0.05, around=s)
    assert s2 - s == pytest.approx(0.5, abs=R.DS) and off2 == pytest.approx(-0.05, abs=0.005)
    assert route.gap(route.length - 1.0, 1.0) == pytest.approx(2.0)     # across the end of the loop
