"""A small made-up course for the teacher tests: same kinds of pieces as the Unity map, round numbers.

Rectangle of lane tiles, corners at (0, 0) .. (12, 3.3), driven counter-clockwise. On the top row (travel in -X):
four stations of staggered cones on the lane lines, then a corridor of cone pairs that leaves the lane and returns.
The stop line is on the bottom row at x = 9.
"""
import pytest

from clean_sim.teacher import route as R

TILE = 1.09
XL, XR, YB, YT = 0.0, 12.0, 0.0, 3.3
STOP_X = 9.0
SLALOM = [(10.2, (-0.25, -0.44)), (9.6, (0.22, 0.41)), (9.0, (-0.25, -0.44)), (8.4, (0.22, 0.41))]   # (x, cones relative to YT)
CORRIDOR_WIDTH = 0.9


def corridor_middle(x):
    """Middle of the cone corridor relative to YT: 0.8 m to the inside of the track over 1.2 m, a short straight, back."""
    if 4.4 <= x <= 5.6:
        return -0.8 * (5.6 - x) / 1.2
    if 3.6 <= x < 4.4:
        return -0.8
    if 2.4 <= x < 3.6:
        return -0.8 * (x - 2.4) / 1.2
    return 0.0


def make_map():
    tile = lambda name, x, z: {'name': name, 'x': x, 'z': z, 'size_x': TILE}
    tiles = [tile('Curve_Line', x, z) for x in (XL, XR) for z in (YB, YT)]
    tiles += [tile('Straight_Line', float(x), z) for x in range(1, 12) for z in (YB, YT) if not (x == 9 and z == YB)]
    tiles += [tile('StopLine', STOP_X, YB)]
    cone = lambda x, z: {'x': x, 'y': 0.1, 'z': z}
    cones = [cone(x, YT + off) for x, offs in SLALOM for off in offs]
    x = 5.6
    while x > 2.39:
        cones += [cone(x, YT + corridor_middle(x) + CORRIDOR_WIDTH / 2), cone(x, YT + corridor_middle(x) - CORRIDOR_WIDTH / 2)]
        x = round(x - 0.2, 2)
    cones += [cone(6.0, 1.0) | {'y': -5.0}]                    # a copy below the floor: must be ignored
    return {'tiles': tiles, 'cones': cones}


@pytest.fixture(scope='session')
def sim_map():
    return make_map()


@pytest.fixture(scope='session')
def route(sim_map):
    return R.build(sim_map, R.RouteSettings(), R.CarShape())
