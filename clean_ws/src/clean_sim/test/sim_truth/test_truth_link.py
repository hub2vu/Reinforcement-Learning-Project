"""sim_truth.truth_link: Unity's text lines -> numbers in the map frame (no ROS)."""
import math
import socket

import pytest

from clean_sim.sim_truth.truth_link import TruthLink, no_vehicles, parse_line

LINE = (b'{"t":12.340,"x":-6.0,"z":-5.5,"rx":-6.159,"rz":-5.5,"fx":0.0,"fz":1.0,"vx":0.0,"vz":0.8,'
        b'"wy":0.5,"steer_deg":-10.0,"collisions":2,"red":1,"cars":[[-12.0,-5.4,1.0,0.0,1],[1.0,2.0,0.0,1.0,0],null]}')


def test_line_becomes_map_frame_values():
    t = parse_line(LINE)
    assert (t.x, t.y) == (pytest.approx(-6.159), pytest.approx(-5.5))    # rear axle, Unity (x, z) -> (X, Y)
    assert t.yaw == pytest.approx(math.pi / 2)                           # looking along Unity +z
    assert t.speed == pytest.approx(0.8)
    assert t.yaw_rate == pytest.approx(-0.5)                             # Unity +y rotation is a right turn
    assert t.steering_deg == pytest.approx(10.0)                         # Unity's angle is positive to the right
    assert t.collisions == 2 and t.red_light is True
    assert t.cars == [(pytest.approx(-12.0), pytest.approx(-5.4), pytest.approx(0.0))]   # only the car that is on


def test_damaged_line_is_dropped():
    assert parse_line(b'{"t":1.0,"x":') is None
    assert parse_line(b'') is None


def test_a_car_without_a_way_to_drive_is_no_vehicle(tmp_path):
    map_file = tmp_path / 'sim_map.json'
    map_file.write_text('{"cars": [{"x": -9.8, "z": -30.1, "waypoints": []}, {"x": 1.0, "z": 2.0, "waypoints": [[0, 0], [1, 0]]}]}')
    assert no_vehicles(str(map_file)) == [(-9.8, -30.1)]
    assert no_vehicles(str(tmp_path / 'no_such_file.json')) == []


def test_lines_arrive_through_the_port():
    link = TruthLink(0)                                    # any free port
    port = link.unity.server.getsockname()[1]
    assert link.poll() == []
    unity = socket.create_connection(('127.0.0.1', port))
    unity.sendall(LINE + b'\n' + LINE[:40])                # one whole line and the beginning of the next
    samples = []
    for _ in range(200):
        samples += link.poll()
        if samples:
            break
    assert len(samples) == 1 and samples[0].sim_time == pytest.approx(12.34)
    unity.sendall(LINE[40:] + b'\n')
    for _ in range(200):
        samples += link.poll()
        if len(samples) == 2:
            break
    assert len(samples) == 2 and link.damaged == 0
    unity.close()
    link.close()
