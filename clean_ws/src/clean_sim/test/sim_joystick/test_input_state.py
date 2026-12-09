"""sim_joystick.input_state: Unity's keyboard fields into the car's /joy layout (no ROS)."""
import os

import pytest

import clean_sim.sim_joystick as package
from clean_sim.sim_joystick.input_state import NEUTRAL_AXES, NEUTRAL_BUTTONS, effective_input, parse_packet
from clean_sim.unity_link.timing import load_intervals


def packet(**changes):
    base = {'type': 'joystick', 'vehicle_id': 1, 'axes': '0 0.5 0 -1', 'buttons': '0 0 0 0 0 0 0 0 1 1',
            'active': '1', 'received_monotonic': 100.0}
    return {**base, **changes}


def test_active_input_fills_the_recorded_layout():
    state = parse_packet(packet(), 1)
    assert len(state.axes) == 8 and len(state.buttons) == 24
    assert state.axes[:4] == (0.0, 0.5, 0.0, -1.0) and state.axes[4:6] == (1.0, 1.0)   # triggers rest at +1
    assert state.buttons[8:10] == (1, 1) and sum(state.buttons) == 2                   # the dead-man pair
    assert effective_input(state, 100.05, 0.15) == (state.axes, state.buttons, 'active')


def test_neutral_when_inactive_stale_or_missing():
    assert parse_packet(packet(vehicle_id=2), 1) is None
    idle = parse_packet(packet(active='0'), 1)
    assert effective_input(idle, 100.0, 0.15) == (NEUTRAL_AXES, NEUTRAL_BUTTONS, 'inactive')
    state = parse_packet(packet(), 1)
    assert effective_input(state, 100.2, 0.15)[2] == 'stale'
    assert effective_input(None, 0.0, 0.15) == (NEUTRAL_AXES, NEUTRAL_BUTTONS, 'waiting')


def test_broken_fields_are_refused():
    for bad in (packet(axes='0 0'), packet(axes='0 0 2'), packet(buttons='0 0 0 0 0 0 0 0 1 3'),
                packet(received_monotonic=float('inf'))):
        with pytest.raises(ValueError):
            parse_packet(bad, 1)


def test_the_recorded_joy_intervals_are_those_of_the_car():
    path = os.path.join(os.path.dirname(package.__file__), 'bag_intervals_drive30s_193809.json')
    intervals = load_intervals(path, '/joy')
    assert len(intervals) / sum(intervals) == pytest.approx(46.5, abs=1.0)             # joy_node on the car
    assert max(intervals) < 0.2
