"""The profile yamls as ROS reads them. ROS takes a bare y, n, yes, no, on, off for true/false (PyYAML does not for y
and n), so a text parameter with such a value must stand in quotes: with `gyro_yaw_axis: y` drive_core did not start
(2026-12-03, found by tools/drive_replay.sh)."""
import os
import re

import pytest

CONFIG = os.path.join(os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws')), 'src', 'clean_bringup', 'config')


@pytest.mark.parametrize('profile', ['car', 'sim'])
def test_the_gyro_axis_is_a_text_for_ros(profile):
    with open(os.path.join(CONFIG, f'{profile}.yaml'), encoding='utf-8') as f:
        named = [line for line in f.read().splitlines() if re.match(r'\s*gyro_yaw_axis\s*:', line)]
    assert named, f'{profile}.yaml: drive_core has no gyro_yaw_axis'
    assert all(re.match(r"\s*gyro_yaw_axis\s*:\s*'[xyz]'", line) for line in named), named
