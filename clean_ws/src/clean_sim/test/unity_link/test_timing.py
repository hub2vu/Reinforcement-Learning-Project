"""unity_link.timing: delayed calls, recorded intervals, stamps (no ROS)."""
import json
import threading
import time

import pytest

from clean_sim.unity_link.timing import DelayLine, load_intervals, stamp_ns


def test_delay_line_runs_in_time_order_after_the_delay():
    line = DelayLine('test')
    done, order = threading.Event(), []
    start = time.monotonic()
    line.at(start + 0.06, lambda: (order.append(('late', time.monotonic() - start)), done.set()))
    line.at(start + 0.02, lambda: order.append(('early', time.monotonic() - start)))
    line.at(start + 0.04, lambda: 1 / 0)                     # a failing call does not stop the line
    assert done.wait(1.0)
    line.close()
    assert [name for name, _ in order] == ['early', 'late']
    assert order[0][1] >= 0.02 and order[1][1] >= 0.06 and line.errors == 1


def test_load_intervals(tmp_path):
    path = tmp_path / 'timing.json'
    path.write_text(json.dumps({'bag': 'b', 'topics': {'/joy': {'intervals_sec': [0.02, 0.1]}}}))
    assert load_intervals(str(path), '/joy') == [0.02, 0.1]
    with pytest.raises(ValueError):
        load_intervals(str(path), '/scan')
    path.write_text(json.dumps({'topics': {'/joy': {'intervals_sec': [0.02, -1]}}}))
    with pytest.raises(ValueError):
        load_intervals(str(path), '/joy')


def test_stamp_follows_the_capture_time_and_never_goes_back():
    now_ns = 5_000_000_000
    first = stamp_ns(now_ns, time.monotonic() - 0.050)
    assert abs((now_ns - first) - 50_000_000) < 2_000_000    # 50 ms before "now"
    assert stamp_ns(now_ns, time.monotonic() - 0.200, first) == first + 1000
