"""unity_vesc.command_map: duty -> throttle, servo -> steering (no ROS)."""
import pytest

from clean_sim.unity_vesc.command_map import CommandMap


def test_duty_becomes_throttle_and_is_clipped():
    m = CommandMap()
    m.set_duty(0.045, 10.0)
    assert m.throttle(10.1) == pytest.approx(0.5)
    m.set_duty(0.5, 10.2)                       # driver limit +-0.09
    assert m.throttle(10.2) == pytest.approx(1.0)
    m.set_duty(-0.09, 10.3)
    assert m.throttle(10.3) == pytest.approx(-1.0)


def test_old_duty_counts_as_zero():
    m = CommandMap()
    assert m.throttle(0.0) == 0.0               # nothing received yet
    m.set_duty(0.09, 5.0)
    assert m.applied_duty(5.9) == pytest.approx(0.09)
    assert m.applied_duty(6.1) == 0.0           # older than command_timeout_sec 1.0


def test_servo_becomes_steering_left_positive():
    m = CommandMap()
    assert m.steering() == 0.0                  # centre before any command
    m.set_servo(0.0)
    assert m.steering() == pytest.approx(1.0)   # full left
    m.set_servo(0.94)
    assert m.steering() == pytest.approx(-1.0)  # full right
    m.set_servo(0.455 - 0.455 / 2)
    assert m.steering() == pytest.approx(0.5)
    m.set_servo(0.455 + 0.485 / 2)
    assert m.steering() == pytest.approx(-0.5)
    m.set_servo(2.0)                            # driver limit 0.95, mapped to full right
    assert m.steering() == pytest.approx(-1.0)
