"""vesc_math: 1112 speed controller and servo map (no ROS)."""
import math

import pytest

from clean_drivers.vesc_bridge.vesc_math import ServoMap, SpeedController, SpeedGains

DT = 0.02  # vesc_bridge 50 Hz


def run(ctrl, v_ref, v_meas, t, n):
    duties = []
    for _ in range(n):
        t += DT
        duties.append(ctrl.step(v_ref, v_meas, t, DT))
    return duties, t


def sim_vesc_plant(duty):
    """sim_vesc no-load speed (sim_sensors.yaml erpm_per_duty 60000): linear, no friction offset."""
    return duty * 60000.0 / 4614.0


def calibrated_plant(duty):
    """A car whose duty -> speed is exactly the 1112 feed-forward (what the team calibration assumes)."""
    if duty <= 0.05:
        return 0.08 * max(duty, 0.0) / 0.05
    return 0.08 + (duty - 0.05) / 0.025


def simulate(ctrl, v_ref, seconds, plant, tau=0.35):
    """First-order speed response dv/dt = (plant(duty) - v) / tau (sim_vesc motor_tau_sec 0.35)."""
    v, t, duties, speeds = 0.0, 0.0, [], []
    for _ in range(int(round(seconds / DT))):
        t += DT
        duty = ctrl.step(v_ref, v, t, DT)
        v += (plant(duty) - v) / tau * DT
        duties.append(duty)
        speeds.append(v)
    return duties, speeds


def window(speeds, t0, t1):
    part = speeds[int(t0 / DT):int(t1 / DT)]
    mean = sum(part) / len(part)
    return mean, (sum((x - mean) ** 2 for x in part) / len(part)) ** 0.5


def test_feedforward_team_values():
    c = SpeedController(SpeedGains())
    assert c.feedforward(0.0) == 0.0
    assert c.feedforward(0.04) == pytest.approx(0.025)
    assert c.feedforward(0.08) == pytest.approx(0.05)
    assert c.feedforward(1.0) == pytest.approx(0.05 + 0.025 * 0.92)
    assert c.speed_from_erpm(4614.0) == pytest.approx(1.0)


def test_stop_reference_gives_zero_at_once():
    c = SpeedController(SpeedGains())
    c.duty, c.integral, c.phase = 0.08, 0.01, 'TRACK'
    assert c.step(0.0, 0.5, 1.0, DT) == 0.0
    assert (c.integral, c.phase) == (0.0, 'STOP')
    assert c.step(-1.0, 0.5, 1.02, DT) == 0.0          # forward only
    assert c.step(math.nan, 0.5, 1.04, DT) == 0.0


def test_breakaway_ramps_at_rise_rate_and_caps():
    c = SpeedController(SpeedGains())
    duties, _ = run(c, 0.5, 0.0, 0.0, 25)                 # 0.5 s standing with fresh feedback
    assert c.phase == 'BREAKAWAY'
    steps = [b - a for a, b in zip([0.0] + duties, duties)]
    assert max(steps) <= 0.2 * DT + 1e-12                 # duty_rise_per_sec 0.2
    assert max(duties) == pytest.approx(0.06)             # breakaway_duty cap


def test_breakaway_hands_over_to_pi_when_moving():
    c = SpeedController(SpeedGains())
    run(c, 0.5, 0.0, 0.0, 10)
    c.step(0.5, 0.1, 0.22, DT)                            # moving above breakaway_release_mps 0.08
    assert c.phase == 'TRACK'


def test_launch_fail_latches_until_stop_reference():
    c = SpeedController(SpeedGains())
    duties, t = run(c, 0.5, 0.0, 0.0, 30)                 # 0.6 s > breakaway_max_sec 0.55, no motion
    assert c.phase == 'LAUNCH_FAIL' and duties[-1] == 0.0
    duties, t = run(c, 0.5, 0.0, t, 10)
    assert set(duties) == {0.0}
    c.step(0.0, 0.0, t + DT, DT)
    assert c.phase == 'STOP'
    run(c, 0.5, 0.0, t + DT, 2)
    assert c.phase == 'BREAKAWAY'                         # a new start may launch again


def test_no_feedback_uses_feedforward_only():
    c = SpeedController(SpeedGains())
    duties, _ = run(c, 0.5, None, 0.0, 100)               # 2 s, ramps up to ff(0.5)
    assert c.phase == 'FF_ONLY'
    assert duties[-1] == pytest.approx(c.feedforward(0.5))
    assert c.integral == 0.0


def test_duty_limit_and_never_negative():
    c = SpeedController(SpeedGains())
    duties, t = run(c, 5.0, 0.1, 0.0, 500)                # unreachable reference, car crawling
    assert max(duties) <= 0.09 + 1e-12
    duties, t = run(c, 0.3, 1.0, t, 20)                   # 0.7 m/s too fast
    assert min(duties) == 0.0 and c.phase == 'COAST'


@pytest.mark.parametrize('v_ref', [0.15, 0.3, 0.6, 1.0])
def test_closed_loop_tracks_on_a_calibrated_car(v_ref):
    c = SpeedController(SpeedGains())
    duties, speeds = simulate(c, v_ref, 6.0, calibrated_plant)
    assert 0.0 <= min(duties) and max(duties) <= 0.09 + 1e-12
    mean, std = window(speeds, 3.0, 6.0)
    assert abs(mean - v_ref) < 0.02 and std < 0.005
    assert max(speeds) < v_ref + 0.05


# sim_vesc has no friction offset, so the 1112 feed-forward (0.05 duty at 0.08 m/s) is too high for it at low
# speed and the integral (limit 0.02) cannot take it all back: the sim settles ABOVE the reference.
# Characterised 2026-11-25 (30 s): 0.15 -> 0.214, 0.30 -> 0.339, 0.60 -> 0.606, 1.00 -> 1.000 m/s.
@pytest.mark.parametrize('v_ref,offset_max', [(0.15, 0.08), (0.3, 0.05), (0.6, 0.02), (1.0, 0.01)])
def test_closed_loop_on_sim_vesc_plant_is_stable_with_known_offset(v_ref, offset_max):
    c = SpeedController(SpeedGains())
    duties, speeds = simulate(c, v_ref, 30.0, sim_vesc_plant)
    assert 0.0 <= min(duties) and max(duties) <= 0.09 + 1e-12
    mean, std = window(speeds, 25.0, 30.0)
    assert std < 0.005                                    # no limit cycle
    assert -0.01 <= mean - v_ref <= offset_max
    assert max(speeds) < v_ref + 0.13                     # bounded overshoot (overspeed coast at +0.12)


def test_gains_validation():
    with pytest.raises(ValueError):
        SpeedGains(duty_limit=0.0).validate()
    with pytest.raises(ValueError):
        SpeedGains(breakaway_duty=0.2).validate()
    with pytest.raises(ValueError):
        SpeedGains(duty_limit=0.9).validate()


def test_servo_map_team_calibration():
    m = ServoMap(max_steer_rad=math.radians(28.615)).validate()
    assert m.servo(0.0) == pytest.approx(0.455)
    assert m.servo(math.radians(28.615)) == pytest.approx(0.0)       # full left
    assert m.servo(-math.radians(28.615)) == pytest.approx(0.94)     # full right
    assert m.servo(1.0) == pytest.approx(0.0)                        # clamped
    assert m.servo(-1.0) == pytest.approx(0.94)
    assert m.servo(math.nan) == pytest.approx(0.455)
    for deg in (-28.0, -10.0, -1.0, 0.0, 1.0, 10.0, 28.0):
        assert m.steer(m.servo(math.radians(deg))) == pytest.approx(math.radians(deg))


def test_servo_map_matches_sim_vesc_inverse():
    """sim_vesc: s = (0.455 - servo)/0.455 left, (0.455 - servo)/0.485 right, +-1 = +-30 deg."""
    m = ServoMap(max_steer_rad=math.radians(30.0))
    for deg in (-30.0, -12.5, 0.0, 7.0, 30.0):
        servo = m.servo(math.radians(deg))
        s = (0.455 - servo) / (0.455 if servo <= 0.455 else 0.485)
        assert s * 30.0 == pytest.approx(deg)
