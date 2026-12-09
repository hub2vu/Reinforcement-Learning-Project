"""teacher.pushes: the car is sent a little beside the line now and then (no ROS)."""
from clean_sim.teacher.pushes import Pushes, PushSettings
from clean_sim.teacher.route import CONES, LANE, SHARP_TURN


def run(settings, zone=LANE, speed=0.6, seconds=120.0):
    pushes = Pushes(settings)
    return [pushes.sideways(i * 0.1, zone, speed) for i in range(int(seconds * 10))]


def test_off_by_default():
    assert not any(run(PushSettings()))


def test_pushes_are_bounded_go_both_ways_and_leave_quiet_time():
    out = run(PushSettings(peak_cm=12.0, seed=3))
    assert max(out) > 0.06 and min(out) < -0.06
    assert max(abs(v) for v in out) <= 0.12
    pushed = sum(1 for v in out if v != 0.0) / len(out)
    assert 0.25 < pushed < 0.65
    longest = run_length = 0
    for v in out:
        run_length = run_length + 1 if v != 0.0 else 0
        longest = max(longest, run_length)
    assert longest <= 40                                          # one push lasts at most 4 s
    steps = [abs(b - a) for a, b in zip(out, out[1:])]
    assert max(steps) < 0.02                                      # out and back smoothly, no jump


def test_same_seed_same_pushes():
    assert run(PushSettings(peak_cm=12.0, seed=5)) == run(PushSettings(peak_cm=12.0, seed=5))
    assert run(PushSettings(peak_cm=12.0, seed=5)) != run(PushSettings(peak_cm=12.0, seed=6))


def test_never_between_cones_or_while_standing_and_smaller_in_corners():
    assert not any(run(PushSettings(peak_cm=12.0, seed=1), zone=CONES))
    assert not any(run(PushSettings(peak_cm=12.0, seed=1), speed=0.1))
    assert 0.02 < max(abs(v) for v in run(PushSettings(peak_cm=12.0, seed=1), zone=SHARP_TURN)) <= 0.048 + 1e-9


def test_a_running_push_ends_at_the_cones_and_shrinks_in_a_corner():
    pushes = Pushes(PushSettings(peak_cm=12.0, seed=2))
    t = 0.0
    while abs(pushes.sideways(t, LANE, 0.6)) < 0.05:
        t += 0.1
    assert abs(pushes.sideways(t + 0.1, SHARP_TURN, 0.6)) <= 0.048 + 1e-9
    assert pushes.sideways(t + 0.2, CONES, 0.6) == 0.0
