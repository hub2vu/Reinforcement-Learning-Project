"""model.py with interface `action` (the RLPD actor): what goes into policy.onnx and what is made of its answer.
The two sessions are stand-ins that remember what they were fed (no ONNX Runtime file needed, no ROS)."""
import math

import numpy as np
import pytest

pytest.importorskip('onnxruntime', reason='tools/install_pydeps.sh')
from clean_drive.drive_core.model import Model  # noqa: E402

SPEC = {
    'name': 'actor', 'interface': 'action', 'memory': 256, 'policy': 'policy.onnx',
    'picture': {'width': 320, 'height': 180, 'jpeg_quality': 90},
    'lidar': {'bins': 360, 'max_range_m': 15.0, 'rule': 'nearest', 'min_range_m': 0.05, 'no_return_deg': [-45.5, 45.5]},
    'action': {'steering_rad': [-math.radians(25), math.radians(25)], 'speed_mps': [0.0, 1.1], 'previous_limit': 0.999},
    'guard': {'file': 'guard.onnx', 'crop_top_ratio': 0.5, 'width': 160, 'height': 64, 'threshold': 0.7, 'stop_frames': 3,
              'policy_waits': True},
}
FRAME, RANGES = np.full((180, 320, 3), 100, np.uint8), np.full(2160, 2.0, np.float32)


class Options:
    intra_op_num_threads = 1


class Policy:
    """Answers `action` and counts up in the memory, so a test sees whether the memory was carried or emptied."""
    def __init__(self):
        self.feeds, self.action = [], np.array([[0.5, -0.2]], np.float32)

    def run(self, names, feed):
        assert names == ['action', 'h_next']
        self.feeds.append({key: np.array(value) for key, value in feed.items()})
        return self.action, feed['h_prev'] + 1.0

    def get_session_options(self):
        return Options()

    def get_providers(self):
        return ['CPUExecutionProvider']


class GuardSession:
    def __init__(self):
        self.probability = 0.0

    def run(self, names, feed):
        assert names == ['stop_probability'] and feed['fpv_top'].shape == (1, 3, 64, 160)
        return [np.array([self.probability], np.float32)]


def make(**spec):
    policy, guard = Policy(), GuardSession()
    return Model('/nowhere', dict(SPEC, **spec), policy, guard), policy, guard


def test_what_the_actor_is_fed_and_how_its_action_becomes_a_command():
    model, policy, _ = make()
    assert model.needs_yaw_rate and model.policy_waits and model.memory.shape == (1, 1, 256)
    d = model.step(FRAME, RANGES, 0.63, -0.8)
    feed = policy.feeds[0]
    assert feed['fpv'].dtype == np.uint8 and feed['fpv'].shape == (1, 3, 180, 320) and (feed['fpv'] == 100).all()
    assert feed['lidar'].shape == (1, 360) and feed['lidar'].dtype == np.float32
    # raw angle 0 is the rear of the car (bin 180), the scan begins and ends at the front (bin 0): 2 m ahead, hidden behind
    assert feed['lidar'][0, 0] == pytest.approx(2.0 / 15.0) and feed['lidar'][0, 180] == 1.0
    assert feed['current_speed'].shape == (1, 1) and feed['current_speed'][0, 0] == np.float32(0.63)   # metres per second
    assert feed['yaw_rate'].shape == (1, 1) and feed['yaw_rate'][0, 0] == np.float32(-0.8)
    assert not feed['prev_action'].any() and not feed['h_prev'].any() and feed['h_prev'].shape == (1, 1, 256)
    assert d.steering_rad == pytest.approx(0.5 * math.radians(25)) and d.speed_mps == pytest.approx(0.4 * 1.1)   # (-0.2 + 1) / 2
    assert not d.stop
    model.step(FRAME, RANGES, 0.6, 0.0)
    assert np.allclose(policy.feeds[1]['prev_action'], [[0.5, -0.2]]) and (policy.feeds[1]['h_prev'] == 1.0).all()


def test_the_previous_action_is_limited_and_a_reset_empties_it():
    model, policy, _ = make()
    policy.action = np.array([[1.0, -1.0]], np.float32)
    d = model.step(FRAME, RANGES, 0.5, 0.0)
    assert d.steering_rad == pytest.approx(math.radians(25)) and d.speed_mps == pytest.approx(0.0)
    model.step(FRAME, RANGES, 0.5, 0.0)
    assert np.allclose(policy.feeds[1]['prev_action'], [[0.999, -0.999]])                # as the training stored it
    model.reset()
    model.step(FRAME, RANGES, 0.5, 0.0)
    assert not policy.feeds[2]['prev_action'].any() and not policy.feeds[2]['h_prev'].any()


def test_at_a_red_light_the_policy_waits_and_starts_empty_afterwards():
    model, policy, guard = make()
    model.step(FRAME, RANGES, 0.5, 0.1)
    guard.probability = 0.95
    first, second = model.step(FRAME, RANGES, 0.5, 0.1), model.step(FRAME, RANGES, 0.4, 0.1)
    assert not first.stop and not second.stop and len(policy.feeds) == 3                  # two red pictures: not yet
    red = [model.step(FRAME, RANGES, 0.1, 0.0) for _ in range(4)]
    assert all(d.stop and d.speed_mps == 0.0 and d.steering_rad == 0.0 and d.policy_ms == 0.0 for d in red)
    assert len(policy.feeds) == 3                                                         # the policy was not asked
    guard.probability = 0.0
    d = model.step(FRAME, RANGES, 0.0, 0.0)
    assert not d.stop and len(policy.feeds) == 4
    assert not policy.feeds[3]['prev_action'].any() and not policy.feeds[3]['h_prev'].any()   # a new drive for the policy
    model.step(FRAME, RANGES, 0.2, 0.0)
    assert (policy.feeds[4]['h_prev'] == 1.0).all()                                       # ... which then goes on as usual


def test_without_waiting_the_policy_is_asked_at_a_red_light_too():
    spec_guard = dict(SPEC['guard'], policy_waits=False)
    model, policy, guard = make(guard=spec_guard)
    guard.probability = 0.95
    answers = [model.step(FRAME, RANGES, 0.5, 0.0) for _ in range(4)]
    assert [d.stop for d in answers] == [False, False, True, True] and len(policy.feeds) == 4
    assert answers[3].speed_mps == pytest.approx(0.44)            # the policy's own speed; decide.py sends 0 at a stop


def test_the_actor_refuses_a_step_without_yaw_rate_and_a_spec_without_ranges():
    model, _, _ = make()
    with pytest.raises(ValueError, match='yaw rate'):
        model.step(FRAME, RANGES, 0.5)
    with pytest.raises(ValueError, match='yaw rate'):
        model.step(FRAME, RANGES, 0.5, float('nan'))
    with pytest.raises(ValueError, match='action'):
        make(action={'steering_rad': [0.4, -0.4], 'speed_mps': [0.0, 1.1]})
    assert model.warm_up(times=3) > 0 and not model.previous.any() and not model.memory.any()
