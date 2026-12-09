"""decide.py: the mode and the command of one tick, with a model that only records what it is asked (no ROS)."""
import numpy as np

from clean_drive.drive_core.decide import DRIVE, FAULT, HOLD, RED_STOP, STALE, WAIT_INPUTS, Driver, Inputs
from clean_drive.drive_core.model import Decision

FRAME, RANGES = np.zeros((360, 640, 3), np.uint8), np.ones(2160, np.float32)


class FakeModel:
    def __init__(self):
        self.resets, self.steps = 0, 0
        self.answer = Decision(0.2, 0.9, False, 0.01, 0.1, 1.0, 0.2)

    def reset(self):
        self.resets += 1

    def step(self, frame, ranges, speed):
        self.steps += 1
        return self.answer


def fresh(now, **changes):
    values = dict(now=now, frame=FRAME, frame_t=now - 0.03, ranges=RANGES, ranges_t=now - 0.02, speed_mps=0.5, speed_t=now - 0.01,
                  bridge_state='RUNNING', bridge_t=now - 0.05)
    values.update(changes)
    return Inputs(**values)


def test_waits_until_everything_has_arrived_once():
    model = FakeModel()
    driver = Driver(model)
    c = driver.tick(Inputs(now=1.0))
    assert (c.mode, c.speed_mps, c.steering_rad) == (WAIT_INPUTS, 0.0, 0.0) and 'picture' in c.reason
    c = driver.tick(fresh(1.1, speed_mps=None, speed_t=None))
    assert c.mode == WAIT_INPUTS and c.reason == 'no speed yet'
    c = driver.tick(fresh(1.2, bridge_state='', bridge_t=None))
    assert c.mode == WAIT_INPUTS and 'vesc_bridge' in c.reason
    assert model.steps == 0


def test_drives_with_the_models_answer_and_empty_memory_at_the_start():
    model = FakeModel()
    driver = Driver(model)
    c = driver.tick(fresh(1.0))
    assert (c.mode, c.steering_rad, c.speed_mps) == (DRIVE, 0.2, 0.9) and c.decision is model.answer
    driver.tick(fresh(1.1))
    assert (model.resets, model.steps, driver.model_steps) == (1, 2, 2)


def test_operator_holds_the_car_and_the_memory_starts_empty_again():
    model = FakeModel()
    driver = Driver(model)
    driver.tick(fresh(1.0))
    for state in ('DEADMAN', 'ESTOP'):
        c = driver.tick(fresh(1.1, bridge_state=state))
        assert (c.mode, c.speed_mps, c.steering_rad) == (HOLD, 0.0, 0.0) and state in c.reason
    assert model.steps == 1
    driver.tick(fresh(1.3))
    assert (model.resets, model.steps) == (2, 2)


def test_a_late_command_seen_by_the_bridge_does_not_hold_the_car():
    model = FakeModel()
    driver = Driver(model)
    assert driver.tick(fresh(1.0, bridge_state='CMD_TIMEOUT')).mode == DRIVE
    assert model.resets == 1


def test_old_inputs_stop_the_car_but_keep_wheels_and_memory():
    model = FakeModel()
    driver = Driver(model, stale_s=0.5)
    driver.tick(fresh(1.0))
    c = driver.tick(fresh(2.0, frame_t=1.4))
    assert (c.mode, c.speed_mps, c.steering_rad) == (STALE, 0.0, 0.2) and 'picture 0.60 s old' in c.reason
    c = driver.tick(fresh(2.1, ranges_t=1.0, speed_t=1.0))
    assert c.mode == STALE and 'scan' in c.reason and 'speed' in c.reason
    assert (model.steps, driver.stale_ticks) == (1, 2)
    assert driver.tick(fresh(2.2)).mode == DRIVE
    assert model.resets == 1


def test_red_light_keeps_steering_and_sends_speed_zero():
    model = FakeModel()
    model.answer = Decision(-0.1, 0.8, True, 0.97, 0.1, 1.0, 0.2)
    c = Driver(model).tick(fresh(1.0))
    assert (c.mode, c.speed_mps, c.steering_rad) == (RED_STOP, 0.0, -0.1)


def test_a_number_that_is_none_is_a_fault():
    model = FakeModel()
    model.answer = Decision(float('nan'), 0.8, False, 0.0, 0.1, 1.0, 0.2)
    driver = Driver(model)
    c = driver.tick(fresh(1.0))
    assert (c.mode, c.speed_mps, c.steering_rad) == (FAULT, 0.0, 0.0)
    model.answer = Decision(0.0, 0.5, False, 0.0, 0.1, 1.0, 0.2)
    assert driver.tick(fresh(1.1)).mode == DRIVE and model.resets == 2


def test_camera_error_is_a_fault():
    c = Driver(FakeModel()).tick(fresh(1.0, camera_error='bgr: X_LINK_ERROR'))
    assert c.mode == FAULT and 'X_LINK_ERROR' in c.reason and c.speed_mps == 0.0


def test_without_following_the_bridge_its_state_does_not_matter():
    model = FakeModel()
    driver = Driver(model, follow_bridge=False)
    assert driver.tick(fresh(1.0, bridge_state='', bridge_t=None)).mode == DRIVE
    assert driver.tick(fresh(1.1, bridge_state='DEADMAN')).mode == DRIVE


def test_bridge_state_that_is_too_old_counts_as_missing():
    c = Driver(FakeModel(), bridge_stale_s=1.0).tick(fresh(5.0, bridge_t=3.5))
    assert c.mode == WAIT_INPUTS and 'vesc_bridge' in c.reason


class TurningModel(FakeModel):
    """A model that takes the yaw rate (interface `action`): it remembers what it was given."""
    needs_yaw_rate = True

    def step(self, frame, ranges, speed, yaw_rate):
        self.yaw_rate = yaw_rate
        return super().step(frame, ranges, speed)


def test_a_model_that_takes_the_yaw_rate_waits_for_it_and_gets_it():
    model = TurningModel()
    driver = Driver(model)
    c = driver.tick(fresh(1.0))
    assert c.mode == WAIT_INPUTS and c.reason == 'no yaw rate yet' and model.steps == 0
    c = driver.tick(fresh(1.1, yaw_rate=-0.4, yaw_rate_t=1.08))
    assert c.mode == DRIVE and model.yaw_rate == -0.4
    c = driver.tick(fresh(2.0, yaw_rate=0.2, yaw_rate_t=1.3))
    assert (c.mode, c.speed_mps) == (STALE, 0.0) and 'yaw rate 0.70 s old' in c.reason and model.steps == 1


def test_a_model_without_yaw_rate_is_not_given_one_and_does_not_wait_for_it():
    model = FakeModel()                                           # its step takes three inputs
    assert Driver(model).tick(fresh(1.0, yaw_rate=0.3, yaw_rate_t=0.9)).mode == DRIVE and model.steps == 1
