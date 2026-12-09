"""timing.py, and model.py on the recorded check of an exported model (skipped where no model or no ONNX Runtime is)."""
import math
import os

import numpy as np
import pytest

from clean_drive.drive_core.model import Decision
from clean_drive.drive_core.timing import Timing

MODELS = os.path.join(os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws')), 'models')


def test_timing_counts_late_commands_and_starts_each_window_again():
    timing = Timing(0.1)
    d = Decision(0.0, 0.5, False, 0.0, 1.0, 3.0, 0.5)
    for sent, tick_ms in ((0.0, 4.0), (0.1, 5.0), (0.2, 6.0), (0.36, 30.0), (0.46, 5.0)):
        timing.sent(sent, tick_ms, d)
    assert (timing.ticks, timing.late_ticks) == (5, 1)                       # 160 ms > 1.5 periods
    window = timing.window()
    assert window['tick_ms_median'] == 5.0 and window['tick_ms_max'] == 30.0
    assert window['period_ms_max'] == pytest.approx(160.0) and window['policy_ms'] == 3.0
    timing.sent(0.56, 4.0)                                                   # a tick without the model
    window = timing.window()
    assert window['tick_ms_max'] == 4.0 and math.isnan(window['policy_ms']) and timing.ticks == 6
    assert math.isnan(timing.window()['tick_ms_median'])


def exported():
    if not os.path.isdir(MODELS):
        return []
    return sorted(d for d in os.listdir(MODELS) if os.path.isfile(os.path.join(MODELS, d, 'check.npz')))


@pytest.mark.parametrize('name', exported() or [None])
def test_model_gives_the_recorded_answers_and_starts_again_after_reset(name):
    if name is None:
        pytest.skip('no exported model under models/ (tools/model_export)')
    pytest.importorskip('onnxruntime', reason='tools/install_pydeps.sh')
    from clean_drive.drive_core import model as models
    model = models.load(os.path.join(MODELS, name))
    with np.load(os.path.join(MODELS, name, 'check.npz')) as check:
        frames, ranges, speeds = check['frame_bgr'], check['ranges_m'], check['speed_mps']
        steering, speed, stop = check['steering_rad'], check['speed_out_mps'], check['stop']
        turning = check['yaw_rate_radps'] if 'yaw_rate_radps' in check.files else None
    assert model.needs_yaw_rate == (turning is not None)             # a model that takes the yaw rate has it in its check

    def run(count):
        model.reset()
        if turning is None:
            return [model.step(frames[i], ranges[i], float(speeds[i])) for i in range(count)]
        return [model.step(frames[i], ranges[i], float(speeds[i]), float(turning[i])) for i in range(count)]

    got = run(len(frames))
    assert np.abs(np.array([d.steering_rad for d in got]) - steering).max() < math.radians(0.05)
    assert np.abs(np.array([d.speed_mps for d in got]) - speed).max() < 0.005
    assert [d.stop for d in got] == list(stop) and stop.any() and not stop.all()      # the check runs into a red light
    again = run(5)
    assert [d.steering_rad for d in again] == [d.steering_rad for d in got[:5]]        # reset really empties the memory
    size = int(model.spec['memory'])                                                    # 128 for the first models, 256 for the RLPD actor
    assert model.warm_up() > 0 and np.array_equal(model.memory, np.zeros((1, 1, size), np.float32)) and model.guard.streak == 0
    assert np.array_equal(model.previous, np.zeros((1, 2), np.float32))
