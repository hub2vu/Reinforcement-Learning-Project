"""DepthAISource with gyro_hz: the calls it makes to depthai for the IMU, and the mean it keeps of each message.
depthai itself is a stand-in here (the PC has no OAK): this checks this file's own steps, not the device."""
import sys
import threading
import types

import pytest

from clean_drivers.camera.frame_source import DepthAISource


class Loose:
    """Takes any attribute and any call, and notes the calls as (path, arguments)."""
    def __init__(self, calls, path):
        self.__dict__.update(_calls=calls, _path=path)

    def __getattr__(self, name):
        return Loose(self._calls, f'{self._path}.{name}')

    def __call__(self, *args, **kwargs):
        self._calls.append((self._path, args))
        return Loose(self._calls, self._path + '()')


class Queue:
    def __init__(self, messages):
        self.messages, self.closed = list(messages), threading.Event()

    def get(self):
        if self.messages:
            return self.messages.pop(0)
        self.closed.wait()
        raise RuntimeError('device closed')


def sample(x, y, z):
    return types.SimpleNamespace(gyroscope=types.SimpleNamespace(x=x, y=y, z=z))


@pytest.fixture
def depthai(monkeypatch):
    calls, queues = [], {}
    module = Loose(calls, 'dai')
    module.__dict__['__version__'] = '2.33.0.0'

    class Device:
        def __init__(self, pipeline, *more):
            calls.append(('Device', more))

        def getUsbSpeed(self):
            return types.SimpleNamespace(name='SUPER')

        def getMxId(self):
            return 'FAKE'

        def getConnectedIMU(self):
            return 'BMI270'

        def getOutputQueue(self, name, maxSize, blocking):
            calls.append(('queue', (name, maxSize, blocking)))
            messages = [types.SimpleNamespace(packets=[sample(0.1, -0.2, 0.0), sample(0.3, -0.4, 0.0)]),
                        types.SimpleNamespace(packets=[]),
                        types.SimpleNamespace(packets=[sample(1.0, 2.0, 3.0)] * 5)] if name == 'gyro' else []
            queues[name] = Queue(messages)
            return queues[name]

        def close(self):
            for queue in queues.values():
                queue.closed.set()

    module.__dict__['Device'] = Device
    monkeypatch.setitem(sys.modules, 'depthai', module)
    return calls, queues


def test_gyro_is_asked_of_the_device_in_groups_and_the_newest_group_is_averaged(depthai):
    calls, queues = depthai
    source = DepthAISource(gyro_hz=100.0, orientation='ROTATE_180_DEG').start()
    try:
        made = dict((path, args) for path, args in calls)
        assert made['dai.Pipeline().create().enableIMUSensor'][1] == 100
        assert made['dai.Pipeline().create().setBatchReportThreshold'] == (5,)             # 20 messages a second
        assert ('queue', ('gyro', 2, False)) in calls and ('queue', ('bgr', 1, False)) in calls
        assert 'gyro of IMU BMI270 @ 100 Hz' in source.info
        for _ in range(200):
            if source.gyro_samples == 7:
                break
            threading.Event().wait(0.01)
        x, y, z, arrival = source.gyro()
        assert (x, y, z) == pytest.approx((1.0, 2.0, 3.0)) and arrival > 0 and source.gyro_samples == 7   # the empty message changed nothing
    finally:
        source.close()
    assert source.error is None


def test_without_gyro_hz_the_imu_is_not_touched(depthai):
    calls, _ = depthai
    source = DepthAISource(orientation='ROTATE_180_DEG').start()
    try:
        assert not any('IMU' in path or 'Batch' in path for path, _ in calls) and ('queue', ('bgr', 1, False)) in calls
        assert not any(name == 'gyro' for path, args in calls if path == 'queue' for name in args[:1])
        assert source.gyro() is None and 'gyro' not in source.info
    finally:
        source.close()
    with pytest.raises(ValueError):
        DepthAISource(gyro_hz=-1.0)
