"""inputs.ScanSectors (the car's own body in the scan) and record.Recorder (what the model saw and answered); no ROS."""
import json
import os
import zipfile

import cv2
import numpy as np
import pytest

from clean_drive.drive_core.inputs import ScanSectors
from clean_drive.drive_core.model import Decision
from clean_drive.drive_core.record import Recorder


def test_no_sectors_leaves_the_scan_alone():
    scan = np.ones(2160, np.float32)
    assert ScanSectors().no_return(scan, -np.pi, 2 * np.pi / 2160) is scan
    assert ScanSectors(None).no_return(scan, -np.pi, 2 * np.pi / 2160) is scan


@pytest.mark.parametrize('rays', [2160, 1800])
def test_sectors_become_no_return_whatever_the_number_of_rays(rays):
    step = 2 * np.pi / rays
    angles = np.degrees(-np.pi + np.arange(rays) * step)
    scan = np.full(rays, 0.06, np.float32)
    out = ScanSectors([-60.0, -46.0, 45.0, 55.0]).no_return(scan, -np.pi, step)
    inside = ((angles >= -60) & (angles <= -46)) | ((angles >= 45) & (angles <= 55))
    assert np.all(np.isinf(out[inside])) and np.all(out[~inside] == np.float32(0.06))
    assert np.all(scan == np.float32(0.06))                      # the scan itself is not changed
    assert abs(inside.sum() - 24 / 360 * rays) <= 2             # 14 + 10 degrees


def test_sectors_follow_a_changed_scan_layout_and_refuse_half_a_pair():
    sectors = ScanSectors([9.8, 20.2])                           # 10, 11, ... 20 degrees / 10, 10.5, ... 20
    a = sectors.no_return(np.zeros(360, np.float32), -np.pi, np.radians(1.0))
    b = sectors.no_return(np.zeros(720, np.float32), -np.pi, np.radians(0.5))
    assert np.isinf(a).sum() == 11 and np.isinf(b).sum() == 21
    assert ScanSectors([20.0, 10.0]).sectors == [(10.0, 20.0)]
    with pytest.raises(ValueError):
        ScanSectors([1.0, 2.0, 3.0])


def test_recorder_keeps_pictures_scans_and_answers(tmp_path):
    recorder = Recorder(str(tmp_path / 'drive'), 'some_model')
    rng = np.random.default_rng(0)
    rgb = cv2.GaussianBlur(rng.integers(0, 256, (180, 320, 3), dtype=np.uint8), (0, 0), 4.0)     # smooth, as a camera picture
    ready = cv2.imencode('.jpg', np.zeros((180, 320, 3), np.uint8))[1]
    recorder.add(0.0, rgb, None, np.full(2160, 1.5, np.float32), 0.4, 0.9, Decision(0.1, 0.9, False, 0.02, 1.0, 2.0, 0.5))
    recorder.add(0.1, rgb, ready, np.full(2160, np.inf, np.float32), 0.5, 0.0, Decision(-0.2, 0.8, True, 0.95, 1.0, 2.0, 0.5))
    assert recorder.close() == 2
    folder = str(tmp_path / 'drive')
    with zipfile.ZipFile(os.path.join(folder, 'frames.zip')) as frames:
        assert frames.namelist() == ['000000.jpg', '000001.jpg']
        first = cv2.imdecode(np.frombuffer(frames.read('000000.jpg'), np.uint8), cv2.IMREAD_COLOR)
        assert first.shape == (180, 320, 3)
        assert np.abs(first[..., ::-1].astype(int) - rgb).mean() < 3           # the picture itself, through JPEG quality 90
        assert frames.read('000001.jpg') == bytes(ready)                       # a given JPEG is kept byte for byte
    with np.load(os.path.join(folder, 'samples.npz')) as samples:
        assert samples['scan'].shape == (2, 2160) and np.isinf(samples['scan'][1]).all()
        assert list(samples['stop']) == [False, True]
        assert samples['model_steering'][1] == pytest.approx(-0.2) and samples['sent_speed'][1] == 0.0
        assert samples['measured_speed'][0] == pytest.approx(0.4)
    with open(os.path.join(folder, 'meta.json')) as f:
        meta = json.load(f)
    assert meta['steps'] == 2 and meta['model'] == 'some_model' and meta['red_light_steps'] == 1


def test_recorder_saves_each_stretch_and_keeps_the_earlier_ones(tmp_path):
    folder = str(tmp_path / 'parts')
    recorder = Recorder(folder, 'm')
    rgb = np.full((180, 320, 3), 90, np.uint8)
    step = Decision(0.1, 0.5, False, 0.0, 1.0, 2.0, 0.5)
    for k in range(3):
        recorder.add(0.1 * k, rgb, None, np.ones(2160, np.float32), 0.4, 0.5, step)
    assert (recorder.saved, recorder.steps) == (0, 3) and not os.path.exists(os.path.join(folder, 'frames.zip'))
    assert recorder.save() == 3 and recorder.saved == 3
    for k in range(3, 5):
        recorder.add(0.1 * k, rgb, None, np.ones(1800, np.float32), 0.4, 0.5, step)      # another scan length
    recorder.save()
    recorder.save()                                                                       # nothing new: nothing changes
    with zipfile.ZipFile(os.path.join(folder, 'frames.zip')) as frames:
        assert frames.namelist() == [f'{k:06d}.jpg' for k in range(5)]
    with np.load(os.path.join(folder, 'samples.npz')) as samples:
        assert samples['scan'].shape == (5, 2160) and np.isinf(samples['scan'][4, 1800:]).all() and len(samples['t']) == 5
    assert recorder.close() == 5 and not os.path.exists(os.path.join(folder, 'samples.tmp.npz'))


def test_recorder_without_a_step_writes_no_samples(tmp_path):
    recorder = Recorder(str(tmp_path / 'empty'))
    assert recorder.close() == 0
    assert not os.path.exists(str(tmp_path / 'empty' / 'samples.npz'))


def test_recorder_keeps_the_yaw_rate_a_model_was_given(tmp_path):
    recorder = Recorder(str(tmp_path / 'turning'), 'm')
    rgb = np.full((180, 320, 3), 90, np.uint8)
    step = Decision(0.1, 0.5, False, 0.0, 1.0, 2.0, 0.5)
    recorder.add(0.0, rgb, None, np.ones(2160, np.float32), 0.4, 0.5, step, -0.35)
    recorder.add(0.1, rgb, None, np.ones(2160, np.float32), 0.4, 0.5, step)             # a model that takes none
    recorder.close()
    with np.load(os.path.join(str(tmp_path / 'turning'), 'samples.npz')) as samples:
        assert samples['yaw_rate'][0] == pytest.approx(-0.35) and np.isnan(samples['yaw_rate'][1])
