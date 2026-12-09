"""sim_lidar.scan_layout: Unity's samples into the layout recorded from the car's LiDAR (no ROS)."""
import base64
import gzip
import math

import numpy as np
import pytest

from clean_sim.sim_lidar.scan_layout import RECORDED_SAMPLES, ScanResampler, UnityLayout, decode_array


def unity_array(values):
    return base64.b64encode(gzip.compress('\n'.join(values).encode())).decode()


def raw_index(angle_deg, samples=RECORDED_SAMPLES):
    """Index of a raw scan angle in the recorded -pi..pi grid."""
    return int(round((angle_deg + 180.0) / (360.0 / (samples - 1))))


def test_decode_unity_array_handles_inf():
    values = decode_array(unity_array(['1.5', '2.25', 'inf', 'Infinity', '0.1']))
    assert values.dtype == np.float32 and list(values[:2]) == [1.5, 2.25]
    assert math.isinf(values[2]) and math.isinf(values[3])
    with pytest.raises(ValueError):
        decode_array(unity_array(['nan']))
    with pytest.raises(ValueError):
        decode_array('')


def test_real_car_layout_full_circle_as_real_car_json_sets_it():
    layout = UnityLayout.parse('-180 180 0.1666667')
    assert layout.nominal_samples == 2161
    resampler = ScanResampler(layout, 2161)
    assert resampler.covered_fraction == 1.0
    assert resampler.blind_fraction == pytest.approx(91.0 / 360.0, abs=0.01)
    unity = np.arange(2161, dtype=np.float32) * 0.001 + 1.0          # sample j -> vehicle angle -180 + j/6 deg
    ranges, intensities = resampler.resample(unity)
    assert len(ranges) == RECORDED_SAMPLES
    assert ranges[raw_index(180)] == pytest.approx(1.0 + 1.080, abs=2e-3)    # front = vehicle 0 = sample 1080
    assert ranges[raw_index(-90)] == pytest.approx(1.0 + 1.620, abs=2e-3)    # left = vehicle +90 = sample 1620
    assert ranges[raw_index(90)] == pytest.approx(1.0 + 0.540, abs=2e-3)     # right = vehicle -90 = sample 540
    assert math.isinf(ranges[raw_index(0)]) and math.isinf(ranges[raw_index(45)])      # behind the mount
    assert not math.isinf(ranges[raw_index(46)])
    assert intensities[raw_index(180)] == 47.0 and intensities[raw_index(0)] == 0.0


def test_scene_layout_front_half():
    layout = UnityLayout.parse('-90 90 0.25')
    assert layout.nominal_samples == 721 and layout.step_deg == 0.25
    resampler = ScanResampler(layout, 721)
    unity = np.arange(721, dtype=np.float32) * 0.01 + 1.0            # sample j -> 1 + 0.01 j
    ranges, intensities = resampler.resample(unity)
    assert resampler.angle_increment == pytest.approx(2 * math.pi / 2159)
    assert ranges[0] == pytest.approx(4.60, abs=1e-5) and ranges[-1] == pytest.approx(4.60, abs=1e-5)   # front
    assert ranges[raw_index(-90)] == pytest.approx(8.20, abs=1e-5)   # left = Unity sample 720
    assert ranges[raw_index(90)] == pytest.approx(1.0, abs=1e-5)     # right = sample 0
    assert math.isinf(ranges[raw_index(0)]) and math.isinf(ranges[raw_index(45)])      # rear: blind on the car
    assert math.isinf(ranges[raw_index(60)]) and math.isinf(ranges[raw_index(-60)])    # not covered by this layout
    assert intensities[0] == 47.0 and intensities[raw_index(0)] == 0.0


def test_range_limits_and_intensities():
    resampler = ScanResampler(UnityLayout(-90, 90, 0.25), 721)
    unity = np.full(721, 5.0, dtype=np.float32)
    unity[360] = np.inf          # no return straight ahead
    unity[361] = 41.0            # beyond the real sensor's maximum
    unity[362] = 0.04            # below range_min
    ranges, intensities = resampler.resample(unity, np.full(721, 12.0, dtype=np.float32))
    for index in (0, 1, 2, 3, 2159):
        assert math.isinf(ranges[index]), index
    assert ranges[4] == 5.0 and intensities[4] == 12.0 and intensities[0] == 0.0
    with pytest.raises(ValueError):
        resampler.resample(unity[:-1])


def test_full_circle_layout_wraps():
    layout = UnityLayout(-180, 180, 1.0)
    resampler = ScanResampler(layout, 361, blind_half_deg=0.0)
    assert resampler.covered_fraction == 1.0
    unity = np.arange(361, dtype=np.float32)                         # sample j -> vehicle angle j - 180
    ranges, _ = resampler.resample(unity + 1.0, range_max=1000.0)
    assert round(float(ranges[raw_index(0)])) in (1, 361)            # rear: sample 0 or 360
    assert ranges[raw_index(180)] == pytest.approx(181.0, abs=1e-4)  # front
    assert ranges[raw_index(-90)] == pytest.approx(271.0, abs=1e-4)  # left
    assert ranges[raw_index(90)] == pytest.approx(91.0, abs=1e-4)    # right
    blind = ScanResampler(layout, 361)                               # the mount's blind sector on top
    ranges, _ = blind.resample(unity + 1.0, range_max=1000.0)
    assert math.isinf(ranges[raw_index(45)]) and math.isinf(ranges[raw_index(-45)])
    assert not (math.isinf(ranges[raw_index(46)]) or math.isinf(ranges[raw_index(-46)]))


def test_default_layout_and_positive_minimum():
    layout = UnityLayout(0, 359, 1.0)                                # LIDAR.cs defaults: sample j = +j deg
    resampler = ScanResampler(layout, 360, blind_half_deg=0.0)
    unity = np.arange(360, dtype=np.float32) + 1.0
    ranges, _ = resampler.resample(unity, range_max=1000.0)
    assert ranges[raw_index(90)] == pytest.approx(271.0, abs=1e-4)   # right = -90 deg = j 270
    assert ranges[raw_index(-90)] == pytest.approx(91.0, abs=1e-4)   # left = +90 = j 90
    assert ranges[raw_index(180)] == pytest.approx(1.0, abs=1e-4)    # front = j 0
    layout = UnityLayout(45, 135, 1.0)                               # Min > 0: clockwise, sample j = 45 - j deg
    assert layout.step_deg == -1.0
    resampler = ScanResampler(layout, 91, blind_half_deg=0.0)
    ranges, _ = resampler.resample(np.arange(91, dtype=np.float32) + 1.0, range_max=1000.0)
    assert ranges[raw_index(-135)] == pytest.approx(1.0, abs=1e-4)   # vehicle +45 = j 0
    assert ranges[raw_index(180)] == pytest.approx(46.0, abs=1e-4)   # front = j 45
    assert math.isinf(ranges[raw_index(-90)])                        # vehicle +90 not covered
