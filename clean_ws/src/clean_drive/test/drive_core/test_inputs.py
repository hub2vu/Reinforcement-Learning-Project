"""inputs.py: sensor values -> model arrays, against the formulas of the two trainings written out the slow way (no ROS)."""
import cv2
import numpy as np
import pytest

from clean_drive.drive_core.inputs import Lidar, Picture, speed

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def test_picture_of_model_size_is_only_turned_to_rgb():
    rng = np.random.default_rng(0)
    bgr = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
    rgb = Picture(320, 180, (0, 0, 0), (1, 1, 1)).rgb(bgr)
    assert rgb.shape == (180, 320, 3) and np.array_equal(rgb, bgr[..., ::-1])


def test_camera_frame_is_averaged_down():
    rng = np.random.default_rng(1)
    bgr = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
    rgb = Picture(320, 180, (0, 0, 0), (1, 1, 1)).rgb(bgr)
    boxes = bgr.reshape(180, 2, 320, 2, 3).astype(np.float64).mean(axis=(1, 3))       # every pixel = its 2x2 block
    assert np.abs(rgb[..., ::-1].astype(np.float64) - boxes).max() <= 0.5 + 1e-9


@pytest.mark.parametrize('mean, std', [((0, 0, 0), (1, 1, 1)), (MEAN, STD)])
def test_tensor_is_pixel_over_255_minus_mean_over_std(mean, std):
    rng = np.random.default_rng(2)
    rgb = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
    tensor = Picture(320, 180, mean, std).tensor(rgb)
    want = ((rgb.astype(np.float64) / 255.0 - np.array(mean)) / np.array(std)).transpose(2, 0, 1)[None]
    assert tensor.shape == (1, 3, 180, 320) and tensor.dtype == np.float32
    assert np.abs(tensor - want).max() < 1e-5


def test_picture_refuses_what_is_no_picture():
    picture = Picture(320, 180, (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError):
        picture.rgb(np.zeros((180, 320), np.uint8))
    with pytest.raises(ValueError):
        picture.rgb(np.zeros((180, 320, 3), np.float32))


def scan_with_everything(rays):
    rng = np.random.default_rng(3)
    scan = rng.uniform(0.05, 60.0, rays).astype(np.float32)
    scan[::7] = np.inf            # no return
    scan[5::31] = np.nan
    scan[11::97] = -np.inf
    scan[3::113] = -1.0
    return scan


@pytest.mark.parametrize('rays', [2160, 1800, 360])
def test_lidar_nearest_as_the_legacy_training(rays):
    scan = scan_with_everything(rays)
    limit = 40.0
    want = np.empty(360, np.float64)
    for b in range(360):
        best = np.inf
        for value in scan[b * rays // 360:(b + 1) * rays // 360]:
            value = float(value)
            value = limit if (np.isnan(value) or value == np.inf) else (0.0 if value == -np.inf else value)
            best = min(best, min(max(value, 0.0), limit))
        want[b] = best / limit
    got = Lidar(360, limit, 'nearest').tensor(scan)
    assert got.shape == (1, 1, 360) and got.dtype == np.float32
    assert np.abs(got[0, 0] - want).max() < 1e-6


@pytest.mark.parametrize('rays', [2160, 1800])
def test_lidar_every_nth_as_the_4090_training(rays):
    scan = scan_with_everything(rays)
    limit = 15.0
    want = np.empty(360, np.float64)
    for b in range(360):
        value = float(scan[b * rays // 360])
        value = limit if not np.isfinite(value) else value
        want[b] = min(max(value, 0.0), limit) / limit
    got = Lidar(360, limit, 'every_nth').tensor(scan)
    assert np.abs(got[0, 0] - want).max() < 1e-6


def test_lidar_does_not_change_the_scan_and_refuses_short_ones():
    scan = scan_with_everything(2160)
    before = scan.copy()
    lidar = Lidar(360, 40.0, 'nearest')
    lidar.tensor(scan)
    assert np.array_equal(scan, before, equal_nan=True)
    with pytest.raises(ValueError):
        lidar.tensor(np.ones(100, np.float32))
    with pytest.raises(ValueError):
        Lidar(360, 40.0, 'average')


def test_speed_is_a_share_of_the_fastest_trained_speed():
    assert speed(0.55, 1.1).shape == (1, 1) and speed(0.55, 1.1)[0, 0] == pytest.approx(0.5)
    assert speed(-0.2, 1.1)[0, 0] == 0.0 and speed(3.0, 1.1)[0, 0] == 1.0


def test_resize_matches_opencv_area_average():
    rng = np.random.default_rng(4)
    bgr = cv2.GaussianBlur(rng.integers(0, 256, (360, 640, 3), dtype=np.uint8), (0, 0), 1.0)
    rgb = Picture(320, 180, (0, 0, 0), (1, 1, 1)).rgb(bgr)
    assert np.array_equal(rgb, cv2.cvtColor(cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))


def test_picture_as_pixels_for_a_model_that_scales_them_itself():
    rng = np.random.default_rng(5)
    rgb = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
    picture = Picture(320, 180)                                   # no mean, no std
    tensor = picture.tensor(rgb)
    assert tensor.shape == (1, 3, 180, 320) and tensor.dtype == np.uint8 and np.array_equal(tensor[0], rgb.transpose(2, 0, 1))
    assert picture.as_pixels and not Picture(320, 180, MEAN, STD).as_pixels
    with pytest.raises(ValueError):
        Picture(320, 180, MEAN, None)


def rlpd_scan(ray):
    """The RLPD training's own steps, written out (Model--RLPD rlpd_core/unity_env.py _scan + observations.py
    normalize_lidar): a 2160-ray scan from -180 to 180 deg; behind the car (within 45.5 deg of raw 0), below 5 cm
    and above 40 m count as no return = 15 m; the nearest of every 6 rays, as a share of 15 m."""
    raw = np.linspace(-180.0, 180.0, 2160)
    samples = np.array(ray, dtype=np.float32)
    samples[(np.abs(raw) < 45.5) | (samples < 0.05) | (samples > 40.0)] = np.inf
    ranges = np.nan_to_num(samples, nan=15.0, posinf=15.0, neginf=15.0)
    np.clip(ranges, 0, 15, out=ranges)
    return np.minimum.reduceat(ranges, np.arange(360) * 2160 // 360) / 15.0


def test_lidar_as_the_rlpd_training_hidden_rear_and_shortest_range():
    scan = scan_with_everything(2160)
    scan[1000:1010] = 0.01                                        # nearer than the sensor measures
    scan[7::211] = 0.0
    lidar = Lidar(360, 15.0, 'nearest', min_range_m=0.05, no_return_deg=[-45.5, 45.5], flat=True)
    got = lidar.tensor(scan)
    assert got.shape == (1, 360) and got.dtype == np.float32
    assert np.abs(got[0] - rlpd_scan(scan)).max() < 1e-6
    behind = np.abs(np.linspace(-180.0, 180.0, 360, endpoint=False) + 0.5) < 44.0      # bins wholly behind the car
    assert np.all(got[0][behind] == 1.0) and got[0].min() < 0.1
    # without the two options the same scan gives other numbers: they are what makes the car's scan the training's
    plain = Lidar(360, 15.0, 'nearest', flat=True).tensor(scan)
    assert np.abs(plain[0] - rlpd_scan(scan)).max() > 0.5
    # a recorded teaching scan has nothing behind the car already: there both give the same
    seen = scan.copy()
    seen[np.abs(np.linspace(-180.0, 180.0, 2160)) < 45.5] = np.inf
    seen[seen < 0.05] = np.inf
    assert np.array_equal(Lidar(360, 15.0, 'nearest', flat=True).tensor(seen), lidar.tensor(seen))


def test_lidar_options_are_checked():
    with pytest.raises(ValueError):
        Lidar(360, 15.0, 'nearest', no_return_deg=[-45.5])
    with pytest.raises(ValueError):
        Lidar(360, 15.0, 'every_nth', min_range_m=0.05)
    with pytest.raises(ValueError):
        Lidar(360, 15.0, 'every_nth', side_m=0.7)
    with pytest.raises(ValueError):
        Lidar(360, 15.0, 'nearest', min_range_m=20.0)
    assert Lidar(360, 40.0, 'nearest').tensor(np.ones(2160, np.float32)).shape == (1, 1, 360)


def test_lidar_corridor_keeps_only_what_stands_ahead_within_reach():
    """keep_m / side_m as the masked BC training did it: on the 360 bins, by the middle angle of each bin."""
    rays = np.full(2160, 6.0, np.float32)          # a wall all around, 6 m
    rays[0:6] = 2.0                                # bin 0: straight ahead (raw -180), 2 m: inside the corridor
    rays[6 * 20:6 * 21] = 1.0                      # bin 20: 20.5 deg off the front, 1 m -> 0.35 m to the side: inside
    rays[6 * 60:6 * 61] = 1.0                      # bin 60: 60.5 deg off, 1 m -> 0.87 m to the side: outside
    rays[6 * 90:6 * 91] = 0.5                      # bin 90: straight to the side, 0.5 m: inside (side 0.7)
    rays[6 * 5:6 * 6] = 3.0                        # bin 5: nearly ahead but beyond keep_m
    plain = Lidar(360, 15.0, 'nearest', flat=True).tensor(rays).copy()
    cut = Lidar(360, 15.0, 'nearest', flat=True, keep_m=2.5, side_m=0.7).tensor(rays).copy()
    metres, angle = plain[0] * 15.0, np.radians(-180.0 + np.arange(360) + 0.5)
    expected = np.where((metres > 2.5) | (metres * np.abs(np.sin(angle)) > 0.7), 1.0, plain[0])     # the training's rule
    assert np.allclose(cut[0], expected, atol=1e-6)
    assert cut[0, 0] == pytest.approx(2.0 / 15) and cut[0, 20] == pytest.approx(1.0 / 15) and cut[0, 90] == pytest.approx(0.5 / 15)
    assert cut[0, 60] == 1.0 and cut[0, 5] == 1.0 and (cut[0] < 1.0).sum() == 3
