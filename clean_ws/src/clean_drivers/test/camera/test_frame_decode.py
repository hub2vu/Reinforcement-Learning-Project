"""RosCompressedSource decode path: 1280x720 JPEG -> 640x360 with the OAK ISP pixel relation (no ROS)."""
import cv2
import numpy as np

from clean_drivers.camera.node import brightness_v
from clean_drivers.camera.frame_source import to_uint8_array


def test_reduced_decode_is_a_2x2_box_downscale():
    rng = np.random.default_rng(0)
    big = cv2.GaussianBlur(rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8), (0, 0), 1.5)
    ok, buf = cv2.imencode('.jpg', big, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    small = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_2)
    assert small.shape == (360, 640, 3) and small.dtype == np.uint8
    box = cv2.resize(big, (640, 360), interpolation=cv2.INTER_AREA)       # centres at 2u + 0.5
    for axis in (0, 1):                                                     # half a pixel off at 640
        shifted = cv2.resize(np.roll(big, 1, axis=axis), (640, 360), interpolation=cv2.INTER_AREA)
        err = np.abs(small.astype(np.int16) - box).mean()
        err_shifted = np.abs(small.astype(np.int16) - shifted).mean()
        assert err < err_shifted
    assert np.abs(small.astype(np.int16) - box).mean() < 4.0


def test_to_uint8_array_round_trip():
    data = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    out = to_uint8_array(data)
    assert out.typecode == 'B' and bytes(out) == data.tobytes()
    assert bytes(to_uint8_array(b'\x01\x02')) == b'\x01\x02'


def test_brightness_uses_lower_two_thirds():
    image = np.zeros((360, 640, 3), np.uint8)
    image[:120] = 255                                 # bright sky must not count
    image[120:, :, 1] = 40                            # V = max channel = 40
    assert brightness_v(image) == 40.0
