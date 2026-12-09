"""sim_oak.oak_format: the IMU axes of the car's OAK and the size of a JPEG without decoding it (no ROS)."""
import cv2
import numpy as np
import pytest

from clean_sim.sim_oak.oak_format import body_to_imu, imu_sample, jpeg_size, vector


def test_axes_match_the_mounting_found_in_the_recordings():
    assert body_to_imu([1.0, 2.0, 3.0]) == [2.0, -3.0, -1.0]           # x left, y down, z rear


def test_a_left_turn_reads_as_negative_gyro_y_and_rest_reads_gravity():
    gyro, accel = imu_sample([0.0, 0.0, 0.5], [0.0, 0.0, 0.0])         # body yaw rate +0.5 rad/s = left turn
    assert gyro == [0.0, -0.5, 0.0]                                    # the car's yaw rate is -(gyro y - bias)
    assert accel == pytest.approx([0.0, -9.81, 0.0])                   # at rest: g along imu -y (vehicle up)
    gyro, _ = imu_sample([0.0, 0.0, 0.5], [0.0, 0.0, 0.0], gyro_bias=(0.0, -0.0115, 0.0))
    assert -(gyro[1] - (-0.0115)) == pytest.approx(0.5)
    _, accel = imu_sample([0, 0, 0], [0.0, 0.0, -9.81], unity_includes_gravity=True)
    assert accel == pytest.approx([0.0, -9.81, 0.0])


def test_vector_and_jpeg_size():
    assert vector('0.1 -2 3e-1') == [0.1, -2.0, 0.3]
    for bad in ('1 2', '1 2 nan', 'a b c'):
        with pytest.raises(ValueError):
            vector(bad)
    ok, jpeg = cv2.imencode('.jpg', np.zeros((720, 1280, 3), np.uint8))
    assert ok and jpeg_size(jpeg.tobytes()) == (1280, 720)
    with pytest.raises(ValueError):
        jpeg_size(b'not a picture')
