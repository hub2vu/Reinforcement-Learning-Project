"""What the car's OAK-D Lite driver put on its topics, as found in the recordings. No ROS imports.

Camera  /oak/rgb/image_raw/compressed: 1280x720 JPEG, format string below, frame oak_rgb_camera_optical_frame.
IMU     /oak/imu/data, frame oak_imu_frame: orientation always the identity quaternion (the device gives no
        heading). Its axes on this car, found by comparing the recordings with speed and steering:

            imu x = vehicle left,  imu y = vehicle down,  imu z = vehicle rear

        so the yaw rate of the car (left turn positive) is -(angular_velocity.y - bias).
        At rest the accelerometer reads about (0, -9.9, +0.7) m/s^2.

Unity's IMU.cs reports angular velocity and linear acceleration in the ROS body frame (x forward, y left, z up),
without gravity while its GravityCompensation is on (the F1TENTH prefab).
"""
import struct

IMU_FRAME_ID = 'oak_imu_frame'
RGB_OPTICAL_FRAME_ID = 'oak_rgb_camera_optical_frame'
COMPRESSED_FORMAT = 'bgr8; jpeg compressed bgr8'
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
GRAVITY = 9.81


def body_to_imu(vector):
    """ROS body axes (x forward, y left, z up) -> the axes of oak_imu_frame on this car."""
    x, y, z = vector
    return [y, -z, -x]


def imu_sample(angular_velocity_body, linear_acceleration_body, gravity=GRAVITY, unity_includes_gravity=False,
               gyro_bias=(0.0, 0.0, 0.0), accel_bias=(0.0, 0.0, 0.0)):
    """(angular_velocity, linear_acceleration) as the real IMU would report them, in oak_imu_frame."""
    accel = list(linear_acceleration_body)
    if unity_includes_gravity:
        accel[2] += gravity          # IMU.cs added Physics.gravity (0, 0, -g): take it out first
    accel[2] += gravity              # a real accelerometer at rest reads +g along the car's up axis
    gyro = body_to_imu(angular_velocity_body)
    accel = body_to_imu(accel)
    return [g + b for g, b in zip(gyro, gyro_bias)], [a + b for a, b in zip(accel, accel_bias)]


def vector(text, count=3):
    """Unity sends a vector as numbers separated by spaces."""
    values = [float(part) for part in str(text).split()]
    if len(values) != count or not all(v == v and abs(v) != float('inf') for v in values):
        raise ValueError(f'expected {count} finite numbers')
    return values


def jpeg_size(data):
    """(width, height) from the JPEG headers, without decoding the picture."""
    if len(data) < 4 or data[0:2] != b'\xff\xd8':
        raise ValueError('not a JPEG')
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            pos += 1
            continue
        marker = data[pos + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            pos += 2
            continue
        if marker == 0xD9:
            break
        length = struct.unpack('>H', data[pos + 2:pos + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if pos + 9 > len(data):
                break
            height, width = struct.unpack('>HH', data[pos + 5:pos + 9])
            return width, height
        pos += 2 + length
    raise ValueError('JPEG size not found')
