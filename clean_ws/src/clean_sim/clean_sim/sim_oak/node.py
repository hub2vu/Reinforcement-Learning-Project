"""sim_oak: the Unity front camera published as the car's OAK camera topic; its IMU when asked for.

  receiver -> oak.sock -> /oak/rgb/image_raw/compressed  sensor_msgs/CompressedImage   (always)
                       -> /oak/imu/data                  sensor_msgs/Imu               (publish_imu: true)

This file is ROS wiring only. The driver's formats and the IMU axes are oak_format.py, the socket is
unity_link/server.py, the delay is unity_link/timing.py (all without ROS).

The JPEG that Unity made is published as it is: this node never decodes a picture. The Unity camera is already
placed and given the lens of the real OAK (Unity's real_car.json), so there is nothing to redraw.

One timer, the camera's own clock (image_rate_hz, 30 on the car): each tick reads what the receiver has sent and
publishes the newest picture rgb_latency_sec after the moment Unity rendered it. IMU samples (one per Unity
message) are published imu_latency_sec after their capture, or at the tick that reads them when that is later.
"""
from array import array
import math
import signal
import time

import rclpy
import rclpy.time
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Imu

from ..unity_link.recorded_qos import recorded_qos
from ..unity_link.server import SOCKET_DIR, FrameServer, for_vehicle
from ..unity_link.timing import DelayLine, stamp_ns
from .oak_format import (COMPRESSED_FORMAT, GRAVITY, IMAGE_HEIGHT, IMAGE_WIDTH, IMU_FRAME_ID,
                         RGB_OPTICAL_FRAME_ID, imu_sample, jpeg_size, vector)


class SimOak(Node):
    def __init__(self):
        super().__init__('sim_oak')
        dp = self.declare_parameter
        dp('socket_path', SOCKET_DIR + '/oak.sock')
        dp('vehicle_id', 1)
        dp('image_topic', '/oak/rgb/image_raw')        # published as <image_topic>/compressed
        dp('camera_frame_id', RGB_OPTICAL_FRAME_ID)
        dp('image_width', IMAGE_WIDTH)                 # a picture of another size is published with a warning
        dp('image_height', IMAGE_HEIGHT)
        dp('image_rate_hz', 30.0)
        dp('rgb_latency_sec', 0.0645)                  # measured on the car: stamp -> arrival
        dp('unity_capture_delay_sec', 0.015)           # Unity rendered this long before the receiver got it
        dp('publish_imu', False)
        dp('imu_topic', '/oak/imu/data')
        dp('imu_frame_id', IMU_FRAME_ID)
        dp('imu_latency_sec', 0.0106)
        dp('gravity_mps2', GRAVITY)
        dp('unity_includes_gravity', False)
        dp('gyro_bias_radps', [0.0, 0.0, 0.0])
        dp('accel_bias_mps2', [0.0, 0.0, 0.0])
        dp('input_timeout_sec', 1.0)

        gp = lambda name: self.get_parameter(name).value  # noqa: E731
        self.vehicle_id = int(gp('vehicle_id'))
        self.camera_frame_id = str(gp('camera_frame_id'))
        self.size = (int(gp('image_width')), int(gp('image_height')))
        self.rate = float(gp('image_rate_hz'))
        self.rgb_latency = float(gp('rgb_latency_sec'))
        self.capture_delay = float(gp('unity_capture_delay_sec'))
        self.imu_frame_id = str(gp('imu_frame_id'))
        self.imu_latency = float(gp('imu_latency_sec'))
        self.gravity = float(gp('gravity_mps2'))
        self.unity_includes_gravity = bool(gp('unity_includes_gravity'))
        self.gyro_bias = [float(v) for v in gp('gyro_bias_radps')]
        self.accel_bias = [float(v) for v in gp('accel_bias_mps2')]
        self.input_timeout = float(gp('input_timeout_sec'))
        if self.vehicle_id < 1 or self.rate <= 0 or min(self.size) < 1 or self.input_timeout <= 0:
            raise ValueError('invalid vehicle_id, picture size, rate or timeout')
        if (len(self.gyro_bias) != 3 or len(self.accel_bias) != 3 or not math.isfinite(self.gravity)
                or not all(0 <= v < 1 for v in (self.rgb_latency, self.capture_delay, self.imu_latency))):
            raise ValueError('invalid bias, gravity or latency')

        self.server = FrameServer(str(gp('socket_path')))
        qos = recorded_qos()
        self.image_pub = self.create_publisher(CompressedImage, str(gp('image_topic')) + '/compressed', qos)
        self.imu_pub = self.create_publisher(Imu, str(gp('imu_topic')), qos) if bool(gp('publish_imu')) else None
        self.delay = DelayLine('sim_oak-delay')
        self.last_stamp_ns = {'rgb': 0, 'imu': 0}
        self.last_input = None
        self.status = None
        self.last_warning = -math.inf
        self.timer = self.create_timer(1.0 / self.rate, self._tick)
        self.get_logger().info(
            f'{self.image_pub.topic_name}: the Unity JPEG as it is, at most {self.rate:g} Hz, delivered '
            f'{1000 * self.rgb_latency:.1f} ms after its capture; IMU '
            + (f'on {self.imu_pub.topic_name}' if self.imu_pub is not None else 'off')
            + f'; input {self.server.path}')

    def _warn(self, message):
        now = time.monotonic()
        if now - self.last_warning >= 5.0:
            self.get_logger().warning(message)
            self.last_warning = now

    def _stamp(self, stream, capture):
        self.last_stamp_ns[stream] = stamp_ns(self.get_clock().now().nanoseconds, capture, self.last_stamp_ns[stream])
        return rclpy.time.Time(nanoseconds=self.last_stamp_ns[stream]).to_msg()

    def _tick(self):
        if not rclpy.ok():
            return
        newest = None                                  # (capture, jpeg) of the newest picture
        now = time.monotonic()
        for fields, blob in self.server.poll():
            try:
                if for_vehicle(fields, self.vehicle_id, 'oak') is None:
                    continue
                self.last_input = now
                capture = float(fields['received_monotonic']) - self.capture_delay
                if self.imu_pub is not None and fields.get('angular_velocity') and fields.get('linear_acceleration'):
                    self._imu(fields, capture)
                if blob:
                    newest = (capture, blob)
            except (ValueError, KeyError, TypeError) as error:
                self._warn(f'OAK frame ignored: {error}')
        if newest is not None:
            try:
                self._picture(*newest)
            except ValueError as error:
                self._warn(f'Unity picture rejected: {error}')
        status = ('waiting' if self.last_input is None else
                  'stale' if now - self.last_input > self.input_timeout else 'active')
        if status != self.status:
            self.get_logger().info(f'Unity camera: {status}' + ('' if status == 'active' else '; nothing published'))
            self.status = status

    def _picture(self, capture, jpeg):
        size = jpeg_size(jpeg)
        if size != self.size:
            self._warn(f'Unity sends {size[0]}x{size[1]}, expected {self.size[0]}x{self.size[1]}: '
                       'published as it is, drive_core will not read it correctly')
        message = CompressedImage()
        message.header.stamp = self._stamp('rgb', capture)
        message.header.frame_id = self.camera_frame_id
        message.format = COMPRESSED_FORMAT
        data = array('B')
        data.frombytes(jpeg)
        message.data = data
        self.delay.at(capture + self.rgb_latency, lambda: self.image_pub.publish(message))

    def _imu(self, fields, capture):
        gyro, accel = imu_sample(vector(fields['angular_velocity']), vector(fields['linear_acceleration']),
                                 self.gravity, self.unity_includes_gravity, self.gyro_bias, self.accel_bias)
        message = Imu()
        message.header.stamp = self._stamp('imu', capture)
        message.header.frame_id = self.imu_frame_id
        message.orientation.w = 1.0                    # as on the car: no heading, the identity quaternion
        message.angular_velocity.x, message.angular_velocity.y, message.angular_velocity.z = gyro
        message.linear_acceleration.x, message.linear_acceleration.y, message.linear_acceleration.z = accel
        self.delay.at(capture + self.imu_latency, lambda: self.imu_pub.publish(message))

    def destroy_node(self):
        self.delay.close()
        self.server.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SimOak()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl+C must not cut the cleanup short
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
