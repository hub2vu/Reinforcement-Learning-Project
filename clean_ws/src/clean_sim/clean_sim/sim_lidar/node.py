"""sim_lidar: the Unity LiDAR published as the car's /scan (same layout, same rate, same delay).

  receiver -> lidar.sock -> /scan  sensor_msgs/LaserScan

This file is ROS wiring only. Turning Unity's samples into the recorded layout is scan_layout.py, the socket is
unity_link/server.py, the delay is unity_link/timing.py (all without ROS).

One timer, the sensor's own clock (publish_rate_hz, 30 on the car): each tick reads what the receiver has sent,
takes the newest Unity scan and publishes it latency_sec after the moment Unity measured it. A real LiDAR keeps
its rate whatever the Unity frame rate is, and repeats nothing when Unity has no new scan.
"""
from array import array
import math
import signal
import time

import numpy as np
import rclpy
import rclpy.time
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

from ..unity_link.recorded_qos import recorded_qos
from ..unity_link.server import SOCKET_DIR, FrameServer, for_vehicle
from ..unity_link.timing import DelayLine, stamp_ns
from .scan_layout import (RECORDED_ANGLE_MAX, RECORDED_ANGLE_MIN, RECORDED_FRAME_ID, RECORDED_RANGE_MAX,
                          RECORDED_RANGE_MIN, RECORDED_SAMPLES, ScanResampler, UnityLayout, decode_array)


class SimLidar(Node):
    def __init__(self):
        super().__init__('sim_lidar')
        dp = self.declare_parameter
        dp('socket_path', SOCKET_DIR + '/lidar.sock')
        dp('vehicle_id', 1)
        dp('topic_name', 'scan')
        dp('frame_id', RECORDED_FRAME_ID)
        dp('samples', RECORDED_SAMPLES)
        dp('range_min', RECORDED_RANGE_MIN)
        dp('range_max', RECORDED_RANGE_MAX)
        dp('scan_yaw_deg', 180.0)                 # raw angle 0 of the real scan points to the rear of the car
        dp('blind_sector_center_deg', 0.0)        # the mount hides this part of the raw scan
        dp('blind_sector_half_deg', 45.5)
        dp('unity_min_angle_deg', -180.0)         # used only when Unity does not send its layout
        dp('unity_max_angle_deg', 180.0)
        dp('unity_resolution_deg', 0.1666667)
        dp('default_intensity', 47.0)
        dp('publish_rate_hz', 30.0)
        dp('latency_sec', 0.0337)                 # measured on the car: stamp -> arrival
        dp('unity_capture_delay_sec', 0.015)      # Unity measured this long before the receiver got it
        dp('input_timeout_sec', 1.0)

        gp = lambda name: self.get_parameter(name).value  # noqa: E731
        self.vehicle_id = int(gp('vehicle_id'))
        self.frame_id = str(gp('frame_id'))
        self.samples = int(gp('samples'))
        self.range_min, self.range_max = float(gp('range_min')), float(gp('range_max'))
        self.scan_yaw_deg = float(gp('scan_yaw_deg'))
        self.blind = (float(gp('blind_sector_center_deg')), float(gp('blind_sector_half_deg')))
        self.default_intensity = float(gp('default_intensity'))
        self.rate = float(gp('publish_rate_hz'))
        self.latency = float(gp('latency_sec'))
        self.capture_delay = float(gp('unity_capture_delay_sec'))
        self.input_timeout = float(gp('input_timeout_sec'))
        if self.vehicle_id < 1 or self.samples < 2 or not 0 < self.range_min < self.range_max:
            raise ValueError('invalid vehicle_id, samples or range limits')
        if not (self.rate > 0 and 0 <= self.latency < 1 and 0 <= self.capture_delay < 1
                and self.input_timeout > 0 and 0 <= self.blind[1] <= 180):
            raise ValueError('invalid rate, latency, timeout or blind sector')
        self.fallback_layout = UnityLayout(float(gp('unity_min_angle_deg')), float(gp('unity_max_angle_deg')),
                                           float(gp('unity_resolution_deg')))

        self.server = FrameServer(str(gp('socket_path')))
        self.publisher = self.create_publisher(LaserScan, str(gp('topic_name')), recorded_qos())
        self.delay = DelayLine('sim_lidar-delay')
        self.resampler, self.resampler_for = None, None
        self.last_stamp_ns = 0
        self.last_input = None
        self.status = None
        self.last_warning = -math.inf
        self.timer = self.create_timer(1.0 / self.rate, self._tick)
        self.get_logger().info(
            f'{self.publisher.topic_name}: {self.samples} samples at {self.rate:g} Hz, stamped with the Unity capture '
            f'time, delivered {1000 * self.latency:.1f} ms later; input {self.server.path}')

    def _warn(self, message):
        now = time.monotonic()
        if now - self.last_warning >= 5.0:
            self.get_logger().warning(message)
            self.last_warning = now

    def _tick(self):
        if not rclpy.ok():
            return
        newest = None
        for fields, blob in self.server.poll():
            try:
                if for_vehicle(fields, self.vehicle_id, 'lidar') is not None:
                    newest = (fields, blob)
            except (ValueError, KeyError, TypeError) as error:
                self._warn(f'LiDAR frame ignored: {error}')
        now = time.monotonic()
        if newest is not None:
            self.last_input = now
            try:
                self._publish(*newest)
            except (ValueError, KeyError, TypeError, OSError, EOFError) as error:
                self._warn(f'Unity scan rejected: {error}')
        status = ('waiting' if self.last_input is None else
                  'stale' if now - self.last_input > self.input_timeout else 'active')
        if status != self.status:
            self.get_logger().info(f'Unity LiDAR: {status}' + ('' if status == 'active' else '; no scans published'))
            self.status = status

    def _publish(self, fields, blob):
        ranges = decode_array(blob.decode('ascii'))
        layout = UnityLayout.parse(fields['angular_range']) if fields.get('angular_range') else self.fallback_layout
        if (layout, len(ranges)) != self.resampler_for:
            self.resampler = ScanResampler(layout, len(ranges), self.scan_yaw_deg, self.blind[0], self.blind[1],
                                           self.samples, RECORDED_ANGLE_MIN, RECORDED_ANGLE_MAX)
            self.resampler_for = (layout, len(ranges))
            self.get_logger().info(
                f'Unity layout: {len(ranges)} samples, {layout.min_angle_deg:g}..{layout.max_angle_deg:g} deg step '
                f'{layout.resolution_deg:g}; covers {100 * self.resampler.covered_fraction:.0f}% of the recorded grid, '
                f'blind {100 * self.resampler.blind_fraction:.0f}%')
        out_ranges, out_intensities = self.resampler.resample(ranges, None, self.range_min, self.range_max,
                                                              self.default_intensity)
        capture = float(fields['received_monotonic']) - self.capture_delay
        self.last_stamp_ns = stamp_ns(self.get_clock().now().nanoseconds, capture, self.last_stamp_ns)
        message = LaserScan()
        message.header.stamp = rclpy.time.Time(nanoseconds=self.last_stamp_ns).to_msg()
        message.header.frame_id = self.frame_id
        message.angle_min, message.angle_max = RECORDED_ANGLE_MIN, RECORDED_ANGLE_MAX
        message.angle_increment = self.resampler.angle_increment
        message.scan_time = 1.0 / self.rate
        message.time_increment = message.scan_time / (self.samples - 1)
        message.range_min, message.range_max = self.range_min, self.range_max
        message.ranges = _floats(out_ranges)
        message.intensities = _floats(out_intensities)
        self.delay.at(capture + self.latency, lambda: self.publisher.publish(message))

    def destroy_node(self):
        self.delay.close()
        self.server.close()
        return super().destroy_node()


def _floats(values):
    out = array('f')
    out.frombytes(np.ascontiguousarray(values, dtype='<f4').tobytes())
    return out


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SimLidar()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl+C must not cut the cleanup short
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
