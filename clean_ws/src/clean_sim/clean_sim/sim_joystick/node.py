"""sim_joystick: the keyboard of the Unity window published as the car's /joy.

  receiver -> joystick.sock -> /joy  sensor_msgs/Joy (8 axes, 24 buttons, as recorded on the car)

This file is ROS wiring only. Reading Unity's fields and falling back to neutral input is input_state.py,
the socket is unity_link/server.py (both without ROS).

One timer. With publish_interval_file it fires at the intervals recorded from the car's joy_node (46 Hz mean,
bursts and pauses up to 100 ms), so vesc_bridge sees the timing it must cope with on the car.
"""
import math
import os
import signal
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Joy

from ..unity_link.recorded_qos import recorded_qos
from ..unity_link.server import SOCKET_DIR, FrameServer, for_vehicle
from ..unity_link.timing import load_intervals
from .input_state import effective_input, parse_packet

HERE = os.path.dirname(os.path.abspath(__file__))


class SimJoystick(Node):
    def __init__(self):
        super().__init__('sim_joystick')
        dp = self.declare_parameter
        dp('socket_path', SOCKET_DIR + '/joystick.sock')
        dp('vehicle_id', 1)
        dp('topic_name', '/joy')
        dp('frame_id', 'joy')
        dp('publish_rate_hz', 20.0)               # used only when publish_interval_file is ''
        dp('publish_interval_file', '')           # a bare name is a file of this folder
        dp('publish_interval_topic', '/joy')
        dp('input_timeout_sec', 0.15)

        gp = lambda name: self.get_parameter(name).value  # noqa: E731
        self.vehicle_id = int(gp('vehicle_id'))
        self.frame_id = str(gp('frame_id'))
        self.timeout = float(gp('input_timeout_sec'))
        rate = float(gp('publish_rate_hz'))
        if self.vehicle_id < 1 or not (math.isfinite(rate) and rate > 0 and self.timeout > 0):
            raise ValueError('invalid vehicle_id, rate or timeout')
        self.server = FrameServer(str(gp('socket_path')))
        self.publisher = self.create_publisher(Joy, str(gp('topic_name')), recorded_qos())
        self.latest = None
        self.status = None
        self.last_warning = -math.inf
        self.timer = self.create_timer(1.0 / rate, self._tick)
        self.intervals, self.next_interval = None, 0
        timing = f'{rate:g} Hz'
        name = str(gp('publish_interval_file')).strip()
        if name:
            path = name if os.path.isabs(name) else os.path.join(HERE, name)
            self.intervals = load_intervals(path, str(gp('publish_interval_topic')))
            ordered = sorted(self.intervals)
            timing = (f'{len(ordered)} recorded intervals ({name}): {len(ordered) / sum(ordered):.1f} Hz mean, '
                      f'longest {1000 * ordered[-1]:.0f} ms')
            self._arm()
        self.get_logger().info(f'{self.publisher.topic_name}: {timing}; input {self.server.path}')

    def _arm(self):
        """The next tick comes after the next recorded interval."""
        self.timer.timer_period_ns = max(1, int(self.intervals[self.next_interval] * 1e9))
        self.next_interval = (self.next_interval + 1) % len(self.intervals)
        self.timer.reset()

    def _tick(self):
        if self.intervals is not None:
            self._arm()
        for fields, _ in self.server.poll():       # only the newest input counts
            try:
                if for_vehicle(fields, self.vehicle_id, 'joystick') is None:
                    continue
                state = parse_packet(fields, self.vehicle_id)
                if state is not None and (self.latest is None
                                          or state.received_monotonic >= self.latest.received_monotonic):
                    self.latest = state
            except (ValueError, KeyError, TypeError) as error:
                self.latest = None
                now = time.monotonic()
                if now - self.last_warning >= 5.0:
                    self.get_logger().warning(f'joystick frame ignored, neutral input used: {error}')
                    self.last_warning = now
        axes, buttons, status = effective_input(self.latest, time.monotonic(), self.timeout)
        message = Joy()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.frame_id
        message.axes = list(axes)
        message.buttons = list(buttons)
        self.publisher.publish(message)
        if status != self.status:
            self.get_logger().info(f'keyboard input: {status}' + ('' if status == 'active' else '; neutral input published'))
            self.status = status

    def destroy_node(self):
        self.server.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SimJoystick()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl+C must not cut the cleanup short
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
