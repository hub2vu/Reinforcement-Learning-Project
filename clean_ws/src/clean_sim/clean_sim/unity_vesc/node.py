"""unity_vesc: stands where vesc_driver_node stands on the car, with the Unity car behind it.

It only passes values through (wiring). The car's response to a duty lives in Unity.

  /commands/motor/duty_cycle, /commands/servo/position  ->  throttle, steering  ->  receiver -> Unity
  Unity forward speed  ->  receiver  ->  /sensors/core (speed in ERPM, applied duty, voltage)

The receiver is clean_sim/receiver; the socket code is unity_link/server.py.
"""
import os
import signal
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64
from vesc_msgs.msg import VescStateStamped

from .command_map import CommandMap
from ..unity_link.server import FrameServer

TACHO_COUNTS_PER_EREV = 6.0


class UnityVesc(Node):
    def __init__(self):
        super().__init__('unity_vesc')
        dp = self.declare_parameter
        dp('socket_path', os.path.expanduser('~/.cache/f1tenth-sim/vesc.sock'))
        dp('vehicle_id', 1)
        dp('state_rate_hz', 50.0)
        dp('poll_rate_hz', 200.0)
        dp('input_timeout_sec', 1.0)           # no Unity data for this long: stop publishing /sensors/core
        dp('speed_to_erpm_gain', 4614.0)
        dp('battery_voltage', 11.4)
        defaults = CommandMap()
        for name in ('duty_limit', 'servo_min', 'servo_max', 'servo_center', 'servo_full_left', 'servo_full_right',
                     'command_timeout_sec'):
            dp(name, float(getattr(defaults, name)))
        gp = lambda name: self.get_parameter(name).value  # noqa: E731
        self.map = CommandMap(**{name: float(gp(name)) for name in (
            'duty_limit', 'servo_min', 'servo_max', 'servo_center', 'servo_full_left', 'servo_full_right',
            'command_timeout_sec')})
        self.vehicle_id = int(gp('vehicle_id'))
        self.gain = float(gp('speed_to_erpm_gain'))
        self.voltage = float(gp('battery_voltage'))
        self.input_timeout = float(gp('input_timeout_sec'))
        self.link = FrameServer(str(gp('socket_path')))
        self.speed = 0.0
        self.displacement = 0.0
        self.last_input = None
        self.status = None
        self.sent_command = None

        self.create_subscription(Float64, '/commands/motor/duty_cycle', self._on_duty, 10)
        self.create_subscription(Float64, '/commands/servo/position', self._on_servo, 10)
        self.state_pub = self.create_publisher(VescStateStamped, '/sensors/core', 10)
        self.create_timer(1.0 / float(gp('poll_rate_hz')), self._poll)
        self.create_timer(1.0 / float(gp('state_rate_hz')), self._publish_state)
        self.get_logger().info(f'unity_vesc: duty/servo -> Unity through {self.link.path}; '
                               f'duty limit {self.map.duty_limit:g}, servo centre {self.map.servo_center:g}')

    def _on_duty(self, msg):
        now = time.monotonic()
        self.map.set_duty(msg.data, now)
        self._send_command(now, only_if_changed=True)

    def _on_servo(self, msg):
        self.map.set_servo(msg.data)
        self._send_command(time.monotonic(), only_if_changed=True)

    def _send_command(self, now, only_if_changed=False):
        """The receiver answers each Unity frame with the last command it holds, so a changed command is
        handed over at once (not one Unity frame later) and repeated on every Unity frame to stay fresh."""
        command = (round(self.map.throttle(now), 5), round(self.map.steering(), 5))
        if only_if_changed and command == self.sent_command:
            return
        self.sent_command = command
        self.link.send({'type': 'command', 'vehicle_id': self.vehicle_id, 'throttle': command[0],
                        'steering': command[1], 'sent_monotonic': now})

    def _poll(self):
        now = time.monotonic()
        for frame, _ in self.link.poll():
            if frame.get('type') != 'vesc' or frame.get('vehicle_id') != self.vehicle_id:
                continue
            try:
                velocity = frame['linear_velocity']
                parts = velocity.split() if isinstance(velocity, str) else list(velocity)
                speed = float(parts[0])                      # forward speed [m/s]
            except (KeyError, IndexError, TypeError, ValueError, AttributeError):
                continue
            if self.last_input is not None:
                dt = min(now - self.last_input, 0.5)
                self.displacement += speed * self.gain / 60.0 * TACHO_COUNTS_PER_EREV * dt
            self.speed, self.last_input = speed, now
            self._send_command(now)
        status = ('waiting for Unity' if self.last_input is None else
                  'Unity data stale' if now - self.last_input > self.input_timeout else 'active')
        if status != self.status:
            self.get_logger().info(f'Unity telemetry: {status}'
                                   + ('' if status == 'active' else '; /sensors/core not published'))
            self.status = status

    def _publish_state(self):
        now = time.monotonic()
        if self.last_input is None or now - self.last_input > self.input_timeout:
            return                                           # like a disconnected VESC: nothing is published
        msg = VescStateStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.state.speed = float(round(self.speed * self.gain))
        msg.state.duty_cycle = self.map.applied_duty(now)
        msg.state.voltage_input = self.voltage
        msg.state.displacement = int(self.displacement)
        msg.state.controller_id = 19
        self.state_pub.publish(msg)

    def destroy_node(self):
        self.link.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = UnityVesc()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
