"""teacher: drives the Unity car around the course to make training data (simulation only).

  /sim/truth (where the car really is, red light, other cars)  ->  /sim/teacher/decision   what it decides: the answer to learn
                                                                   /ackermann_cmd          what is sent to the car

It decides `decision_rate_hz` times per second (10 by default), like the model that will learn from it, and in the
same form that model will send. vesc_bridge turns /ackermann_cmd into duty and servo 50 times per second.
The two topics carry the same numbers unless `push_cm` is set: then the car is, now and then, sent along a line that
swings out to one side and back (pushes.py), so the recording also shows what the right answer is beside the line.
What it does at each tick is in driving.py, the line it follows in route.py.
"""
import math
import signal

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from clean_msgs.msg import SimTruth

from . import route as route_file
from .driving import DrivingSettings, Teacher
from .pushes import Pushes, PushSettings
from .route import ZONE_NAMES, CarShape, RouteSettings


class TeacherNode(Node):
    def __init__(self):
        super().__init__('teacher')
        dp = self.declare_parameter
        dp('map_file', '/sim/AutoDRIVE/Logs/sim_map.json')   # written by Unity's SimGroundTruth.cs
        dp('decision_rate_hz', 10.0)
        dp('truth_timeout_sec', 0.3)                          # older ground truth: say nothing (vesc_bridge then stops)
        road, drive = RouteSettings(), DrivingSettings()
        for name in ('turn_radius', 'cruise', 'turn_speed', 'cone_speed', 'tunnel_speed', 'slalom_keep', 'slalom_lead','stop_gap', 'stop_line_offset'):
            dp(name, float(getattr(road, name)))
            setattr(road, name, float(self.get_parameter(name).value))
        for name in ('lookahead', 'lookahead_per_speed', 'reaction', 'max_steer_deg', 'gap_keep'):
            dp(name, float(getattr(drive, name)))
            setattr(drive, name, float(self.get_parameter(name).value))
        dp('push_cm', 0.0)                                    # [cm] how far beside the line the car is sent now and then; 0 = never
        dp('push_seed', 0)
        self.pushes = Pushes(PushSettings(peak_cm=float(self.get_parameter('push_cm').value),
                                          seed=int(self.get_parameter('push_seed').value)))
        car = CarShape()
        self.route = route_file.build(route_file.load_map(str(self.get_parameter('map_file').value)), road, car)
        self.teacher = Teacher(self.route, drive, car)
        self.pushed = Teacher(self.route, drive, car)         # the same driver, asked from a pose moved sideways
        self.timeout = float(self.get_parameter('truth_timeout_sec').value)
        self.truth, self.truth_at, self.ticks, self.last_reason = None, None, 0, ''
        self.create_subscription(SimTruth, '/sim/truth', self._on_truth, qos_profile_sensor_data)
        self.pub_decision = self.create_publisher(AckermannDriveStamped, '/sim/teacher/decision', 10)
        self.pub_sent = self.create_publisher(AckermannDriveStamped, '/ackermann_cmd', 10)
        rate = float(self.get_parameter('decision_rate_hz').value)
        self.create_timer(1.0 / rate, self._decide)
        self.get_logger().info(f'teacher: route {self.route.length:.1f} m, {rate:g} decisions per second, '
                               f'stop point at {self.route.stop_s:.1f} m, {len(self.route.cones)} cones, '
                               f'pushes up to {self.pushes.st.peak_cm:g} cm (seed {self.pushes.st.seed})')

    def _on_truth(self, msg):
        self.truth, self.truth_at = msg, self.get_clock().now()

    def _decide(self):
        now = self.get_clock().now()
        if self.truth is None or (now - self.truth_at).nanoseconds * 1e-9 > self.timeout:
            return
        t = self.truth
        d = self.teacher.decide(t.x, t.y, t.yaw, t.speed, t.yaw_rate, t.red_light, list(zip(t.car_x, t.car_y, t.car_yaw)))
        zone_id = int(self.route.zone[self.route.index(d.s)])
        sent = d.steering
        left = self.pushes.sideways(now.nanoseconds * 1e-9, zone_id, t.speed)
        if left != 0.0:                                   # to end up `left` of the line, steer as if the car stood that far to the right
            h = float(self.route.heading[self.route.index(d.s)])
            self.pushed.s = d.s                           # it has not been asked since the last push: start the search here
            sent = self.pushed.decide(t.x + left * math.sin(h), t.y - left * math.cos(h), t.yaw, t.speed, t.yaw_rate, False, []).steering
        for pub, steering in ((self.pub_decision, d.steering), (self.pub_sent, sent)):
            msg = AckermannDriveStamped()
            msg.header.stamp = now.to_msg()               # same stamp on both: they belong to the same tick
            msg.drive.steering_angle = float(steering)
            msg.drive.speed = float(d.speed)
            pub.publish(msg)
        self.ticks += 1
        if d.reason != self.last_reason or self.ticks % 50 == 0:
            self.last_reason = d.reason
            zone = ZONE_NAMES.get(zone_id, '?')
            self.get_logger().info(f'at {d.s:5.1f} m ({zone}), {d.offset * 100:+.0f} cm off the line, speed {t.speed:.2f} -> {d.speed:.2f} m/s ({d.reason})')


def main():
    rclpy.init()
    node = TeacherNode()
    signal.signal(signal.SIGTERM, lambda *_: rclpy.try_shutdown())
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
