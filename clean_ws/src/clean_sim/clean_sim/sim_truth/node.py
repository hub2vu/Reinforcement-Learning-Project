"""sim_truth: what only the simulator knows, as one ROS topic.

  Unity (SimGroundTruth.cs) --50 text lines per second, local port--> /sim/truth (clean_msgs/SimTruth)

Simulation only. The teacher that makes training data reads it, and so do the checks of a drive. Nothing that is
meant to drive the real car may subscribe to it.
"""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from clean_msgs.msg import SimTruth

from .truth_link import TruthLink, no_vehicles


class SimTruthNode(Node):
    def __init__(self):
        super().__init__('sim_truth')
        self.declare_parameter('port', 4568)            # = truth_port in Unity's real_car.json
        self.declare_parameter('poll_rate_hz', 200.0)
        self.declare_parameter('map_file', '/sim/AutoDRIVE/Logs/sim_map.json')   # Unity's map: which "cars" are none
        self.not_cars = no_vehicles(str(self.get_parameter('map_file').value))
        self.link = TruthLink(int(self.get_parameter('port').value))
        self.pub = self.create_publisher(SimTruth, '/sim/truth', qos_profile_sensor_data)
        self.was_connected = False
        self.create_timer(1.0 / float(self.get_parameter('poll_rate_hz').value), self._poll)
        self.get_logger().info(f'sim_truth: waiting for Unity on 127.0.0.1:{self.get_parameter("port").value}'
                               + (f'; {len(self.not_cars)} of Unity\'s other cars have no way to drive and are left out' if self.not_cars else ''))

    def _poll(self):
        samples = self.link.poll()
        if self.link.connected != self.was_connected:
            self.was_connected = self.link.connected
            self.get_logger().info('Unity ground truth: ' + ('connected' if self.was_connected else 'gone'))
        if not samples:
            return
        s = samples[-1]                                   # the newest one; older ones of the same poll are skipped
        msg = SimTruth()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'sim_map'
        msg.sim_time, msg.x, msg.y, msg.yaw = s.sim_time, s.x, s.y, s.yaw
        msg.speed, msg.yaw_rate, msg.steering_deg = s.speed, s.yaw_rate, s.steering_deg
        msg.collisions, msg.red_light = s.collisions, s.red_light
        cars = [c for c in s.cars if all(abs(c[0] - x) + abs(c[1] - y) > 0.05 for x, y in self.not_cars)]
        msg.car_x = [c[0] for c in cars]
        msg.car_y = [c[1] for c in cars]
        msg.car_yaw = [c[2] for c in cars]
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = SimTruthNode()
    signal.signal(signal.SIGTERM, lambda *_: rclpy.try_shutdown())
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.link.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
