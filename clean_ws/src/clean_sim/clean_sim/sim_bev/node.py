"""sim_bev: the simulator's view from above (BEV) as one ROS topic.

  Unity (SimBevCamera.cs) --JPG pictures, local port--> /sim/bev/compressed (sensor_msgs/CompressedImage)

Simulation only, and ground truth like /sim/truth: the picture is taken by a camera above the car that a real car
does not have. It is recorded with teaching drives as something to learn from or to check with. Nothing that is
meant to drive the real car may subscribe to it.
"""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from .bev_link import BevLink


class SimBevNode(Node):
    def __init__(self):
        super().__init__('sim_bev')
        self.declare_parameter('port', 4569)            # = bev_port in Unity's real_car.json
        self.declare_parameter('poll_rate_hz', 200.0)
        self.link = BevLink(int(self.get_parameter('port').value))
        self.pub = self.create_publisher(CompressedImage, '/sim/bev/compressed', 2)   # reliable: a picture is 50 kB or more, in many pieces
        self.was_connected = False
        self.create_timer(1.0 / float(self.get_parameter('poll_rate_hz').value), self._poll)
        self.get_logger().info(f'sim_bev: waiting for Unity on 127.0.0.1:{self.get_parameter("port").value}')

    def _poll(self):
        picture = self.link.poll()
        if self.link.connected != self.was_connected:
            self.was_connected = self.link.connected
            self.get_logger().info('Unity BEV pictures: ' + ('connected' if self.was_connected else 'gone'))
        if picture is None:
            return
        msg = CompressedImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'sim_bev'
        msg.format = 'jpeg'
        msg.data = picture
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = SimBevNode()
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
