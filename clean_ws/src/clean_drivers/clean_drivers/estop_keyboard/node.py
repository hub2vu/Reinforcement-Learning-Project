"""Keyboard E-Stop for /estop (run in its own terminal: ./run_clean.sh <car|sim> estop).

  SPACE or e : E-Stop  (publishes True, re-published at repeat_hz while engaged)
  r          : release request (publishes False once; vesc_bridge resumes only after the
               dead-man is released and pressed again)
  q / Ctrl+C : quit (an engaged E-Stop stays latched in vesc_bridge)

Publisher QoS: reliable + transient_local depth 1 (late joiners with transient_local get the last
state). vesc_bridge subscribes best-effort/volatile and relies on the periodic True instead.
"""
import os
import select
import sys
import termios
import tty

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

LATCHED = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class EstopKeyboard(Node):
    def __init__(self):
        super().__init__('estop_keyboard')
        self.declare_parameter('topic', '/estop')
        self.declare_parameter('repeat_hz', 2.0)
        self.declare_parameter('start_engaged', False)
        self.pub = self.create_publisher(Bool, self.get_parameter('topic').value, LATCHED)
        self.engaged = False
        rate = float(self.get_parameter('repeat_hz').value)
        self.create_timer(1.0 / max(rate, 0.5), self._repeat)
        if bool(self.get_parameter('start_engaged').value):
            self.set_engaged(True)

    def set_engaged(self, engaged):
        self.engaged = engaged
        self.pub.publish(Bool(data=engaged))
        if engaged:
            self.get_logger().error('E-STOP ENGAGED  (r = release request)')
        else:
            self.get_logger().warning('release requested: release and press the dead-man again to drive')

    def _repeat(self):
        if self.engaged:
            self.pub.publish(Bool(data=True))


def main(args=None):
    if not os.isatty(sys.stdin.fileno()):
        print('estop_keyboard needs a terminal (run: ./run_clean.sh <car|sim> estop)', file=sys.stderr)
        return 1
    rclpy.init(args=args)
    node = EstopKeyboard()
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    print('E-Stop keyboard: SPACE/e = E-Stop, r = release request, q = quit', flush=True)
    try:
        tty.setcbreak(fd)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if not select.select([sys.stdin], [], [], 0.0)[0]:
                continue
            key = sys.stdin.read(1)
            if key in (' ', 'e', 'E'):
                node.set_engaged(True)
            elif key in ('r', 'R'):
                node.set_engaged(False)
            elif key in ('q', 'Q', '\x03'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        if node.engaged:
            print('quitting with the E-Stop engaged: vesc_bridge stays latched', flush=True)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
