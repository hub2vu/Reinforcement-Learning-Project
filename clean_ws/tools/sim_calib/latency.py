#!/usr/bin/env python3
"""Measure how long the Unity car takes to show a reaction to a new command (the delay a controller sees).

    ./run_clean.sh sim exec python3 tools/sim_calib/latency.py [--repeats 5]

Two tests, both driving a small circle or polygon so the car stays where it is:
  duty  : standing still, duty 0 -> 0.06. Delay = command sent until /sensors/core shows the car moving.
          Then duty -> 0. Delay = command sent until the speed starts to fall.
  servo : at constant speed, servo centre -> left. Delay = command sent until /oak/imu/data shows yaw.
          Then left -> centre. Delay = command sent until the yaw rate starts to fall.
The delay contains everything between the ROS topics and back: unity_vesc, receiver.py, Unity's frame
rate, Unity's steering/motor model. Same preconditions as replay.py (tools/sim_start.sh arm:=false).
"""
import argparse
import sys
import time

import numpy as np

SERVO_CENTER = 0.455


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--duty', type=float, default=0.06)
    parser.add_argument('--servo-left', type=float, default=0.2, help='servo value of the steering step')
    args = parser.parse_args()

    import rclpy
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Float64
    from vesc_msgs.msg import VescStateStamped
    rclpy.init()
    node = rclpy.create_node('sim_calib_latency')
    duty_pub = node.create_publisher(Float64, '/commands/motor/duty_cycle', 10)
    servo_pub = node.create_publisher(Float64, '/commands/servo/position', 10)
    speed, yaw = [], []
    node.create_subscription(VescStateStamped, '/sensors/core',
                             lambda m: speed.append((time.monotonic(), m.state.speed / 4614.0)), 50)
    node.create_subscription(Imu, '/oak/imu/data', lambda m: yaw.append((time.monotonic(), -m.angular_velocity.y)), 100)

    def run(duty, servo, seconds, until=None):
        """Publish at 100 Hz for `seconds`, or until until() returns a value. Returns that value (or None)."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            duty_pub.publish(Float64(data=duty))
            servo_pub.publish(Float64(data=servo))
            rclpy.spin_once(node, timeout_sec=0.01)
            if until is not None:
                hit = until()
                if hit is not None:
                    return hit
        return None

    run(0.0, SERVO_CENTER, 3.0)
    if node.count_publishers('/commands/motor/duty_cycle') > 1:
        sys.exit('another node publishes /commands/motor/duty_cycle: restart with tools/sim_start.sh arm:=false')
    if not speed or not yaw:
        sys.exit(f'missing Unity data (/sensors/core: {len(speed)} msgs, /oak/imu/data: {len(yaw)} msgs)')
    yaw_bias = float(np.mean([w for _, w in yaw]))
    yaw_noise = float(np.std([w for _, w in yaw]))
    yaw_step = max(0.03, 6.0 * yaw_noise)
    stamps = np.array([t for t, _ in speed[-100:]])
    values = np.array([v for _, v in speed[-100:]])
    print(f'at rest: /sensors/core {1 / np.median(np.diff(stamps)):.0f} Hz, yaw noise {yaw_noise:.4f} rad/s', flush=True)

    def first(series, start, test):
        for t, x in series:
            if t >= start and test(x):
                return t - start
        return None

    def distinct_updates(series, start, end):
        xs = [x for t, x in series if start <= t <= end]
        return sum(1 for a, b in zip(xs, xs[1:]) if a != b)

    go, stop, turn, back = [], [], [], []
    for _ in range(args.repeats):                               # duty steps on a tight left circle
        t0 = time.monotonic()
        hit = run(args.duty, 0.0, 2.0, lambda: first(speed, t0, lambda v: v > 0.01))
        if hit is not None:
            go.append(hit)
        run(args.duty, 0.0, 1.5)
        peak = speed[-1][1]
        t0 = time.monotonic()
        hit = run(0.0, 0.0, 2.0, lambda: first(speed, t0, lambda v: v < peak - 0.02))
        if hit is not None:
            stop.append(hit)
        run(0.0, 0.0, 1.5)
    t_start = time.monotonic()
    run(args.duty, SERVO_CENTER, 2.5)
    for _ in range(args.repeats):                               # steering steps at constant speed
        t0 = time.monotonic()
        hit = run(args.duty, args.servo_left, 1.5, lambda: first(yaw, t0, lambda w: abs(w - yaw_bias) > yaw_step))
        if hit is not None:
            turn.append(hit)
        run(args.duty, args.servo_left, 1.0)
        plateau = float(np.mean([w for t, w in yaw if t > time.monotonic() - 0.3])) - yaw_bias
        t0 = time.monotonic()
        hit = run(args.duty, SERVO_CENTER, 1.5,
                  lambda: first(yaw, t0, lambda w: abs(w - yaw_bias) < abs(plateau) - yaw_step))
        if hit is not None:
            back.append(hit)
        run(args.duty, SERVO_CENTER, 0.8)
    updates = distinct_updates(speed, t_start, time.monotonic()) / max(time.monotonic() - t_start, 1e-6)
    run(0.0, SERVO_CENTER, 1.5)
    node.destroy_node()
    rclpy.try_shutdown()

    def line(name, values):
        if not values:
            return f'  {name:32s} no reaction seen'
        ms = np.array(values) * 1000.0
        return f'  {name:32s} median {np.median(ms):4.0f} ms   (min {ms.min():.0f}, max {ms.max():.0f}, n={len(ms)})'

    print(line('duty 0 -> %.2f, car starts' % args.duty, go))
    print(line('duty -> 0, speed starts to fall', stop))
    print(line('servo centre -> left, yaw starts', turn))
    print(line('servo left -> centre, yaw falls', back))
    print(f'  Unity state updates while driving: {updates:.1f} per second')


if __name__ == '__main__':
    main()
