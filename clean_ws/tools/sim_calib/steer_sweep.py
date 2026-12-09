#!/usr/bin/env python3
"""Drive the Unity car at a constant duty while stepping the servo, and measure the steering angle it produces.

    ./run_clean.sh sim exec python3 tools/sim_calib/steer_sweep.py [--duty 0.06] [--hold 3.0]

For each servo value the car is held for --hold seconds; the wheel angle is computed from the settled yaw rate
and speed (bicycle model, angle = atan(L * yaw_rate / speed)) and printed next to the angle the real car
showed for that servo value (fit of the 2026-11-25 drives). Needs open space: the car drives circles of
0.7 m radius and more. Same preconditions as replay.py (tools/sim_start.sh arm:=false, Unity playing).
Yaw rate comes from /oak/imu/data (sim_oak uses the real mounting: yaw_rate = -gyro_y).
This checks the angle only; how fast the steering reacts is measured by latency.py.
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

WHEELBASE = 0.324
SERVO_CENTER = 0.455
# real car, 2026-11-25: angle [deg] = slope * (0.455 - servo) + offset
REAL_LEFT, REAL_RIGHT = (60.9, -1.19), (54.1, 0.32)


def real_angle(servo):
    slope, offset = REAL_LEFT if servo < SERVO_CENTER else REAL_RIGHT
    return 0.0 if abs(servo - SERVO_CENTER) < 1e-6 else slope * (SERVO_CENTER - servo) + offset


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--duty', type=float, default=0.06)
    parser.add_argument('--hold', type=float, default=3.0, help='seconds per servo value')
    parser.add_argument('--servos', type=float, nargs='*', default=[0.455, 0.3, 0.15, 0.0, 0.455, 0.6, 0.77, 0.94, 0.455])
    args = parser.parse_args()

    import rclpy
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Float64
    from vesc_msgs.msg import VescStateStamped
    rclpy.init()
    node = rclpy.create_node('sim_calib_steer_sweep')
    duty_pub = node.create_publisher(Float64, '/commands/motor/duty_cycle', 10)
    servo_pub = node.create_publisher(Float64, '/commands/servo/position', 10)
    speed, gyro = [], []
    node.create_subscription(VescStateStamped, '/sensors/core', lambda m: speed.append((time.monotonic(), m.state.speed / 4614.0)), 50)
    node.create_subscription(Imu, '/oak/imu/data', lambda m: gyro.append((time.monotonic(), -m.angular_velocity.y)), 100)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
    if node.count_publishers('/commands/motor/duty_cycle') > 1:
        sys.exit('another node publishes /commands/motor/duty_cycle: restart with tools/sim_start.sh arm:=false')
    if not speed or not gyro:
        sys.exit(f'missing Unity data (/sensors/core: {len(speed)} msgs, /oak/imu/data: {len(gyro)} msgs)')
    rest_bias = float(np.mean([g for _, g in gyro]))

    def run(duty, servo, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            duty_pub.publish(Float64(data=duty))
            servo_pub.publish(Float64(data=servo))
            rclpy.spin_once(node, timeout_sec=0.01)

    rows = []
    print(f'steer sweep at duty {args.duty}: {len(args.servos)} servo values x {args.hold:.1f} s', flush=True)
    run(args.duty, SERVO_CENTER, 2.5)                       # get up to speed, straight
    for servo in args.servos:
        t_start = time.monotonic()
        run(args.duty, servo, args.hold)
        t_end = time.monotonic()
        settle = t_start + args.hold * 0.5                  # second half = settled
        v = np.array([x for t, x in speed if settle <= t <= t_end])
        w = np.array([x for t, x in gyro if settle <= t <= t_end]) - rest_bias
        if len(v) < 3 or len(w) < 3 or abs(np.mean(v)) < 0.1:
            rows.append((servo, float('nan'), float('nan'), float('nan'), real_angle(servo)))
            continue
        angle = math.degrees(math.atan(WHEELBASE * float(np.mean(w)) / float(np.mean(v))))
        rows.append((servo, float(np.mean(v)), float(np.mean(w)), angle, real_angle(servo)))
    run(0.0, SERVO_CENTER, 1.5)
    node.destroy_node()
    rclpy.try_shutdown()

    print('  servo   speed[m/s]  yaw[rad/s]  Unity angle[deg]  real angle[deg]   diff')
    for servo, v, w, angle, real in rows:
        print(f'  {servo:5.3f}   {v:9.2f}  {w:10.2f}  {angle:16.1f}  {real:15.1f}  {angle - real:+5.1f}')
    out_dir = os.path.join(os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws')), 'log', 'sim_calib')
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, time.strftime('steer_sweep_%Y%m%d_%H%M%S.csv'))
    with open(path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['servo', 'speed_mps', 'yaw_rate_radps', 'unity_angle_deg', 'real_angle_deg'])
        writer.writerows(rows)
    print(f'  saved {path}')


if __name__ == '__main__':
    main()
