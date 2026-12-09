#!/usr/bin/env python3
"""How much does the Unity car body lean in a turn? Same measure as on the real car: degrees per m/s^2.

    ./run_clean.sh sim exec python3 tools/sim_calib/body_roll.py [--duty 0.08]

Drives straight, then a steady full-lock circle to the left, straight again, then to the right. The lean is read
from the picture: the tilt of the horizon in the steady circle against the straight part, divided by the lateral
acceleration there (speed x yaw rate). Needs the open plane of the Unity scene (sky above a flat floor).
Real car, 2026-11-25: 1.4 deg per m/s^2, leaning outwards (docs/SIM_REAL_CALIBRATION.md).
Same preconditions as replay.py (tools/sim_start.sh arm:=false, Unity playing, autonomous on, open space).
"""
import argparse
import math
import sys
import time

import numpy as np

SERVO_CENTER = 0.455


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--duty', type=float, default=0.08)
    args = parser.parse_args()

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, Imu
    from std_msgs.msg import Float64
    from vesc_msgs.msg import VescStateStamped
    rclpy.init()
    node = rclpy.create_node('sim_calib_body_roll')
    duty_pub = node.create_publisher(Float64, '/commands/motor/duty_cycle', 10)
    servo_pub = node.create_publisher(Float64, '/commands/servo/position', 10)
    speed, imu = [], []
    node.create_subscription(VescStateStamped, '/sensors/core', lambda m: speed.append((time.monotonic(), m.state.speed / 4614.0)), 50)
    node.create_subscription(Imu, '/oak/imu/data', lambda m: imu.append(
        (time.monotonic(), -m.angular_velocity.y, m.angular_velocity.z, m.linear_acceleration.x)), 200)
    frames = []
    node.create_subscription(CompressedImage, '/oak/rgb/image_raw/compressed',
                             lambda m: frames.append((time.monotonic(), bytes(m.data))), qos_profile_sensor_data)

    def run(duty, servo, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            duty_pub.publish(Float64(data=duty))
            servo_pub.publish(Float64(data=servo))
            rclpy.spin_once(node, timeout_sec=0.01)
        return time.monotonic()

    run(0.0, SERVO_CENTER, 3.0)
    if node.count_publishers('/commands/motor/duty_cycle') > 1:
        sys.exit('another node publishes /commands/motor/duty_cycle: restart with tools/sim_start.sh arm:=false')
    if not speed or not imu:
        sys.exit(f'missing Unity data (/sensors/core: {len(speed)} msgs, /oak/imu/data: {len(imu)} msgs)')
    rest = np.array([r[1:] for r in imu])
    yaw_bias, roll_bias, acc_bias = rest.mean(axis=0)
    t_go = run(args.duty, SERVO_CENTER, 3.5)
    marks = []
    for servo in (0.0, 0.94):
        t_in = time.monotonic()
        t_turn = run(args.duty, servo, 4.0)
        marks.append((servo, t_in, t_turn))
        run(args.duty, SERVO_CENTER, 2.5)
    run(0.0, SERVO_CENTER, 1.5)
    node.destroy_node()
    rclpy.try_shutdown()

    it = np.array([r[0] for r in imu])
    yaw = np.array([r[1] for r in imu]) - yaw_bias
    roll_rate = np.array([r[2] for r in imu]) - roll_bias
    acc = np.array([r[3] for r in imu]) - acc_bias
    vt = np.array([s[0] for s in speed])
    vv = np.array([s[1] for s in speed])
    if np.max(vv[vt > t_go]) < 0.2:
        sys.exit('the Unity car did not move: is autonomous mode on?')
    print(f'body roll of the Unity car at duty {args.duty} (real car: 1.4 deg per m/s^2, outwards)')
    for servo, t_in, t_turn in marks:
        steady = (it > t_turn - 1.5) & (it < t_turn)
        v = float(np.mean(vv[(vt > t_turn - 1.5) & (vt < t_turn)]))
        w = float(np.mean(yaw[steady]))
        lateral = v * w
        window = (it > t_in - 0.3) & (it < t_in + 2.0)                 # from straight into the steady circle
        lean = float(np.sum(roll_rate[window][:-1] * np.diff(it[window])))
        imu_lateral = float(np.mean(acc[steady]))
        # The summed IMU roll rate is NOT the lean: the IMU is pitched down like the camera, so the yaw rate
        # leaks into its forward axis (yaw rate x sin(pitch)). It is printed only to compare with the real IMU.
        print(f'  servo {servo:5.3f}: speed {v:.2f} m/s, yaw rate {w:+.2f} rad/s -> lateral acceleration {lateral:+.2f} m/s^2   '
              f'(IMU: forward-axis rotation summed {math.degrees(lean):+.2f} deg, lateral acceleration / (speed x yaw rate) = {abs(imu_lateral / lateral):.2f})')
        # the same lean seen in the picture: tilt of the horizon in the steady circle against the straight part
        tilt_straight = horizon_tilt([d for t, d in frames if t_in - 1.0 < t < t_in - 0.1])
        tilt_turn = horizon_tilt([d for t, d in frames if t_turn - 1.5 < t < t_turn])
        if tilt_straight is not None and tilt_turn is not None:
            side = 'outwards' if (tilt_turn - tilt_straight) * w > 0 else 'inwards'
            print(f'               picture: horizon tilt {tilt_straight:+.2f} deg straight, {tilt_turn:+.2f} deg in the circle '
                  f'-> the camera leans {abs(tilt_turn - tilt_straight):.2f} deg {side} = {abs((tilt_turn - tilt_straight) / lateral):.2f} deg per m/s^2')


def horizon_tilt(jpegs):
    """Camera roll seen in the pictures [deg, + = right side of the picture tilted down]: slope of the sky/ground line.
    Works on the open plane of the Unity scene (dark blue sky above a grey floor). Median over the given frames."""
    import cv2
    tilts = []
    for data in jpegs[::3]:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        blue, red = img[:, :, 0].astype(np.int32), img[:, :, 2].astype(np.int32)
        sky = (blue > 30) & (blue > 1.6 * red)
        floor = (red > 38) & ~sky
        # the horizon is only where sky lies directly on the floor (a wall or the track in between does not count)
        touch = sky[:-3] & floor[3:]
        cols = np.arange(8, img.shape[1], 16)
        rows = np.array([np.argmax(touch[:, c]) + 1.5 if touch[:, c].any() else -1.0 for c in cols])
        ok = rows > 5
        for _ in range(4):                                             # drop columns that still disagree with the line
            if ok.sum() < 20:
                break
            slope, offset = np.polyfit(cols[ok], rows[ok], 1)
            residual = np.abs(rows - (slope * cols + offset))
            ok = (rows > 5) & (residual < max(2.0, 2.0 * np.median(residual[ok])))
        if ok.sum() >= 20 and np.ptp(cols[ok]) > 300:
            tilts.append(-math.degrees(math.atan(slope)))              # horizon lower on the right = right side tilted up = negative
    return float(np.median(tilts)) if tilts else None


if __name__ == '__main__':
    main()
