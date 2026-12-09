#!/usr/bin/env python3
"""Compare the /scan the simulation publishes with what the real LiDAR delivered (2026-11-25 recordings).

    ./run_clean.sh sim exec python3 tools/sim_calib/lidar_check.py [--seconds 5]

Listens to /scan and prints, next to the real values: number of samples, angle range and step, range limits,
rate, age of a scan on arrival, which directions never give a return (the car blocks the rear) and how many
samples are valid. The car may stand still. Needs Unity sending LiDAR data (real_car.json: lidar_apply true).
"""
import argparse
import math
import sys
import time

import numpy as np

# real car, 2026-11-25 (docs/SIM_REAL_CALIBRATION.md)
REAL = dict(samples=1800, angle_min=-180.0, angle_max=180.0, step=0.2001, range_min=0.05, range_max=40.0,
            rate=39.2, latency_ms=25.7, blind=(-45.9, 45.1), valid_pct=58.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seconds', type=float, default=5.0)
    args = parser.parse_args()
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    rclpy.init()
    node = rclpy.create_node('sim_calib_lidar_check')
    scans = []

    def on_scan(msg):
        age = (node.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds / 1e6
        scans.append((time.monotonic(), age, msg))
    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node()
    rclpy.try_shutdown()
    if len(scans) < 5:
        sys.exit(f'only {len(scans)} /scan messages in {args.seconds:.0f} s: is Unity sending LiDAR data (real_car.json lidar_apply)?')
    last = scans[-1][2]
    ranges = np.array([np.asarray(m.ranges, dtype=np.float32) for _, _, m in scans])
    valid = np.isfinite(ranges) & (ranges > 0)
    angles = np.degrees(last.angle_min + last.angle_increment * np.arange(len(last.ranges)))
    never = ~valid.any(axis=0)
    blocked, start = [], None
    for k in range(len(angles) + 1):
        on = k < len(angles) and never[k]
        if on and start is None:
            start = k
        if not on and start is not None:
            if k - start >= 10:
                blocked.append((angles[start], angles[k - 1]))
            start = None
    times = np.array([t for t, _, _ in scans])
    ages = np.array([a for _, a, _ in scans])
    distinct = sum(1 for a, b in zip(ranges, ranges[1:]) if not np.array_equal(a, b)) + 1
    rows = [
        ('samples per scan', f'{REAL["samples"]}', f'{len(last.ranges)}'),
        ('angle range [deg]', f'{REAL["angle_min"]:.1f} .. {REAL["angle_max"]:.1f}', f'{angles[0]:.1f} .. {angles[-1]:.1f}'),
        ('angle step [deg]', f'{REAL["step"]:.4f}', f'{math.degrees(last.angle_increment):.4f}'),
        ('range limits [m]', f'{REAL["range_min"]} .. {REAL["range_max"]}', f'{last.range_min:.2f} .. {last.range_max:.1f}'),
        ('scans per second', f'{REAL["rate"]}', f'{(len(scans) - 1) / (times[-1] - times[0]):.1f}  ({distinct / (times[-1] - times[0]):.1f} different)'),
        ('age on arrival [ms]', f'{REAL["latency_ms"]}', f'{np.median(ages):.1f}  (5-95 %: {np.percentile(ages, 5):.1f}-{np.percentile(ages, 95):.1f})'),
        ('never a return [deg]', f'{REAL["blind"][0]} .. {REAL["blind"][1]}', ', '.join(f'{a:.1f} .. {b:.1f}' for a, b in blocked) or 'none'),
        ('valid samples [%]', f'{REAL["valid_pct"]:.0f} (that hall)', f'{100 * valid.mean():.0f} (this Unity place)'),
        ('shortest / longest [m]', '0.05 / 46', f'{np.min(ranges[valid]):.2f} / {np.max(ranges[valid]):.1f}' if valid.any() else '-'),
    ]
    print(f'{"":24s}{"real car":28s}simulation')
    for name, real, sim in rows:
        print(f'{name:24s}{real:28s}{sim}')


if __name__ == '__main__':
    main()
