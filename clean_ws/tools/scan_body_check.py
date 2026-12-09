#!/usr/bin/env python3
"""Where does the LiDAR see the car itself? Run once on the car, standing, with the drivers up:

    ./run_clean.sh car exec python3 tools/scan_body_check.py [--seconds 3]

It takes the scans of a few seconds from /scan and prints
  - the directions that return something nearer than 0.3 m in most scans = the car's own body
  - the directions that almost never return                             = hidden behind the mount
and compares the first with drive_core's `scan_ignore_deg` in the profile yaml: those rays must count as
"no return", because the simulated scans the models were trained on have nothing there (drive_core/inputs.py).
Keep people and boxes more than 0.3 m away from the car while it measures.
"""
import argparse
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
import yaml

NEAR_M = 0.3


def sectors(angles, flags, gap=3):
    """Runs of flagged rays (holes of up to `gap` rays are bridged) as (from_deg, to_deg)."""
    out, start, last = [], None, None
    for index in np.flatnonzero(flags):
        if start is None:
            start = last = index
        elif index - last <= gap + 1:
            last = index
        else:
            out.append((float(angles[start]), float(angles[last])))
            start = last = index
    if start is not None:
        out.append((float(angles[start]), float(angles[last])))
    return out


def analyse(ranges, angle_min_rad, angle_increment_rad):
    """ranges [scans, rays] -> (body sectors, blind sectors) in raw degrees."""
    angles = np.degrees(angle_min_rad + np.arange(ranges.shape[1]) * angle_increment_rad)
    near = np.mean(np.isfinite(ranges) & (ranges < NEAR_M), axis=0) > 0.5
    blind = np.mean(~np.isfinite(ranges), axis=0) > 0.95
    return sectors(angles, near), sectors(angles, blind)


def covered(found, configured, margin=0.5):
    return [any(low - margin <= a and b <= high + margin for low, high in configured) for a, b in found]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seconds', type=float, default=3.0)
    parser.add_argument('--profile', default=os.environ.get('CLEAN_PROFILE', 'car'))
    args = parser.parse_args()
    root = os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws'))
    with open(os.path.join(root, 'src', 'clean_bringup', 'config', f'{args.profile}.yaml'), encoding='utf-8') as f:
        values = yaml.safe_load(f)['drive_core']['ros__parameters'].get('scan_ignore_deg') or []
    configured = [(min(a, b), max(a, b)) for a, b in zip(values[::2], values[1::2])]

    rclpy.init()
    node = rclpy.create_node('clean_scan_body_check', start_parameter_services=False, enable_rosout=False)     # never spun
    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=200, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
    subscription = node.create_subscription(LaserScan, '/scan', lambda m: None, qos)
    time.sleep(1.0 + args.seconds)
    scans = []
    while True:
        with subscription.handle:
            taken = subscription.handle.take_message(subscription.msg_type, subscription.raw)
        if taken is None:
            break
        scans.append(taken[0])
    node.destroy_node()
    rclpy.try_shutdown()
    if len(scans) < 5:
        sys.exit(f'only {len(scans)} scans on /scan in {args.seconds:g} s: is sllidar_node running (./run_clean.sh {args.profile} drivers)?')
    ranges = np.array([s.ranges for s in scans], dtype=np.float32)
    body, blind = analyse(ranges, scans[0].angle_min, scans[0].angle_increment)
    print(f'{len(scans)} scans of {ranges.shape[1]} rays, {np.degrees(scans[0].angle_min):.1f}..{np.degrees(scans[0].angle_max):.1f} deg (raw angle; 0 = the car\'s rear)')
    print('the car itself (nearer than 0.3 m in most scans): ' + (', '.join(f'{a:.1f}..{b:.1f} deg' for a, b in body) or 'nothing'))
    print('never returns:                                    ' + (', '.join(f'{a:.1f}..{b:.1f} deg' for a, b in blind) or 'nothing'))
    print(f'{args.profile}.yaml drive_core scan_ignore_deg:            ' + (', '.join(f'{a:g}..{b:g} deg' for a, b in configured) or 'none'))
    missing = [sector for sector, ok in zip(body, covered(body, configured)) if not ok]
    unused = [sector for sector in configured if not any(a <= sector[1] and b >= sector[0] for a, b in body)]
    if missing:
        print('-> NOT covered: ' + ', '.join(f'{a:.1f}..{b:.1f} deg' for a, b in missing) + f'. Widen scan_ignore_deg in {args.profile}.yaml (a degree of margin), build again.')
    if unused:
        print('-> configured, but nothing of the car seen there: ' + ', '.join(f'{a:g}..{b:g} deg' for a, b in unused) + ' (has the mount changed?)')
    if not missing and not unused:
        print('-> OK: the configured sectors cover what the LiDAR sees of the car.')
    return 1 if missing else 0


if __name__ == '__main__':
    sys.exit(main())
