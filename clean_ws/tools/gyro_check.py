#!/usr/bin/env python3
"""Does the OAK's gyro give the car's yaw rate with the axis and sign of the profile yaml? Run once on the car,
with nothing else holding the camera (no drive_core, no camera_node):

    ./run_clean.sh car exec python3 tools/gyro_check.py [--still 3] [--turn 6]

It opens the camera and its IMU exactly as drive_core does for a model that takes the yaw rate, then
  1. the car stands still for --still seconds: what each axis reads at rest (its offset) and how much it jitters
  2. YOU TURN THE CAR TO THE LEFT BY HAND (anticlockwise seen from above, about a quarter turn) within --turn seconds:
     the angle each axis saw, and the angle by the yaml's rule  yaw rate = gyro_yaw_sign * (gyro_yaw_axis - bias)
The yaw rate the model gets must be positive in a left turn (as its steering). `-> OK` when the yaml's rule saw a
left turn of at least 30 degrees and no other axis saw more.
"""
import argparse
import math
import os
import sys
import time

import yaml

from clean_drivers.camera.frame_source import DepthAISource

AXES = 'xyz'
ENOUGH_DEG = 30.0


def collect(source, seconds):
    """Every new gyro message for `seconds`: [(x, y, z, arrival)]."""
    out, last, end = [], None, time.monotonic() + seconds
    while time.monotonic() < end:
        reading = source.gyro()
        if reading is not None and reading is not last:
            out.append(reading)
            last = reading
        time.sleep(0.005)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--still', type=float, default=3.0, help='seconds the car stands still')
    parser.add_argument('--turn', type=float, default=6.0, help='seconds in which you turn the car to the left')
    parser.add_argument('--profile', default=os.environ.get('CLEAN_PROFILE', 'car'))
    args = parser.parse_args()
    root = os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws'))
    with open(os.path.join(root, 'src', 'clean_bringup', 'config', f'{args.profile}.yaml'), encoding='utf-8') as f:
        p = yaml.safe_load(f)['drive_core']['ros__parameters']
    axis, sign, bias = str(p['gyro_yaw_axis']), float(p['gyro_yaw_sign']), float(p.get('gyro_bias_radps', 0.0))
    if p.get('yaw_rate_source') != 'oak' or axis not in AXES or sign not in (-1.0, 1.0):
        sys.exit(f'{args.profile}.yaml drive_core: yaw_rate_source must be oak, gyro_yaw_axis x, y or z, gyro_yaw_sign 1.0 or -1.0')

    source = DepthAISource(width=int(p['camera_width']), height=int(p['camera_height']), fps=float(p['camera_fps']),
                           isp_num=int(p['isp_num']), isp_den=int(p['isp_den']), orientation=str(p['orientation']),
                           device_id=str(p.get('device_id', '')), gyro_hz=float(p['gyro_hz'])).start()
    try:
        print(f'camera: {source.info}')
        print(f'{args.profile}.yaml: yaw rate = {"-" if sign < 0 else "+"}(gyro {axis} - {bias:g})')
        time.sleep(1.0)
        print(f'1. keep the car still for {args.still:g} s ...', flush=True)
        frames = source.received
        still = collect(source, args.still)
        if len(still) < 5:
            sys.exit(f'-> NO GYRO: {len(still)} messages in {args.still:g} s (camera frames: {source.received - frames}). '
                     'Does this OAK have an IMU (the camera line above names it)?')
        rest = [sum(r[k] for r in still) / len(still) for k in range(3)]
        jitter = [math.sqrt(sum((r[k] - rest[k]) ** 2 for r in still) / len(still)) for k in range(3)]
        print(f'   {len(still) / args.still:.0f} messages a second, camera {(source.received - frames) / args.still:.0f} fps')
        print('   at rest [rad/s]: ' + ', '.join(f'{AXES[k]} {rest[k]:+.4f} (jitter {jitter[k]:.4f})' for k in range(3)))
        print(f'2. NOW TURN THE CAR TO THE LEFT by hand, about a quarter turn, within {args.turn:g} s ...', flush=True)
        turn = collect(source, args.turn)
        angle = [0.0, 0.0, 0.0]
        for before, now in zip(turn, turn[1:]):
            for k in range(3):
                angle[k] += math.degrees((now[k] - rest[k]) * (now[3] - before[3]))
        seen = sign * angle[AXES.index(axis)]
        print('   turned about [deg]: ' + ', '.join(f'{AXES[k]} {angle[k]:+.1f}' for k in range(3))
              + f'   | by the yaml\'s rule: {seen:+.1f} deg to the left')
        most = max(range(3), key=lambda k: abs(angle[k]))
        if abs(angle[most]) < ENOUGH_DEG:
            print(f'-> NOT TURNED ENOUGH (less than {ENOUGH_DEG:g} deg on every axis): run it again and turn the car further.')
            return 2
        if AXES[most] == axis and seen >= ENOUGH_DEG:
            print(f'-> OK: a left turn reads positive. At rest the yaw rate reads {sign * (rest[most] - bias):+.4f} rad/s '
                  '(the training had offsets up to 0.02).')
            return 0
        print(f'-> WRONG SETTING: the car turned about gyro {AXES[most]} ({angle[most]:+.1f} deg). In {args.profile}.yaml drive_core set '
              f'gyro_yaw_axis: {AXES[most]}, gyro_yaw_sign: {1.0 if angle[most] > 0 else -1.0} - and do not drive this model before.')
        return 1
    finally:
        source.close()


if __name__ == '__main__':
    sys.exit(main())
