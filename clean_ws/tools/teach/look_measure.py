#!/usr/bin/env python3
"""What the simulated camera shows of the road: its grey, the lane lines, the surroundings - for setting road_grey / exposure_ev.

    cd ~/clean_ws
    ./run_clean.sh sim exec python3 tools/teach/look_measure.py                         the picture as it is now
    ./run_clean.sh sim exec python3 tools/teach/look_measure.py road_grey=60,100,140     one line per value (others as they are)
    ./run_clean.sh sim exec python3 tools/teach/look_measure.py road_grey=100,140 exposure_ev=0,1,2      every combination
    ... --keep        leave the last values in real_car.json (otherwise they are put back as they were)
    ... --save DIR    also write the measured pictures there (look_<values>.jpg)

Before: Unity playing with Connect pressed, the simulation started (tools/sim_start.sh), the car standing on a straight
piece of the lane (where it starts). It changes Unity's real_car.json (tools/teach/unity_setting.py), waits until the
picture has settled (the scene's exposure is automatic) and measures the picture the models get (320x180):

  road      median grey of the patch straight in front of the car (rows 150-178, columns 130-190)
  lines     the brightest of the ground (99.5 % of rows 100-179)
  beside    the ground far left (rows 90-110, columns 0-40)
  above     median above the horizon (rows 0-70)
The real track on 2026-11-30 (Jetson, lab): road 118-145, lines 252, beside 132-136, above 143-146.
The scene as it was until then: road 7, lines 183-187, beside 36-81, above 23.
Why it matters: clean_ws/docs/JETSON_PORTING.md section 15.
"""
import itertools
import json
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unity_setting  # noqa: E402

TOPIC = '/oak/rgb/image_raw/compressed'
SETTLE_S = 4.0            # Unity reads the file once per second; the automatic exposure then needs a moment
PICTURES = 8


def measure(bgr):
    small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return {'road': float(np.median(g[150:178, 130:190])), 'lines': float(np.percentile(g[100:179], 99.5)),
            'beside': float(np.median(g[90:110, :40])), 'above': float(np.median(g[:70]))}, small


def now_in_file(keys):
    with open(unity_setting.PATH, encoding='utf-8') as f:
        values = json.load(f)
    missing = [k for k in keys if k not in values]
    if missing:
        sys.exit(f'{unity_setting.PATH} has no {", ".join(missing)}: is Unity\'s Assets/Scripts/RealCar/RealCarLook.cs there?')
    return {k: values[k] for k in keys}


def main():
    arguments = [a for a in sys.argv[1:] if not a.startswith('--')]
    keep = '--keep' in sys.argv
    save = sys.argv[sys.argv.index('--save') + 1] if '--save' in sys.argv else None
    if save:
        arguments = [a for a in arguments if a != save]
        os.makedirs(save, exist_ok=True)
    sweeps = {}
    for argument in arguments:
        if '=' not in argument:
            sys.exit(__doc__)
        key, values = argument.split('=', 1)
        sweeps[key] = values.split(',')
    before = now_in_file(list(sweeps)) if sweeps else {}

    rclpy.init()
    node = Node('look_measure')
    latest = [None, 0]

    def on_picture(msg):
        latest[0] = msg
        latest[1] += 1

    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
    node.create_subscription(CompressedImage, TOPIC, on_picture, qos)

    def take():
        """Median of the measures of PICTURES new pictures, and the last picture."""
        rows, small, seen, end = [], None, latest[1], time.monotonic() + 10.0
        while len(rows) < PICTURES and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.2)
            if latest[1] == seen:
                continue
            seen = latest[1]
            bgr = cv2.imdecode(np.frombuffer(latest[0].data, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            row, small = measure(bgr)
            rows.append(row)
        if not rows:
            sys.exit(f'no picture on {TOPIC}: Unity playing with Connect pressed, and tools/sim_start.sh running?')
        return {k: float(np.median([r[k] for r in rows])) for k in rows[0]}, small

    try:
        combinations = [dict(zip(sweeps, c)) for c in itertools.product(*sweeps.values())] if sweeps else [{}]
        print(f'{"setting":34s} road  lines  beside  above   (real 2026-11-30: road 118-145, lines 252, beside 132-136, above 143-146)')
        for combination in combinations:
            if combination:
                unity_setting.change(combination)
                end = time.monotonic() + SETTLE_S
                while time.monotonic() < end:
                    rclpy.spin_once(node, timeout_sec=0.1)
            row, small = take()
            label = ' '.join(f'{k}={v}' for k, v in combination.items()) or 'as it is now'
            print(f'{label:34s} {row["road"]:4.0f}  {row["lines"]:5.0f}  {row["beside"]:6.0f}  {row["above"]:5.0f}', flush=True)
            if save:
                cv2.imwrite(os.path.join(save, 'look_' + ('_'.join(f'{k}{v}' for k, v in combination.items()) or 'now') + '.jpg'), small)
    finally:
        if sweeps and not keep:
            unity_setting.change({k: json.dumps(v) for k, v in before.items()})
            print('real_car.json put back: ' + ' '.join(f'{k}={json.dumps(v)}' for k, v in before.items()))
        elif sweeps:
            print('real_car.json keeps: ' + ' '.join(f'{k}={v}' for k, v in combinations[-1].items()))
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
