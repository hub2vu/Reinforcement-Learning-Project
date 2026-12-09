#!/usr/bin/env python3
"""What a training set holds: how much of each task, and how far from the ideal line the car was.

    python3 tools/teach/set_report.py /sim/DATA/train_sim/<set>

Reads the samples.npz of every drive in the set (no ROS needed). A set made only of perfect laps shows the car
within a few centimetres of the line everywhere; a model trained on that has never seen what to do further out.
"""
import glob
import os
import sys

import numpy as np

ZONES = {1: 'lane', 2: 'cones', 3: 'cone corridor', 4: 'tunnel', 5: 'sharp turn'}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    files = sorted(glob.glob(os.path.join(sys.argv[1], '*', 'samples.npz')))
    if not files:
        sys.exit(f'no drives with samples.npz in {sys.argv[1]}')
    keys = ('steering', 'speed', 'zone', 'route_offset', 'red_light', 'other_car_x', 'sent_steering', 'true_speed')
    data = {k: [] for k in keys}
    for path in files:
        with np.load(path) as d:
            for k in keys:
                data[k].append(d[k] if k in d else d['steering'])     # sets from before the pushes have no sent_steering
    d = {k: np.concatenate(v) for k, v in data.items()}
    n = len(d['steering'])
    off = np.abs(d['route_offset']) * 100
    pushed = np.abs(d['sent_steering'] - d['steering']) > 1e-4
    print(f'{len(files)} drives, {n} samples = {n / 600:.1f} min at 10 per second')
    print('stretch         samples   share   off the line [cm]: median   95 %    max    further than 5 cm')
    for z, name in ZONES.items():
        k = d['zone'] == z
        if k.any():
            print(f'  {name:14s} {k.sum():6d}   {100 * k.mean():4.1f} %                     {np.median(off[k]):5.1f}  {np.percentile(off[k], 95):5.1f}  {off[k].max():5.1f}    {100 * np.mean(off[k] > 5):4.1f} %')
    standing = np.abs(d['speed']) < 0.01
    following = np.isfinite(d['other_car_x'])
    print(f'red light on: {int((d["red_light"] > 0.5).sum())} samples, answer "stand still": {int(standing.sum())}, other car in the scene: {int(following.sum())}, during a push: {int(pushed.sum())}')
    deg = np.degrees(d['steering'])
    print('answers: steering [deg] ' + ', '.join(f'{p} %: {np.percentile(deg, p):+.1f}' for p in (1, 25, 50, 75, 99))
          + f'; to the right (below -2) {100 * np.mean(deg < -2):.0f} %, straight {100 * np.mean(np.abs(deg) <= 2):.0f} %, to the left (above +2) {100 * np.mean(deg > 2):.0f} %')
    edges = [0.0, 0.01, 0.3, 0.45, 0.55, 0.7, 0.9]
    hist, _ = np.histogram(np.abs(d['speed']), bins=edges)
    print('answers: speed [m/s]    ' + ', '.join(f'{a:g}-{b:g}: {100 * h / n:.0f} %' for a, b, h in zip(edges[:-1], edges[1:], hist)))


if __name__ == '__main__':
    main()
