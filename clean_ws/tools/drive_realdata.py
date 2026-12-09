#!/usr/bin/env python3
"""The exported model on REAL car recordings (2026-11-25, current camera mount), through drive_core's own code.

Open loop: the car was driven by the legacy stack, so the model's commands change nothing. What this can show:
does the model's input from the real sensors look like what it was trained on, does the red-light guard fire,
are steering and speed plausible, and does the model's steering go the way the real car steered.

    ./run_clean.sh sim exec python3 tools/drive_realdata.py ~/project/data_processed/20261125_134934_drive models/p_core_no_distill /tmp/real.png
"""
import csv
import os
import sys

import cv2
import numpy as np
import yaml

from clean_drive.drive_core import model as models
from clean_drive.drive_core.inputs import ScanSectors

session, folder, png = sys.argv[1], sys.argv[2], sys.argv[3]
SERVO = [0.0, 0.15, 0.3, 0.455, 0.6, 0.77, 0.94]                     # docs/SIM_REAL_CALIBRATION.md: measured wheel angle
ANGLE = [26.5, 17.4, 8.2, 0.0, -7.5, -16.7, -25.9]

with open(os.path.join(session, 'synced.csv'), newline='') as f:
    rows = list(csv.DictReader(f))
with open(os.path.join(session, 'camera', 'frames.csv'), newline='') as f:
    frames = list(csv.DictReader(f))
print('synced columns:', list(rows[0])[:24])
print('frames columns:', list(frames[0]))
scan = np.load(os.path.join(session, 'scan.npz'))
ranges = scan['ranges']
print(f'scan: {ranges.shape}, angle_min {np.degrees(float(scan["angle_min"])):.1f} deg, step {np.degrees(float(scan["angle_increment"])):.4f} deg; '
      f'inf {np.isinf(ranges).mean() * 100:.1f} %, exactly 0: {(ranges == 0).mean() * 100:.2f} %, nan {np.isnan(ranges).mean() * 100:.2f} %, '
      f'below 0.15 m: {((ranges > 0) & (ranges < 0.15)).mean() * 100:.2f} %, finite min {ranges[np.isfinite(ranges)].min():.3f} m')

model = models.load(folder, jpeg_as_trained=True)
with open(os.path.join(os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws')), 'src', 'clean_bringup', 'config', 'car.yaml'), encoding='utf-8') as f:
    body = ScanSectors(yaml.safe_load(f)['drive_core']['ros__parameters'].get('scan_ignore_deg'))      # as drive_core on the car
angle_min, angle_step = float(scan['angle_min']), float(scan['angle_increment'])
print('scan sectors counted as no return (car.yaml):', body.sectors)
mjpeg = open(os.path.join(session, 'camera', 'camera.mjpeg'), 'rb')


def number(row, key):
    try:
        return float(row[key])
    except (KeyError, ValueError):
        return np.nan


out, pictures, inputs = [], [], []
held = True
for index in range(0, min(len(rows), len(frames)), 3):                # 30 fps -> 10 decisions per second
    row, frame = rows[index], frames[index]
    scan_index, speed, servo, deadman = number(row, 'scan_index'), number(row, 'speed_mps'), number(row, 'servo'), number(row, 'deadman')
    if not (np.isfinite(scan_index) and np.isfinite(speed)):
        continue
    if deadman < 0.5:                                                # the operator holds the car: drive_core would be in HOLD
        held = True
        continue
    if held:
        model.reset()
        held = False
    mjpeg.seek(int(frame['offset']))
    half = cv2.imdecode(np.frombuffer(mjpeg.read(int(frame['size'])), np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    if half is None:
        continue
    seen = body.no_return(ranges[int(scan_index)], angle_min, angle_step)
    d = model.step(half, seen, abs(speed))
    out.append((number(row, 't'), d.steering_rad, d.speed_mps, d.red_probability, float(d.stop), speed, float(np.interp(servo, SERVO, ANGLE)), index))
    inputs.append(model.lidar.tensor(seen)[0, 0].copy())
    if len(out) % 60 == 1:
        pictures.append(cv2.cvtColor(model.picture.rgb(half), cv2.COLOR_RGB2BGR))
o = np.array(out)
inputs = np.array(inputs)
moving = o[:, 5] > 0.2
print(f'\n{os.path.basename(session)}: {len(o)} decisions with the dead-man pressed ({int(moving.sum())} while moving faster than 0.2 m/s); half-size frame {half.shape[1]}x{half.shape[0]}')
print(f'model speed: median {np.median(o[moving, 2]):.2f} m/s (5-95 %: {np.percentile(o[moving, 2], 5):.2f}-{np.percentile(o[moving, 2], 95):.2f}); the car really drove median {np.median(o[moving, 5]):.2f} m/s')
real, mine = o[moving, 6], np.degrees(o[moving, 1])
print(f'steering while moving: model median {np.median(mine):+.1f} deg, 5-95 %: {np.percentile(mine, 5):+.1f}..{np.percentile(mine, 95):+.1f}; '
      f'real car {np.median(real):+.1f} deg, {np.percentile(real, 5):+.1f}..{np.percentile(real, 95):+.1f}')
print(f'   correlation model/real {np.corrcoef(mine, real)[0, 1]:+.2f}; same side (both beyond 3 deg): '
      f'{np.mean(np.sign(mine[(np.abs(mine) > 3) & (np.abs(real) > 3)]) == np.sign(real[(np.abs(mine) > 3) & (np.abs(real) > 3)])) * 100:.0f} % of {int(np.sum((np.abs(mine) > 3) & (np.abs(real) > 3)))}')
print(f'red-light guard: probability median {np.median(o[:, 3]):.3f}, 95 %: {np.percentile(o[:, 3], 95):.3f}, max {o[:, 3].max():.3f}; above 0.7 in {int(np.sum(o[:, 3] > 0.7))} decisions; '
      f'"stop" in {int(o[:, 4].sum())} of {len(o)} ({o[:, 4].mean() * 100:.1f} %)')

# LiDAR as the model gets it (360 numbers, 1.0 = no return within max range), against one simulated lap
sim = np.load('/sim/DATA/train_sim/Data--FullLap_Empty/d000/samples.npz')['scan']
sim_inputs = np.array([model.lidar.tensor(s)[0, 0].copy() for s in sim[::4]])
limit = model.lidar.max_range
for name, x in (('real', inputs), ('sim ', sim_inputs)):
    print(f'LiDAR input {name}: no return (1.0) in {np.mean(x >= 0.999) * 100:.0f} % of the numbers, nearer than 0.3 m in {np.mean(x * limit < 0.3) * 100:.1f} %, '
          f'median of the rest {np.median(x[x < 0.999]) * limit:.2f} m')
near_real = np.flatnonzero(np.mean(inputs * limit < 0.3, axis=0) > 0.5)
near_sim = np.flatnonzero(np.mean(sim_inputs * limit < 0.3, axis=0) > 0.5)
blind_real = np.flatnonzero(np.mean(inputs >= 0.999, axis=0) > 0.95)
blind_sim = np.flatnonzero(np.mean(sim_inputs >= 0.999, axis=0) > 0.95)


def spans(bins):
    if len(bins) == 0:
        return 'none'
    parts, start, prev = [], bins[0], bins[0]
    for b in list(bins[1:]) + [None]:
        if b is None or b != prev + 1:
            parts.append(f'{start - 180}..{prev - 180} deg')
            start = b
        prev = b
    return ', '.join(parts)


print(f'bins (raw angle, 0 = rear) that are nearer than 0.3 m in most scans: real {spans(near_real)} | sim {spans(near_sim)}')
print(f'bins that almost never return: real {spans(blind_real)} | sim {spans(blind_sim)}')

# pictures the model saw: real on top, simulated below, and the picture with the highest red-light probability
import zipfile
sim_zip = zipfile.ZipFile('/sim/DATA/train_sim/Data--FullLap_Empty/d000/frames.zip')
sim_pictures = [cv2.imdecode(np.frombuffer(sim_zip.read(f'{i:06d}.jpg'), np.uint8), cv2.IMREAD_COLOR) for i in np.linspace(10, 680, 6).astype(int)]
top = np.hstack(pictures[:6] + [np.zeros_like(pictures[0])] * (6 - len(pictures[:6])))
bottom = np.hstack(sim_pictures)
worst = out[int(np.argmax(o[:, 3]))]
mjpeg.seek(int(frames[int(worst[7])]['offset']))
red = cv2.imdecode(np.frombuffer(mjpeg.read(int(frames[int(worst[7])]['size'])), np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
red = cv2.resize(red, (top.shape[1] // 3, int(red.shape[0] * top.shape[1] / 3 / red.shape[1])))
last = np.zeros((red.shape[0], top.shape[1], 3), np.uint8)
last[:, :red.shape[1]] = red
cv2.putText(last, f'highest red-light probability {worst[3]:.2f} at t = {worst[0]:.1f} s', (red.shape[1] + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
cv2.putText(last, 'top row: real camera as the model sees it (320x180) | middle: simulation training pictures', (red.shape[1] + 20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
cv2.imwrite(png, np.vstack([top, bottom, last]))
print('pictures ->', png)
