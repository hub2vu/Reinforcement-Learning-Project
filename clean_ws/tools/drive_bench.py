#!/usr/bin/env python3
"""Can this computer run the driving model? No ROS, no camera, no car needed.

    ./run_clean.sh <car|sim> bench [--model p_core_no_distill] [--providers CPUExecutionProvider] [--threads 1] [--seconds 20]
                                   [--no-fp16]   (TensorRT in full precision, when half precision changes the answers)

It runs the very code drive_core runs (clean_drive/drive_core/model.py) on the recorded inputs of models/<name>/check.npz:

  1. answers   every step's steering, speed and red-light decision against what the PC gave at export
               (another CPU, a GPU or TensorRT FP16 may differ a little; a different red-light decision is an error)
  2. paced     one step every 100 ms for --seconds, as in a drive, on frames as the car's camera gives them
               (640x360, not yet through JPEG): time per step and its parts, late steps, and how much of one CPU
               core this process used. This is the number that counts: between two steps the CPU slows its clock
               down and caches go cold, so a step takes longer than back to back.
  3. flat out  steps back to back: the shortest a step can take here = how much room there is
  4. picture   what the resize to 320x180 and the JPEG round trip (as in training) each cost

The verdict compares the paced step with the budget of docs/ARCHITECTURE.md 1.2: a tick should take at most 30 % of
its period (30 ms at 10 Hz). On a Jetson the board's state is printed too (power mode, CPU clock, temperatures).
"""
import argparse
import glob
import os
import subprocess
import sys
import time

import numpy as np

from clean_drive.drive_core import model as models

BUDGET_SHARE = 0.30


def cpu_seconds():
    t = os.times()
    return t.user + t.system


def rss_mb():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024.0
    return float('nan')


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ''


def board():
    """What says how fast this board is allowed to run right now (all optional: a PC has none of it)."""
    lines = []
    name = read('/proc/device-tree/model').replace('\0', '')
    if name:
        lines.append(f'board: {name}')
    try:
        mode = subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        if mode:
            lines.append('power mode (nvpmodel -q): ' + ' / '.join(part.strip() for part in mode))
    except (OSError, subprocess.SubprocessError):
        pass
    clocks = []
    for cpu in sorted(glob.glob('/sys/devices/system/cpu/cpu[0-9]*')):
        now, top = read(f'{cpu}/cpufreq/scaling_cur_freq'), read(f'{cpu}/cpufreq/cpuinfo_max_freq')
        if now and top:
            clocks.append(f'{int(now) // 1000}/{int(top) // 1000}')
    if clocks:
        lines.append(f'CPU clocks now/max [MHz]: {" ".join(clocks)}  ({os.cpu_count()} cores online: {read("/sys/devices/system/cpu/online")})')
    governor = read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')
    if governor:
        lines.append(f'CPU governor: {governor}')
    lines.append(temperatures())
    return [line for line in lines if line]


def temperatures():
    hot = []
    for zone in sorted(glob.glob('/sys/class/thermal/thermal_zone*')):
        kind, value = read(f'{zone}/type'), read(f'{zone}/temp')
        if kind and value.lstrip('-').isdigit() and int(value) > 0:
            hot.append(f'{kind} {int(value) / 1000.0:.0f}')
    return 'temperatures [C]: ' + ', '.join(hot) if hot else ''


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    return f'median {np.median(v):6.2f}  95 % {np.percentile(v, 95):6.2f}  max {v.max():6.2f} ms'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    root = os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws'))
    parser.add_argument('--model', default='p_core_no_distill', help='folder under models/')
    parser.add_argument('--models-dir', default=os.path.join(root, 'models'))
    parser.add_argument('--providers', nargs='+', default=['CPUExecutionProvider'])
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--seconds', type=float, default=20.0, help='length of the paced run')
    parser.add_argument('--rate', type=float, default=10.0)
    parser.add_argument('--no-jpeg', action='store_true', help='time the steps without the JPEG round trip (drive_core: jpeg_as_trained false)')
    parser.add_argument('--no-fp16', action='store_true', help='TensorRT engine in full precision (drive_core: fp16:=false)')
    args = parser.parse_args()
    folder = os.path.join(args.models_dir, args.model)

    for line in board():
        print(f'[bench] {line}')
    started = time.perf_counter()
    model = models.load(folder, providers=args.providers, threads=args.threads, tensorrt_fp16=not args.no_fp16)
    loaded = time.perf_counter() - started
    warm = model.warm_up()
    print(f'[bench] {model.name} ({model.spec.get("parameters", 0):,} parameters) on {model.backend}: '
          f'loaded in {loaded:.1f} s, a warm step {warm:.1f} ms, memory of this process {rss_mb():.0f} MB')
    with np.load(os.path.join(folder, 'check.npz')) as check:
        frames, ranges, speeds = check['frame_bgr'], check['ranges_m'], check['speed_mps']
        # the yaw rate of every step, for a model that takes it (others ignore it)
        turning = check['yaw_rate_radps'] if 'yaw_rate_radps' in check.files else np.zeros(len(frames), np.float32)
        want = {key: check[key] for key in ('steering_rad', 'speed_out_mps', 'stop', 'red_probability')}
    n = len(frames)

    # 1. answers
    model.reset()
    got = [model.step(frames[i], ranges[i], float(speeds[i]), float(turning[i])) for i in range(n)]
    steering = np.abs(np.array([d.steering_rad for d in got]) - want['steering_rad']).max()
    speed = np.abs(np.array([d.speed_mps for d in got]) - want['speed_out_mps']).max()
    probability = np.abs(np.array([d.red_probability for d in got]) - want['red_probability']).max()
    stops_differ = int(np.sum(np.array([d.stop for d in got]) != want['stop']))
    same = steering <= np.radians(0.5) and speed <= 0.02 and stops_differ == 0
    print(f'[bench] 1 answers on {n} recorded steps ({int(want["stop"].sum())} of them at a red light): steering differs from the PC by at most '
          f'{np.degrees(steering):.4f} deg, speed {speed:.4f} m/s, red probability {probability:.4f}, red-light decisions different: {stops_differ}'
          f'  -> {"SAME" if same else "DIFFERENT (tolerance 0.5 deg, 0.02 m/s, 0 decisions)"}')

    # from here on the frames are what the car's camera gives: twice the model's size, not yet through JPEG
    import cv2
    width, height = model.picture.size
    frames = [cv2.resize(frame, (width * 2, height * 2), interpolation=cv2.INTER_LINEAR) for frame in frames]
    quality = 0 if args.no_jpeg else int(model.spec['picture'].get('jpeg_quality', 0))
    model.picture.jpeg_quality = quality
    model.warm_up()

    # 2. paced, as in a drive
    period = 1.0 / args.rate
    steps = max(10, int(args.seconds * args.rate))
    model.reset()
    took, parts, late = [], [], 0
    cpu0, t0 = cpu_seconds(), time.monotonic()
    due = t0
    for i in range(steps):
        pause = due - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        elif pause < -0.5 * period:
            late += 1
        a = time.perf_counter()
        d = model.step(frames[i % n], ranges[i % n], float(speeds[i % n]), float(turning[i % n]))
        took.append((time.perf_counter() - a) * 1e3)
        parts.append((d.picture_ms, d.policy_ms, d.guard_ms))
        due += period
    wall = time.monotonic() - t0
    cpu = (cpu_seconds() - cpu0) / wall * 100.0
    parts = np.array(parts)
    paced = float(np.percentile(took, 95))
    print(f'[bench] 2 paced, {steps} steps at {args.rate:g} per second:')
    print(f'[bench]     whole step   {stats(took)}   late steps: {late}')
    for index, name in enumerate(('picture', 'policy', 'guard')):
        print(f'[bench]     {name:12s} {stats(parts[:, index])}')
    print(f'[bench]     this process used {cpu:.1f} % of one CPU core')

    # 3. flat out
    model.reset()
    flat = []
    for i in range(max(30, min(200, int(3000.0 / max(1.0, np.median(took)))))):
        a = time.perf_counter()
        model.step(frames[i % n], ranges[i % n], float(speeds[i % n]), float(turning[i % n]))
        flat.append((time.perf_counter() - a) * 1e3)
    print(f'[bench] 3 flat out, {len(flat)} steps back to back: {stats(flat)}  (at most {1e3 / np.median(flat):.0f} steps per second)')

    # 4. the two parts of "picture": {2w}x{2h} -> {w}x{h}, and the JPEG round trip the training pictures went through
    part = {}
    for name, q in (('resize', 0), ('resize + JPEG', quality)):
        model.picture.jpeg_quality = q
        part[name] = []
        for i in range(200):
            a = time.perf_counter()
            model.picture.rgb(frames[i % n])
            part[name].append((time.perf_counter() - a) * 1e3)
    model.picture.jpeg_quality = quality
    print(f'[bench] 4 picture parts, {width * 2}x{height * 2} -> {width}x{height}: resize alone {np.median(part["resize"]):.2f} ms'
          + (f', with the JPEG round trip (quality {quality}) {np.median(part["resize + JPEG"]):.2f} ms' if quality else ', JPEG round trip off (--no-jpeg)'))

    budget = BUDGET_SHARE * period * 1e3
    whole = paced
    print(f'[bench] verdict: a step takes {whole:.1f} ms here (95 % of the paced steps); the budget is {budget:.0f} ms '
          f'({BUDGET_SHARE * 100:.0f} % of the {period * 1e3:.0f} ms period), the period itself {period * 1e3:.0f} ms')
    if not same:
        print('[bench]   -> NOT OK: the answers differ from the PC. Do not drive with this setup.')
    elif whole <= budget and late == 0:
        print(f'[bench]   -> OK: {whole / budget * 100:.0f} % of the budget, {whole / (period * 1e3) * 100:.0f} % of the period')
    elif whole <= 0.6 * period * 1e3 and late == 0:
        print('[bench]   -> RUNS, but over the budget: little room for the rest of the tick and for a busy moment. '
              'Faster: another provider (GPU), more --threads, or a smaller model.')
    else:
        print('[bench]   -> TOO SLOW for this rate: commands would be late and vesc_bridge would stop the car (CMD_TIMEOUT).')
    hot = temperatures()
    if hot:
        print(f'[bench] after the runs: {hot}')
    return 0 if same else 1


if __name__ == '__main__':
    sys.exit(main())
