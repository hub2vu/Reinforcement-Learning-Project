#!/usr/bin/env python3
"""What one driving session on the car recorded (tools/drive_session.sh): when it drove, how far, what the model
answered, whether the guard saw a red light, how the nodes and the board held up. Also a sheet of the pictures the model saw.

    ./run_clean.sh car exec python3 tools/drive_session_report.py [log/session_<time>]      (default: the last session)
"""
import csv
import math
import os
import sys
import zipfile

import cv2
import numpy as np
from ackermann_msgs.msg import AckermannDriveStamped
from sensor_msgs.msg import Joy
from std_msgs.msg import Float64
from vesc_msgs.msg import VescStateStamped

from clean_msgs.msg import DriveState, VescBridgeState

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset'))
from bag_reader import read_messages  # noqa: E402

ROOT = os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws'))
ERPM_PER_MPS = 4614.0
DEADMAN = (8, 9)
TOPICS = {'/ackermann_cmd': AckermannDriveStamped, '/clean/drive/state': DriveState, '/clean/vesc/state': VescBridgeState,
          '/sensors/core': VescStateStamped, '/commands/motor/duty_cycle': Float64, '/commands/servo/position': Float64, '/joy': Joy}


def runs(times, flags, gap=0.35):
    """[(start, end)] of the stretches where flags is true (samples closer than gap belong together)."""
    out, start, last = [], None, None
    for t, flag in zip(times, flags):
        if flag:
            if start is None or t - last > gap:
                if start is not None:
                    out.append((start, last))
                start = t
            last = t
    if start is not None:
        out.append((start, last))
    return out


def stats(values, unit=''):
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=np.float64)
    return f'median {np.median(v):.1f}{unit}, max {v.max():.1f}{unit}' if len(v) else 'no values'


def main():
    out = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else open(os.path.join(ROOT, 'log', 'session_current')).read().strip()
    drive, bridge, core, cmd, duty, servo, joy = [], [], [], [], [], [], []
    t0 = None
    for topic, stamp, msg in read_messages(os.path.join(out, 'bag'), TOPICS):
        t0 = stamp if t0 is None else t0
        t = (stamp - t0) * 1e-9
        if topic == '/clean/drive/state':
            drive.append((t, msg))
        elif topic == '/clean/vesc/state':
            bridge.append((t, msg))
        elif topic == '/sensors/core':
            core.append((t, float(msg.state.speed) / ERPM_PER_MPS, float(msg.state.voltage_input), float(msg.state.duty_cycle), float(msg.state.current_motor)))
        elif topic == '/ackermann_cmd':
            cmd.append((t, float(msg.drive.speed), float(msg.drive.steering_angle)))
        elif topic == '/commands/motor/duty_cycle':
            duty.append((t, float(msg.data)))
        elif topic == '/commands/servo/position':
            servo.append((t, float(msg.data)))
        elif topic == '/joy':
            joy.append((t, all(len(msg.buttons) > b and msg.buttons[b] for b in DEADMAN)))
    if not drive or not bridge:
        sys.exit(f'{out}: no drive or bridge state in the bag (was the session stopped? tools/drive_session.sh stop)')
    length = max(drive[-1][0], bridge[-1][0])
    print(f'session {os.path.basename(out)}: {length:.0f} s recorded; started with: {open(os.path.join(out, "arguments.txt")).read().strip()}')
    print(f'model {drive[-1][1].model} on {drive[-1][1].backend}')

    # ---- when
    core = np.array(core) if core else np.zeros((0, 5))
    pressed = runs([t for t, _ in joy], [p for _, p in joy])
    print(f'\ndead-man (buttons {DEADMAN[0]}+{DEADMAN[1]}) held {len(pressed)} time(s): ' + ', '.join(f'{a:.1f}-{b:.1f} s' for a, b in pressed[:12]))
    modes = []
    for t, m in drive:
        if not modes or modes[-1][1] != m.mode:
            modes.append((t, m.mode, m.reason))
    print('drive_core modes: ' + ' -> '.join(f'{mode}@{t:.0f}s' + (f'({reason})' if reason and mode not in ('DRIVE', 'HOLD') else '') for t, mode, reason in modes[:30]))
    states = []
    for t, m in bridge:
        if not states or states[-1][1] != m.state:
            states.append((t, m.state))
    print('vesc_bridge states: ' + ' -> '.join(f'{state}@{t:.0f}s' for t, state in states[:30]))

    # ---- the stretches the model drove (bridge RUNNING while drive_core was in DRIVE / RED_STOP)
    driving = runs([t for t, _ in bridge], [m.state == 'RUNNING' and m.armed for _, m in bridge])
    print(f'\ndrove {len(driving)} stretch(es):')
    total = 0.0
    for a, b in driving:
        c = core[(core[:, 0] >= a) & (core[:, 0] <= b)]
        distance = float(np.trapz(np.abs(c[:, 1]), c[:, 0])) if len(c) > 1 else 0.0
        total += distance
        mine = [(t, s, k) for t, s, k in cmd if a <= t <= b]
        states_here = [m for t, m in drive if a <= t <= b]
        phases = {}
        for t, m in bridge:
            if a <= t <= b:
                phases[m.speed_phase] = phases.get(m.speed_phase, 0) + 1
        print(f'  {a:6.1f}-{b:6.1f} s ({b - a:4.1f} s): {distance:5.2f} m, measured speed mean {np.abs(c[:, 1]).mean() if len(c) else 0:.2f} / max {np.abs(c[:, 1]).max() if len(c) else 0:.2f} m/s; '
              f'model asked {np.median([s for _, s, _ in mine]) if mine else 0:.2f} m/s (median), steering {np.degrees(min(k for _, _, k in mine)) if mine else 0:+.0f}..{np.degrees(max(k for _, _, k in mine)) if mine else 0:+.0f} deg; '
              f'modes {sorted({m.mode for m in states_here})}; bridge phases {phases}')
    print(f'  together {total:.2f} m')

    # ---- commands that reached the motor
    if duty:
        d = np.array(duty)
        s = np.array(servo) if servo else np.zeros((0, 2))
        print(f'\nduty sent: max {d[:, 1].max():.3f} (limit 0.09), above 0 in {np.mean(d[:, 1] > 0) * 100:.0f} % of the messages; '
              f'servo {s[:, 1].min():.3f}..{s[:, 1].max():.3f} (0 = full left, 0.455 = centre, 0.94 = full right)')
    track = [(m.target_speed_mps, m.measured_speed_mps) for _, m in bridge if m.speed_phase == 'TRACK' and math.isfinite(m.measured_speed_mps)]
    if track:
        tr = np.array(track)
        print(f'speed loop while tracking ({len(tr)} samples): target mean {tr[:, 0].mean():.2f} m/s, measured mean {tr[:, 1].mean():.2f} m/s, mean difference {np.abs(tr[:, 0] - tr[:, 1]).mean():.3f} m/s')
    timeouts = sum(1 for t, m in bridge if m.state == 'CMD_TIMEOUT' and any(a <= t <= b + 0.5 for a, b in pressed))
    print(f'vesc_bridge CMD_TIMEOUT while the dead-man was held: {timeouts} of {len(bridge)} state messages; largest command age {max(m.cmd_age_s for _, m in bridge if math.isfinite(m.cmd_age_s)) * 1e3:.0f} ms')

    # ---- the model and the guard
    asked = [m for _, m in drive if m.mode in ('DRIVE', 'RED_STOP')]
    red = [(t, m.red_probability) for t, m in drive if math.isfinite(m.red_probability)]
    if asked:
        print(f'\nticks while the model drove: {stats([m.tick_ms_median for m in asked], " ms")} (largest single tick {max(m.tick_ms_max for m in asked):.1f} ms; budget 30); '
              f'parts: picture {np.median([m.picture_ms for m in asked]):.1f} + policy {np.median([m.policy_ms for m in asked]):.1f} + guard {np.median([m.guard_ms for m in asked]):.1f} ms')
        print(f'longest time between two commands {max(m.period_ms_max for _, m in drive if math.isfinite(m.period_ms_max)):.0f} ms; late ticks {drive[-1][1].late_ticks}, stale ticks {drive[-1][1].stale_ticks} of {drive[-1][1].ticks}')
        print(f'inputs when the model saw them: picture {stats([m.camera_age_s * 1e3 for m in asked], " ms")}; scan {stats([m.scan_age_s * 1e3 for m in asked], " ms")}; camera {stats([m.camera_fps for m in asked], " fps")}')
    if red:
        r = np.array(red)
        print(f'red-light guard: probability max {r[:, 1].max():.3f} (at {r[np.argmax(r[:, 1]), 0]:.0f} s), above 0.7 in {int(np.sum(r[:, 1] > 0.7))} of {len(r)} state messages; '
              f'RED_STOP in {sum(1 for _, m in drive if m.mode == "RED_STOP")}')

    # ---- the board
    watch = os.path.join(out, 'watch.csv')
    if os.path.exists(watch):
        with open(watch, newline='') as f:
            rows = list(csv.DictReader(f))

        def column(name, only=None):
            values = []
            for row in rows:
                if only and row.get('mode') not in only:
                    continue
                try:
                    values.append(float(row[name]))
                except (KeyError, ValueError):
                    pass
            return values
        busy = ('DRIVE', 'RED_STOP')
        names = [n for n in (rows[0] if rows else {}) if n.startswith('cpu_') and n not in ('cpu_busiest_core', 'cpu_clock')]
        print('\nboard while the model drove (watch.csv): CPU % of one core - ' + ', '.join(f'{n[4:]} {np.median(column(n, busy)):.0f}' for n in names if column(n, busy))
              + f'; busiest core {stats(column("cpu_busiest_core", busy), " %")}')
        print(f'temperature max {max(column("temperature_c") or [math.nan]):.0f} C, memory free min {min(column("memory_free_mb") or [math.nan]) / 1024:.1f} GB, '
              f'battery min {min([v for v in column("battery_v") if v > 1] or [math.nan]):.1f} V, slowest core clock min {min(column("cpu_clock") or [math.nan]) * 100:.0f} %')
        problems = {}
        for row in rows:
            for problem in filter(None, row.get('problems', '').split(' / ')):
                key = problem.split(':')[0][:60]
                problems[key] = problems.get(key, 0) + 1
        print('watch warnings: ' + (', '.join(f'{k} x{v}' for k, v in sorted(problems.items(), key=lambda kv: -kv[1])[:8]) or 'none'))
    if len(core):
        print(f'battery (VESC): {core[:, 2].min():.1f}..{core[:, 2].max():.1f} V; motor current max {np.abs(core[:, 4]).max():.1f} A')

    # ---- what the model saw
    record = ''
    if os.path.exists(os.path.join(out, 'record_folder.txt')):
        record = open(os.path.join(out, 'record_folder.txt')).read().strip()
    if record and os.path.exists(os.path.join(record, 'samples.npz')):
        s = np.load(os.path.join(record, 'samples.npz'))
        frames = zipfile.ZipFile(os.path.join(record, 'frames.zip'))
        n = len(s['t'])
        moving = s['measured_speed'] > 0.05
        print(f'\nrecord {record}: {n} model steps ({int(moving.sum())} while moving); model steering {np.degrees(s["model_steering"].min()):+.1f}..{np.degrees(s["model_steering"].max()):+.1f} deg, '
              f'model speed {s["model_speed"].min():.2f}..{s["model_speed"].max():.2f} m/s; red probability max {s["red_probability"].max():.3f}; guard stop in {int(s["stop"].sum())} steps')
        picks = list(np.flatnonzero(moving)[np.linspace(0, max(0, int(moving.sum()) - 1), 10).astype(int)]) if moving.any() else list(np.linspace(0, n - 1, 10).astype(int))
        picks += [int(np.argmax(s['red_probability'])), n - 1]
        tiles = []
        for i in picks:
            tile = cv2.imdecode(np.frombuffer(frames.read(f'{i:06d}.jpg'), np.uint8), cv2.IMREAD_COLOR)
            label = f't{s["t"][i]:.0f} {np.degrees(s["model_steering"][i]):+.0f}deg {s["measured_speed"][i]:.2f}m/s red{s["red_probability"][i]:.2f}'
            cv2.putText(tile, label, (4, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
            cv2.putText(tile, label, (4, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            tiles.append(tile)
        sheet = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, 12, 4)])
        cv2.imwrite(os.path.join(out, 'seen.png'), sheet)
        print(f'pictures the model saw (10 while moving, the one with the highest red probability, the last): {os.path.join(out, "seen.png")}')


if __name__ == '__main__':
    main()
