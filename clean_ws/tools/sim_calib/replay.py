#!/usr/bin/env python3
"""Replay the duty (and servo) recorded on the real car into the Unity car and compare the responses.

    ./run_clean.sh sim exec python3 tools/sim_calib/replay.py <session folder> --list
    ./run_clean.sh sim exec python3 tools/sim_calib/replay.py <session folder> --segment 3

A segment is one drive from standstill to standstill found in the recording. The recorded duty is sent to
/commands/motor/duty_cycle with its original timing; the Unity speed comes back on /sensors/core and is put
next to the speed the real car had. By default the steering is held straight (the Unity track is not the real
track); --steering replays the recorded servo too (needs open space in Unity) and also compares the yaw rate
(/oak/imu/data against the recorded IMU).

The real speed reading is not usable everywhere: the VESC reports 0 for single samples, and loses the speed
below about 0.25 m/s once the duty is 0. Those samples are left out of the error numbers (column real_ok = 0).

Needs: Unity playing and connected, tools/sim_start.sh arm:=false running (vesc_bridge must NOT publish
commands while this tool does). No dead-man is involved: the tool talks to unity_vesc directly.
Output: log/sim_calib/<session>_seg<N>.csv (+ .png when matplotlib is installed) and a summary on screen.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

SERVO_CENTER = 0.455
LEAD_IN = 0.3            # seconds replayed before the duty first leaves 0
LOST_BELOW = 0.25        # m/s: at duty 0 the VESC speed reading is not trusted below this


def column(path, *names):
    rows = list(csv.DictReader(open(path)))
    return [np.array([float(r[n]) for r in rows]) for n in names]


def median_filter(x, width=5):
    half = width // 2
    padded = np.concatenate([np.full(half, x[0]), x, np.full(half, x[-1])])
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, width), axis=1)


def find_segments(t, duty, speed, min_seconds=2.0):
    """Drives from standstill to standstill: duty leaves 0 ... until duty is back at 0 and the car has stopped.
    `speed` must be the median-filtered reading (single-sample zeros would fake a standstill)."""
    segments, i, n = [], 0, len(t)
    while i < n:
        before = (t >= t[i] - 0.4) & (t < t[i])
        stood_still = not before.any() or (np.max(np.abs(speed[before])) < 0.05 and np.max(np.abs(duty[before])) <= 0.005)
        if abs(duty[i]) > 0.005 and stood_still:
            j = i
            while j < n - 1 and not (abs(duty[j]) <= 0.005 and abs(speed[j]) < 0.03 and t[j] - t[i] > 0.5):
                j += 1
            if t[j] - t[i] >= min_seconds:
                distance = float(np.sum(speed[i:j] * np.diff(t[i:j + 1])))
                segments.append(dict(start=float(t[i]) - LEAD_IN, end=float(t[j]) + 1.0, distance=distance,
                                     top=float(np.max(np.abs(speed[i:j]))), reverse=bool(np.min(duty[i:j]) < -0.005)))
            i = j
        i += 1
    return segments


def best_lag(t, reference, other, valid, lags=np.arange(-0.1, 0.401, 0.01)):
    """How much later `other` does what `reference` does: the shift with the smallest RMSE. Returns (lag, rmse)."""
    scores = []
    for lag in lags:
        shifted = np.interp(t + lag, t, other)
        scores.append(float(np.sqrt(np.mean((shifted[valid] - reference[valid]) ** 2))))
    k = int(np.argmin(scores))
    return float(lags[k]), scores[k]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('session', help='folder made by tools/dataset/convert_recording.py')
    parser.add_argument('--list', action='store_true', help='only list the segments of the recording')
    parser.add_argument('--segment', type=int, help='segment number from --list')
    parser.add_argument('--start', type=float, help='instead of --segment: start time [s] in the recording')
    parser.add_argument('--duration', type=float, default=10.0, help='with --start: seconds to replay')
    parser.add_argument('--steering', action='store_true', help='also replay the recorded servo (default: straight)')
    args = parser.parse_args()
    session = os.path.abspath(os.path.expanduser(args.session))
    vt, vduty, vraw = column(os.path.join(session, 'vesc.csv'), 't', 'duty_cycle', 'speed_mps')
    vspeed = median_filter(vraw)
    dt_, dduty = column(os.path.join(session, 'duty.csv'), 't', 'duty')
    st_, sservo = column(os.path.join(session, 'servo.csv'), 't', 'servo')
    segments = find_segments(vt, vduty, vspeed)
    if args.list or (args.segment is None and args.start is None):
        print(f'{os.path.basename(session)}: {len(segments)} drive segments (standstill to standstill)')
        print('   no  start[s]  length[s]  distance[m]  top speed[m/s]')
        for k, s in enumerate(segments):
            print(f'  {k:3d}  {s["start"]:8.1f}  {s["end"] - s["start"]:9.1f}  {s["distance"]:11.2f}  {s["top"]:14.2f}'
                  + ('   (has reverse)' if s['reverse'] else ''))
        print('replay one with --segment <no>. Straight replay needs that much free road ahead of the Unity car.')
        return 0
    if args.segment is not None:
        if not 0 <= args.segment < len(segments):
            sys.exit(f'segment must be 0..{len(segments) - 1}')
        start, end, label = segments[args.segment]['start'], segments[args.segment]['end'], f'seg{args.segment}'
    else:
        start, end, label = args.start, args.start + args.duration, f't{args.start:.0f}'
    length = end - start

    import rclpy
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Float64
    from vesc_msgs.msg import VescStateStamped
    rclpy.init()
    node = rclpy.create_node('sim_calib_replay')
    duty_pub = node.create_publisher(Float64, '/commands/motor/duty_cycle', 10)
    servo_pub = node.create_publisher(Float64, '/commands/servo/position', 10)
    received, gyro = [], []
    node.create_subscription(VescStateStamped, '/sensors/core',
                             lambda m: received.append((time.monotonic(), m.state.speed / 4614.0)), 50)
    node.create_subscription(Imu, '/oak/imu/data', lambda m: gyro.append((time.monotonic(), -m.angular_velocity.y)), 100)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
    others = node.count_publishers('/commands/motor/duty_cycle') - 1
    if others > 0:
        sys.exit('another node publishes /commands/motor/duty_cycle (vesc_bridge armed?). '
                 'Restart the simulation with: tools/sim_start.sh arm:=false')
    if node.count_subscribers('/commands/motor/duty_cycle') == 0 or not received:
        sys.exit('unity_vesc is not running or Unity sends no data (start tools/sim_start.sh arm:=false, press Play and Connect)')
    if abs(received[-1][1]) > 0.05:
        sys.exit(f'the Unity car is moving ({received[-1][1]:.2f} m/s); it must stand still before a replay')
    gyro_rest = float(np.mean([w for _, w in gyro])) if gyro else 0.0

    print(f'replaying {os.path.basename(session)} {label}: {length:.1f} s from t={start:.1f} s, '
          f'steering {"recorded" if args.steering else "straight"}', flush=True)
    received.clear()
    gyro.clear()
    t0 = time.monotonic()
    while True:
        now = time.monotonic() - t0
        if now >= length:
            break
        rec_t = start + now
        duty = float(dduty[max(0, np.searchsorted(dt_, rec_t, side='right') - 1)]) if rec_t >= dt_[0] else 0.0
        servo = float(sservo[max(0, np.searchsorted(st_, rec_t, side='right') - 1)]) if args.steering else SERVO_CENTER
        duty_pub.publish(Float64(data=duty))
        servo_pub.publish(Float64(data=servo))
        rclpy.spin_once(node, timeout_sec=0.005)
        time.sleep(max(0.0, 0.01 - (time.monotonic() - t0 - now)))        # 100 Hz
    for _ in range(50):                                                    # leave the car stopped and straight
        duty_pub.publish(Float64(data=0.0))
        servo_pub.publish(Float64(data=SERVO_CENTER))
        rclpy.spin_once(node, timeout_sec=0.02)
    sim_t = np.array([t - t0 for t, _ in received])
    sim_v = np.array([v for _, v in received])
    gyro_t = np.array([t - t0 for t, _ in gyro])
    gyro_w = np.array([w for _, w in gyro]) - gyro_rest
    node.destroy_node()
    rclpy.try_shutdown()
    if len(sim_t) < 10:
        sys.exit('no /sensors/core received during the replay')

    window = (vt >= start) & (vt <= end)
    t = vt[window] - start
    real, duty = vspeed[window], vduty[window]
    real_ok = ~((np.abs(duty) <= 0.005) & (np.abs(real) < LOST_BELOW)) | (t < LEAD_IN)
    sim = np.interp(t, sim_t, sim_v)
    error = (sim - real)[real_ok]
    step = np.diff(t, append=t[-1])
    lag, lag_rmse = best_lag(t, real, sim, real_ok)
    updates = int(np.count_nonzero(np.diff(sim_v))) / max(sim_t[-1] - sim_t[0], 1e-6)
    print(f'  speed (Unity - real): RMSE {np.sqrt(np.mean(error ** 2)):.3f} m/s, mean {np.mean(error):+.3f} m/s'
          f'   [{100 * np.mean(real_ok):.0f} % of the samples have a usable real reading]')
    print(f'  speed timing: Unity is {1000 * lag:+.0f} ms behind the real car (RMSE {lag_rmse:.3f} m/s once shifted)')
    print(f'  top speed: real {np.max(np.abs(real)):.2f}, Unity {np.max(np.abs(sim)):.2f} m/s')
    print(f'  distance while the real reading is usable: real {np.sum((real * step)[real_ok]):.2f}, '
          f'Unity {np.sum((sim * step)[real_ok]):.2f} m')
    print(f'  Unity speed updates: {updates:.0f} per second')
    columns = [np.round(t, 3), duty, np.round(real, 4), real_ok.astype(int), np.round(sim, 4)]
    header = ['t', 'duty', 'real_speed_mps', 'real_ok', 'sim_speed_mps']
    real_yaw = sim_yaw = None
    if args.steering and len(gyro_t) > 10:
        it, gy = column(os.path.join(session, 'imu.csv'), 't', 'gyro_y')
        bias = float(np.median(gy[:400]))                       # the recording starts at rest
        smooth = np.convolve(-(gy - bias), np.ones(5) / 5, mode='same')
        real_yaw = np.interp(t + start, it, smooth)
        sim_yaw = np.interp(t, gyro_t, gyro_w)
        moving = np.abs(real) > 0.3
        if moving.sum() > 20:
            yaw_lag, yaw_rmse = best_lag(t, real_yaw, sim_yaw, moving)
            print(f'  yaw rate (Unity - real) above 0.3 m/s: RMSE {np.sqrt(np.mean((sim_yaw - real_yaw)[moving] ** 2)):.3f} rad/s')
            print(f'  yaw timing: Unity is {1000 * yaw_lag:+.0f} ms behind the real car (RMSE {yaw_rmse:.3f} rad/s once shifted)')
        columns += [np.round(real_yaw, 4), np.round(sim_yaw, 4)]
        header += ['real_yaw_radps', 'sim_yaw_radps']

    out_dir = os.path.join(os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws')), 'log', 'sim_calib')
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'{os.path.basename(session)}_{label}' + ('_steer' if args.steering else ''))
    with open(base + '.csv', 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(zip(*columns))
    print(f'  saved {base}.csv')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rows = 3 if real_yaw is not None else 2
        fig, axes = plt.subplots(rows, 1, figsize=(10, 3 * rows), sharex=True)
        axes[0].plot(t, np.where(real_ok, real, np.nan), label='real car (usable reading)')
        axes[0].plot(t, np.where(real_ok, np.nan, real), ':', color='gray', label='real reading not usable')
        axes[0].plot(t, sim, label='Unity')
        axes[0].set_ylabel('speed [m/s]'); axes[0].legend(); axes[0].grid(True)
        axes[1].plot(t, duty); axes[1].set_ylabel('duty'); axes[1].grid(True)
        if real_yaw is not None:
            axes[2].plot(t, real_yaw, label='real car'); axes[2].plot(t, sim_yaw, label='Unity')
            axes[2].set_ylabel('yaw rate [rad/s]'); axes[2].legend(); axes[2].grid(True)
        axes[-1].set_xlabel('time [s]')
        fig.tight_layout(); fig.savefig(base + '.png', dpi=110)
        print(f'  saved {base}.png')
    except ImportError:
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
