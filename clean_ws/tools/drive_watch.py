#!/usr/bin/env python3
"""What to look at while the model drives: one line a second, a warning when something is off, a CSV for afterwards.

    ./run_clean.sh <car|sim> watch [--seconds 0] [--no-csv]          (Ctrl+C ends it and prints the worst values)

Per second it reads
  /clean/drive/state   drive_core: mode, command, time per tick, late and stale ticks, camera fps and age   (2 Hz)
  /clean/vesc/state    vesc_bridge: RUNNING / DEADMAN / CMD_TIMEOUT ..., command age, measured speed, duty  (10 Hz, every message)
  /sensors/core        battery voltage                                                                     (the newest only)
  /proc, /sys          CPU of every clean_ws process, the busiest core, free memory, temperatures, CPU clock, GPU load

and warns (lines starting with !!) when a number leaves its limit - the limits are the LIMITS table below.

Its own cost is in every line (`watch x %` of one core): it has no callbacks, it takes what has arrived once a second
(subscriptions on a node that is never spun) and reads a few small files. It adds no subscriber to a sensor topic
except /sensors/core, of which it takes one message a second.
"""
import argparse
import csv
import glob
import math
import os
import sys
import time

import rclpy
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from clean_msgs.msg import DriveState, VescBridgeState
from vesc_msgs.msg import VescStateStamped

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perf_probe import TICK, proc_times  # noqa: E402

PROCS = (r'drive_core|vesc_bridge|sllidar_node|vesc_driver_node|joy_node|camera_node|estop_keyboard|drive_watch|bag record|'
         r'unity_vesc|sim_(lidar|oak|vesc|joystick)|receiver\.py')
LIMITS = {                       # name: (limit, what it means when crossed)
    'tick_ms_max':     (30.0,  'a tick took more than 30 % of the 100 ms period'),
    'period_ms_max':   (150.0, 'a command went out more than half a period late (200 ms = vesc_bridge stops the car)'),
    'camera_fps_min':  (25.0,  'the camera delivers fewer than 25 pictures a second'),
    'camera_age_ms':   (100.0, 'the picture was older than 100 ms when the model saw it'),
    'scan_age_ms':     (120.0, 'the scan was older than 120 ms when the model saw it (on the car 59-92 ms is normal: a sweep takes 33 ms)'),
    'process_cpu':     (85.0,  'a process uses almost a whole core: it cannot go faster'),
    'core_busy':       (95.0,  'one CPU core is full'),
    'memory_free_mb':  (400.0, 'less than 400 MB of memory left'),
    'temperature_c':   (80.0,  'hotter than 80 C: the board slows itself down soon'),
    'battery_v_min':   (10.5,  'battery below 10.5 V (3 cells: 3.5 V per cell)'),
}
RESCAN = 5                       # [s] between two looks at all processes (to find nodes started after the watch)
QUEUE = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=20, reliability=ReliabilityPolicy.BEST_EFFORT,
                   durability=DurabilityPolicy.VOLATILE)
LATEST = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                    durability=DurabilityPolicy.VOLATILE)
GPU_LOAD_FILES = ('/sys/devices/gpu.0/load', '/sys/devices/platform/gpu.0/load', '/sys/devices/platform/bus@0/*.gpu/load',
                  '/sys/devices/platform/*.gpu/load', '/sys/devices/*.gpu/load', '/sys/devices/platform/*.ga10b/load',
                  '/sys/devices/*.ga10b/load', '/sys/class/devfreq/*/device/load')      # Jetson: 0..1000 (place differs by JetPack)


def waiting(subscription):
    """Every message that has arrived since the last call, oldest first (no callback: see drive_core/node.py newest())."""
    out = []
    while True:
        with subscription.handle:
            taken = subscription.handle.take_message(subscription.msg_type, subscription.raw)
        if taken is None:
            return out
        out.append(taken[0])


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ''


def core_times():
    """Per core: busy clock ticks so far (everything but idle and iowait) from /proc/stat.
    The busy share of a window is taken against the wall clock, not against the core's own total: on the Jetson a
    sleeping core's idle time is booked late, and "busy / own total" over one second showed 99 % for a core that
    was 20 % busy (measured 2026-11-30)."""
    out = {}
    with open('/proc/stat') as f:
        for line in f:
            if line.startswith('cpu') and line[3].isdigit():
                name, *values = line.split()
                values = [int(v) for v in values]
                out[name] = sum(values[:8]) - values[3] - values[4]
    return out


def process_ticks(pid):
    """CPU clock ticks one process has used so far, None when it is gone."""
    try:
        with open(f'/proc/{pid}/stat') as f:
            fields = f.read().rsplit(')', 1)[1].split()
        return int(fields[11]) + int(fields[12])
    except (OSError, IndexError, ValueError):
        return None


def memory_free_mb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1024.0
    return math.nan


def hottest():
    best = (math.nan, '')
    for zone in glob.glob('/sys/class/thermal/thermal_zone*'):
        value = read(f'{zone}/temp')
        if value.lstrip('-').isdigit() and int(value) > 0 and not (int(value) / 1000.0 <= best[0]):
            best = (int(value) / 1000.0, read(f'{zone}/type'))
    return best


def cpu_clock_share():
    """Slowest core's clock as a share of its maximum (1.0 = full speed), NaN where the system does not tell."""
    shares = []
    for cpu in glob.glob('/sys/devices/system/cpu/cpu[0-9]*/cpufreq'):
        now, top = read(f'{cpu}/scaling_cur_freq'), read(f'{cpu}/cpuinfo_max_freq')
        if now.isdigit() and top.isdigit() and int(top) > 0:
            shares.append(int(now) / int(top))
    return min(shares) if shares else math.nan


def gpu_load():
    for pattern in GPU_LOAD_FILES:
        for path in glob.glob(pattern):
            value = read(path)
            if value.isdigit():
                return int(value) / 10.0
    return math.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--profile', choices=('car', 'sim'), default='sim')
    parser.add_argument('--seconds', type=float, default=0.0, help='0 = until Ctrl+C')
    parser.add_argument('--no-csv', action='store_true')
    parser.add_argument('--csv-file', default='', help='where the CSV goes (default: log/drive_watch_<profile>_<time>.csv)')
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node('clean_drive_watch', start_parameter_services=False, enable_rosout=False)       # never spun
    drive_sub = node.create_subscription(DriveState, '/clean/drive/state', lambda m: None, QUEUE)
    bridge_sub = node.create_subscription(VescBridgeState, '/clean/vesc/state', lambda m: None, QUEUE)
    core_sub = node.create_subscription(VescStateStamped, '/sensors/core', lambda m: None, LATEST)

    root = os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws'))
    out_file = writer = None
    if not args.no_csv:
        os.makedirs(os.path.join(root, 'log'), exist_ok=True)
        path = args.csv_file or os.path.join(root, 'log', f'drive_watch_{args.profile}_{time.strftime("%Y%m%d_%H%M%S")}.csv')
        out_file = open(path, 'w', newline='')
        writer = csv.writer(out_file)
        print(f'[watch] every second also goes to {path}')
    print('[watch] limits: ' + '; '.join(f'{name} {limit:g}' for name, (limit, _) in LIMITS.items()))

    drive = bridge = None
    volts = math.nan
    last = {'late': None, 'stale': None}
    driving_seconds = 0
    worst = {}
    warnings = 0
    own = []
    columns = None
    # which processes to look at is found by reading every process (costly: 4 % of a Jetson core when done each second),
    # so that is done every RESCAN seconds; in between only the known ones are read
    names = {pid: name for pid, (name, _ticks, _rss, _cmd) in proc_times(PROCS).items()}
    procs0 = {pid: process_ticks(pid) for pid in names}
    cores0, t0 = core_times(), time.monotonic()
    seconds = 0
    end = t0 + args.seconds if args.seconds > 0 else math.inf
    try:
        # rclpy.ok(): rclpy takes SIGINT and SIGTERM for itself and only shuts its context down. Without this test a watch
        # started in the background (where Ctrl+C never arrives as KeyboardInterrupt) ran on after `kill` (2026-11-30)
        while rclpy.ok() and time.monotonic() < end:
            time.sleep(max(0.0, 1.0 - (time.monotonic() - t0) % 1.0))
            now = time.monotonic()
            drives, bridges, cores = waiting(drive_sub), waiting(bridge_sub), waiting(core_sub)
            if drives:
                drive = drives[-1]
            if bridges:
                bridge = bridges[-1]
            if cores:
                volts = float(cores[-1].state.voltage_input)
            seconds += 1
            if seconds % RESCAN == 0:
                for pid, (name, ticks, _rss, _cmd) in proc_times(PROCS).items():
                    if pid not in names:
                        names[pid] = name
                        procs0[pid] = ticks             # counts from now on
            procs1, cores1 = {pid: process_ticks(pid) for pid in names}, core_times()
            window = now - t0
            cpu = {}
            for pid, ticks in procs1.items():
                if ticks is None:
                    del names[pid]                      # the process has ended
                elif procs0.get(pid) is not None:
                    cpu[names[pid]] = cpu.get(names[pid], 0.0) + (ticks - procs0[pid]) / TICK / window * 100.0
            busiest = max(((cores1[c] - cores0[c]) / TICK / window * 100.0 for c in cores1 if c in cores0), default=math.nan)
            procs0, cores0, t0 = {pid: ticks for pid, ticks in procs1.items() if ticks is not None}, cores1, now
            free, (hot, hot_name), clock, gpu = memory_free_mb(), hottest(), cpu_clock_share(), gpu_load()
            own.append(cpu.get('drive_watch', 0.0))

            row = {'time': time.strftime('%H:%M:%S')}
            problems = []
            if drive is None:
                row.update(mode='(no /clean/drive/state)')
            else:
                tick_max = max((m.tick_ms_max for m in drives), default=drive.tick_ms_max)
                period_max = max((m.period_ms_max for m in drives), default=drive.period_ms_max)
                row.update(mode=drive.mode, cmd_speed=drive.cmd_speed_mps, cmd_steer_deg=math.degrees(drive.cmd_steer_rad),
                           measured=drive.measured_speed_mps, red_p=drive.red_probability, tick_ms=drive.tick_ms_median, tick_ms_max=tick_max,
                           picture_ms=drive.picture_ms, policy_ms=drive.policy_ms, guard_ms=drive.guard_ms, period_ms_max=period_max,
                           late=drive.late_ticks, stale=drive.stale_ticks, camera_fps=drive.camera_fps,
                           camera_age_ms=drive.camera_age_s * 1e3, scan_age_ms=drive.scan_age_s * 1e3)
                if not drives:
                    problems.append('no new /clean/drive/state this second: drive_core hangs or has ended')
                if tick_max > LIMITS['tick_ms_max'][0]:
                    problems.append(f'tick {tick_max:.0f} ms: {LIMITS["tick_ms_max"][1]}')
                if period_max > LIMITS['period_ms_max'][0]:
                    problems.append(f'period {period_max:.0f} ms: {LIMITS["period_ms_max"][1]}')
                for key, counter in (('late', drive.late_ticks), ('stale', drive.stale_ticks)):
                    if last[key] is not None and counter > last[key]:
                        problems.append(f'{counter - last[key]} more {key} tick(s)')
                    last[key] = counter
                driving_seconds = driving_seconds + 1 if drive.mode in ('DRIVE', 'RED_STOP') else 0
                if driving_seconds > 2:                              # the first two seconds of a drive are start-up
                    if drive.camera_fps < LIMITS['camera_fps_min'][0]:
                        problems.append(f'camera {drive.camera_fps:.0f} fps: {LIMITS["camera_fps_min"][1]}')
                    if drive.camera_age_s * 1e3 > LIMITS['camera_age_ms'][0]:
                        problems.append(f'picture {drive.camera_age_s * 1e3:.0f} ms old: {LIMITS["camera_age_ms"][1]}')
                    if drive.scan_age_s * 1e3 > LIMITS['scan_age_ms'][0]:
                        problems.append(f'scan {drive.scan_age_s * 1e3:.0f} ms old: {LIMITS["scan_age_ms"][1]}')
                if drive.mode in ('STALE', 'FAULT'):
                    problems.append(f'{drive.mode}: {drive.reason}')
            if bridge is None:
                row.update(bridge='(no /clean/vesc/state)')
            else:
                timeouts = sum(1 for m in bridges if m.state == 'CMD_TIMEOUT')
                row.update(bridge=bridge.state, armed=int(bridge.armed), cmd_age_ms=max((m.cmd_age_s for m in bridges), default=bridge.cmd_age_s) * 1e3,
                           target=bridge.target_speed_mps, bridge_measured=bridge.measured_speed_mps, phase=bridge.speed_phase,
                           duty=bridge.duty, servo=bridge.servo, timeouts=timeouts)
                if timeouts and drive is not None and drive.mode in ('DRIVE', 'RED_STOP'):
                    problems.append(f'vesc_bridge was in CMD_TIMEOUT {timeouts} time(s) while the model drove: commands arrive late')
                if any(m.speed_phase == 'FF_ONLY' for m in bridges):
                    problems.append('vesc_bridge FF_ONLY: no fresh /sensors/core, the speed is not controlled')
                if any(m.speed_phase == 'LAUNCH_FAIL' for m in bridges) and bridge.armed:
                    problems.append('vesc_bridge LAUNCH_FAIL: the car did not start moving')
            row.update(battery_v=volts, cpu_busiest_core=busiest, memory_free_mb=free, temperature_c=hot, cpu_clock=clock, gpu_load=gpu,
                       **{f'cpu_{name}': value for name, value in sorted(cpu.items())})
            high = max(((value, name) for name, value in cpu.items()), default=(0.0, ''))
            if high[0] > LIMITS['process_cpu'][0]:
                problems.append(f'{high[1]} uses {high[0]:.0f} % of a core: {LIMITS["process_cpu"][1]}')
            if busiest > LIMITS['core_busy'][0]:
                problems.append(f'busiest core {busiest:.0f} %: {LIMITS["core_busy"][1]}')
            if free < LIMITS['memory_free_mb'][0]:
                problems.append(f'{free:.0f} MB free: {LIMITS["memory_free_mb"][1]}')
            if hot > LIMITS['temperature_c'][0]:
                problems.append(f'{hot_name} {hot:.0f} C: {LIMITS["temperature_c"][1]}')
            if 0.5 < volts < LIMITS['battery_v_min'][0]:
                problems.append(f'battery {volts:.1f} V: {LIMITS["battery_v_min"][1]}')

            for key in ('tick_ms_max', 'period_ms_max', 'camera_age_ms', 'scan_age_ms', 'cmd_age_ms', 'cpu_busiest_core', 'temperature_c'):
                if isinstance(row.get(key), float) and math.isfinite(row[key]):
                    worst[key] = max(worst.get(key, -math.inf), row[key])
            for key in ('camera_fps', 'memory_free_mb', 'battery_v', 'cpu_clock'):
                if isinstance(row.get(key), float) and math.isfinite(row[key]) and row[key] > 0:
                    worst[key] = min(worst.get(key, math.inf), row[key])
            for name, value in cpu.items():
                worst[f'cpu_{name}'] = max(worst.get(f'cpu_{name}', 0.0), value)

            line = f'{row["time"]} {row["mode"]:11s}'
            if drive is not None:
                line += (f' cmd {drive.cmd_speed_mps:4.2f} m/s {math.degrees(drive.cmd_steer_rad):+5.1f} deg, measured {drive.measured_speed_mps:4.2f}'
                         f' | tick {drive.tick_ms_median:4.1f} ms (max {row["tick_ms_max"]:4.1f}), period max {row["period_ms_max"]:4.0f}, late {drive.late_ticks} stale {drive.stale_ticks}'
                         f' | camera {drive.camera_fps:2.0f} fps {drive.camera_age_s * 1e3:3.0f} ms, scan {drive.scan_age_s * 1e3:3.0f} ms'
                         + (f', red {drive.red_probability:.2f}' if math.isfinite(drive.red_probability) else ''))
            if bridge is not None:
                line += f' | bridge {bridge.state} {"armed" if bridge.armed else "not armed"} {bridge.speed_phase} duty {bridge.duty:.3f}'
            line += ' | cpu ' + ' '.join(f'{name} {value:.0f}' for name, value in sorted(cpu.items(), key=lambda kv: -kv[1]) if name != 'drive_watch')
            line += f', busiest core {busiest:.0f} %, free {free / 1024.0:.1f} GB'
            if math.isfinite(hot):
                line += f', {hot:.0f} C'
            if math.isfinite(clock):
                line += f', clock {clock * 100:.0f} %'
            if math.isfinite(gpu):
                line += f', gpu {gpu:.0f} %'
            if math.isfinite(volts) and volts > 0.5:
                line += f', {volts:.1f} V'
            line += f' | watch {own[-1]:.1f} %'
            print(line, flush=True)
            for problem in problems:
                warnings += 1
                print(f'   !! {problem}', flush=True)
            if writer is not None:
                if columns is None:
                    columns = ['time', 'mode', 'cmd_speed', 'cmd_steer_deg', 'measured', 'red_p', 'tick_ms', 'tick_ms_max', 'picture_ms', 'policy_ms',
                               'guard_ms', 'period_ms_max', 'late', 'stale', 'camera_fps', 'camera_age_ms', 'scan_age_ms', 'bridge', 'armed',
                               'cmd_age_ms', 'target', 'bridge_measured', 'phase', 'duty', 'servo', 'timeouts', 'battery_v', 'cpu_busiest_core',
                               'memory_free_mb', 'temperature_c', 'cpu_clock', 'gpu_load'] + sorted(k for k in row if k.startswith('cpu_') and k not in ('cpu_busiest_core', 'cpu_clock'))
                    writer.writerow(columns + ['problems'])
                writer.writerow([f'{row[c]:.3f}' if isinstance(row.get(c), float) else row.get(c, '') for c in columns] + [' / '.join(problems)])
                out_file.flush()
    except KeyboardInterrupt:
        pass
    finally:
        if out_file is not None:
            out_file.close()
        if own:
            print(f'\n[watch] {len(own)} s, {warnings} warning(s). This tool itself used {sum(own) / len(own):.1f} % of one core on average (max {max(own):.1f} %).')
            print('[watch] worst values: ' + ', '.join(f'{key} {value:.1f}' for key, value in sorted(worst.items())))
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
