#!/usr/bin/env python3
"""Topic rates + per-process CPU in one snapshot (./run_clean.sh <car|sim> probe [--duration 10]).

Topics are received raw (no deserialisation) with a best-effort depth-10 subscription, so the probe itself
costs little; it is still one extra subscriber while it runs. CPU is read from /proc/<pid>/stat over the
same window (100 % = one core). On the Jetson also run `tegrastats --interval 1000` for CPU/GPU/RAM.
"""
import argparse
import os
import re
import time

import rclpy
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message

TOPICS = {
    'car': ['/scan', '/sensors/core', '/joy', '/ackermann_cmd', '/commands/motor/duty_cycle',
            '/commands/servo/position', '/clean/vesc/state', '/clean/debug/camera/compressed', '/estop'],
    'sim': ['/scan', '/sensors/core', '/joy', '/oak/rgb/image_raw/compressed', '/ackermann_cmd',
            '/commands/motor/duty_cycle', '/commands/servo/position', '/clean/vesc/state',
            '/clean/debug/camera/compressed', '/estop'],
}
PROCS = (r'sllidar_node|vesc_driver_node|joy_node|vesc_bridge|camera_node|estop_keyboard|drive_core|'
         r'sim_(lidar|oak|vesc|joystick)|receiver\.py')
TICK = os.sysconf('SC_CLK_TCK')


def proc_times(pattern):
    out = {}
    regex = re.compile(pattern)
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        try:
            with open(f'/proc/{entry}/cmdline', 'rb') as handle:
                cmd = handle.read().replace(b'\0', b' ').decode(errors='replace').strip()
            if not cmd or not regex.search(cmd) or 'perf_probe' in cmd:
                continue
            with open(f'/proc/{entry}/stat') as handle:
                fields = handle.read().rsplit(')', 1)[1].split()
            rss_kb = 0
            with open(f'/proc/{entry}/status') as handle:
                for line in handle:
                    if line.startswith('VmRSS:'):
                        rss_kb = int(line.split()[1])
            name = regex.search(cmd).group(0)
            out[int(entry)] = (name, int(fields[11]) + int(fields[12]), rss_kb, cmd)
        except (OSError, IndexError, ValueError):
            continue
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--profile', choices=sorted(TOPICS), default='sim')
    parser.add_argument('--duration', type=float, default=10.0)
    parser.add_argument('--topics', nargs='*', help='default: the profile list')
    parser.add_argument('--procs', default=PROCS, help='regex on the command line')
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node('clean_perf_probe')
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:           # discovery
        rclpy.spin_once(node, timeout_sec=0.1)
    types = dict(node.get_topic_names_and_types())
    wanted = args.topics or TOPICS[args.profile]
    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    arrivals = {}
    sizes = {}
    for topic in wanted:
        if topic not in types:
            continue
        arrivals[topic], sizes[topic] = [], []

        def callback(raw, topic=topic):
            arrivals[topic].append(time.monotonic())
            sizes[topic].append(len(raw))
        node.create_subscription(get_message(types[topic][0]), topic, callback, qos, raw=True)

    cpu0, t0 = proc_times(args.procs), time.monotonic()
    end = t0 + args.duration
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    cpu1, t1 = proc_times(args.procs), time.monotonic()
    window = t1 - t0

    print(f'\n== topics ({window:.1f} s, ROS_DOMAIN_ID={os.environ.get("ROS_DOMAIN_ID", "0")}, '
          f'ROS_LOCALHOST_ONLY={os.environ.get("ROS_LOCALHOST_ONLY", "0")})')
    print(f'{"topic":38s} {"type":34s} {"pubs":>4s} {"Hz":>7s} {"dt min":>7s} {"dt max":>7s} {"dt std":>7s} '
          f'{"bytes":>8s}')
    for topic in wanted:
        if topic not in types:
            print(f'{topic:38s} {"(not advertised)":34s}')
            continue
        stamps = arrivals[topic]
        pubs = node.count_publishers(topic)
        if len(stamps) < 2:
            print(f'{topic:38s} {types[topic][0]:34s} {pubs:4d} {"0":>7s}  (no messages)')
            continue
        dts = [(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])]
        mean = sum(dts) / len(dts)
        std = (sum((d - mean) ** 2 for d in dts) / len(dts)) ** 0.5
        hz = (len(stamps) - 1) / (stamps[-1] - stamps[0])
        print(f'{topic:38s} {types[topic][0]:34s} {pubs:4d} {hz:7.2f} {min(dts):7.1f} {max(dts):7.1f} '
              f'{std:7.1f} {sum(sizes[topic]) // len(sizes[topic]):8d}')

    print(f'\n== processes (CPU % of one core over {window:.1f} s; {os.cpu_count()} cores)')
    print(f'{"name":18s} {"pid":>7s} {"cpu%":>6s} {"rss MB":>7s}  command')
    total = 0.0
    for pid, (name, ticks1, rss, cmd) in sorted(cpu1.items(), key=lambda kv: kv[1][0]):
        if pid not in cpu0:
            continue
        cpu = (ticks1 - cpu0[pid][1]) / TICK / window * 100.0
        total += cpu
        print(f'{name:18s} {pid:7d} {cpu:6.1f} {rss / 1024:7.1f}  {cmd[:80]}')
    print(f'{"total":18s} {"":7s} {total:6.1f}')
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
