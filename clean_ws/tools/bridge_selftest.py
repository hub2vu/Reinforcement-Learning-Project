#!/usr/bin/env python3
"""vesc_bridge end-to-end self-test on a PRIVATE ROS domain: no VESC driver, no simulator, no hardware.

    ./run_clean.sh <car|sim> selftest [--domain 77] [--profile sim]

Starts the installed vesc_bridge (arm:=true, then arm:=false) as a child process on ROS_DOMAIN_ID=77 with
ROS_LOCALHOST_ONLY=1 - the car's vesc_driver (domain 42) cannot see these /commands/*. A harness node plays
joystick, /ackermann_cmd, /estop and a first-order motor (duty -> speed = the 1112 feed-forward, tau 0.35 s)
that publishes /sensors/core from the received duty. Every safety transition is timed from the
harness side. Exit code 0 = all checks passed.
"""
import argparse
import math
import os
import signal
import subprocess
import sys
import threading
import time

UP = [0] * 24
HELD = [0] * 8 + [1, 1] + [0] * 14


def main():
    parser = argparse.ArgumentParser(description='vesc_bridge self-test on a private ROS domain')
    parser.add_argument('--domain', type=int, default=77)
    parser.add_argument('--profile', choices=('car', 'sim'), default=os.environ.get('CLEAN_PROFILE', 'sim'))
    args = parser.parse_args()
    if args.domain in (0, 2, 42) or not 1 <= args.domain <= 101:
        sys.exit('use a private test domain (1..101, not 0/2/42)')
    os.environ['ROS_DOMAIN_ID'] = str(args.domain)
    os.environ['ROS_LOCALHOST_ONLY'] = '1'

    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from ament_index_python.packages import get_package_prefix, get_package_share_directory
    from ackermann_msgs.msg import AckermannDriveStamped
    from clean_msgs.msg import VescBridgeState
    from sensor_msgs.msg import Joy
    from std_msgs.msg import Bool, Float64
    from vesc_msgs.msg import VescStateStamped

    import yaml
    from clean_drivers.vesc_bridge.vesc_math import ServoMap

    params_file = os.path.join(get_package_share_directory('clean_bringup'), 'config', f'{args.profile}.yaml')
    with open(params_file) as handle:
        bridge_cfg = yaml.safe_load(handle)['vesc_bridge']['ros__parameters']
    servo_map = ServoMap(bridge_cfg['servo_center'], bridge_cfg['servo_full_left'], bridge_cfg['servo_full_right'],
                         math.radians(bridge_cfg['max_steer_deg']))
    max_speed = float(bridge_cfg['max_speed_mps'])
    gain = float(bridge_cfg['speed_to_erpm_gain'])
    exe = os.path.join(get_package_prefix('clean_drivers'), 'lib', 'clean_drivers', 'vesc_bridge')
    log_dir = os.path.join(os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws')), 'log')
    os.makedirs(log_dir, exist_ok=True)

    class Harness(Node):
        def __init__(self):
            super().__init__('clean_selftest_harness')
            self.joy_pub = self.create_publisher(Joy, '/joy', 10)
            self.cmd_pub = self.create_publisher(AckermannDriveStamped, '/ackermann_cmd', 10)
            self.core_pub = self.create_publisher(VescStateStamped, '/sensors/core', 10)
            self.estop_pub = self.create_publisher(Bool, '/estop', 10)
            fast = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(Float64, '/commands/motor/duty_cycle', self._on_duty, fast)
            self.create_subscription(Float64, '/commands/servo/position', self._on_servo, fast)
            self.create_subscription(VescBridgeState, '/clean/vesc/state', self._on_state, 20)
            self.lock = threading.Lock()
            self.buttons = None          # None = /joy silent
            self.cmd = None              # (speed, steer) or None = silent
            self.last_joy_pub = self.last_cmd_pub = None
            self.v = 0.0
            self.duty = 0.0
            self.duties, self.servos, self.states = [], [], []
            self.create_timer(0.02, self._joy_tick)
            self.create_timer(0.05, self._cmd_tick)
            self.create_timer(0.02, self._plant_tick)

        def _on_duty(self, msg):
            with self.lock:
                self.duty = msg.data
                self.duties.append((time.monotonic(), msg.data))

        def _on_servo(self, msg):
            with self.lock:
                self.servos.append((time.monotonic(), msg.data))

        def _on_state(self, msg):
            with self.lock:
                self.states.append((time.monotonic(), msg))

        def _joy_tick(self):
            if self.buttons is not None:
                msg = Joy()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.axes = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
                msg.buttons = list(self.buttons)
                self.joy_pub.publish(msg)
                self.last_joy_pub = time.monotonic()

        def _cmd_tick(self):
            if self.cmd is not None:
                msg = AckermannDriveStamped()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.drive.speed, msg.drive.steering_angle = float(self.cmd[0]), float(self.cmd[1])
                self.cmd_pub.publish(msg)
                self.last_cmd_pub = time.monotonic()

        def _plant_tick(self):
            with self.lock:
                duty = self.duty
            # a car whose duty -> speed matches the 1112 feed-forward (sim_vesc's linear model has no friction
            # offset and settles above the reference at low speed - see test_vesc_math.py)
            free = 0.08 * max(duty, 0.0) / 0.05 if duty <= 0.05 else 0.08 + (duty - 0.05) / 0.025
            self.v += (free - self.v) / 0.35 * 0.02
            msg = VescStateStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.state.speed = self.v * gain
            msg.state.duty_cycle = duty
            self.core_pub.publish(msg)

        def state(self):
            with self.lock:
                return self.states[-1][1] if self.states else None

        def duty_after(self, t):
            with self.lock:
                return [(ts, d) for ts, d in self.duties if ts >= t]

    results = []

    def check(name, passed, detail=''):
        results.append((name, bool(passed), detail))
        print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f'  ({detail})' if detail else ''), flush=True)

    def wait_until(pred, timeout):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if pred():
                return time.monotonic() - t0
            time.sleep(0.005)
        return None

    def first_zero_after(h, t, timeout=1.0):
        found = []

        def pred():
            found[:] = [ts for ts, d in h.duty_after(t) if d == 0.0][:1]
            return bool(found)
        wait_until(pred, timeout)
        return found[0] if found else None

    def state_is(h, name):
        return lambda: h.state() is not None and h.state().state == name and h.state().header is not None

    def press(h):
        h.buttons = UP
        time.sleep(0.1)
        h.buttons = HELD

    def start_bridge(arm, tag):
        log = open(os.path.join(log_dir, f'selftest_vesc_bridge_{tag}.log'), 'w')
        proc = subprocess.Popen([exe, '--ros-args', '--params-file', params_file, '-p', f'arm:={arm}'],
                                stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
        return proc, log

    def stop_bridge(proc, log):
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close()
        return proc.returncode

    def cpu_ticks(pid):
        with open(f'/proc/{pid}/stat') as handle:
            fields = handle.read().rsplit(')', 1)[1].split()
        return int(fields[11]) + int(fields[12])

    rclpy.init()
    h = Harness()
    executor = SingleThreadedExecutor()
    executor.add_node(h)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    print(f'vesc_bridge self-test: profile {args.profile} ({params_file}), ROS_DOMAIN_ID={args.domain}, '
          f'ROS_LOCALHOST_ONLY=1, max_speed {max_speed:g} m/s', flush=True)

    # ------------------------------------------------------------------ armed run
    proc, log = start_bridge('true', 'armed')
    n_before = 0
    try:
        up = wait_until(lambda: h.state() is not None, 10.0)
        check('bridge starts and publishes /clean/vesc/state', up is not None,
              f'{up:.2f} s' if up is not None else 'no state within 10 s')
        if up is None:
            raise RuntimeError('bridge did not start; see log/selftest_vesc_bridge_armed.log')
        time.sleep(0.5)
        check('armed: /commands/motor/duty_cycle and /commands/servo/position advertised',
              h.count_publishers('/commands/motor/duty_cycle') == 1 and
              h.count_publishers('/commands/servo/position') == 1)
        t0 = time.monotonic()
        time.sleep(1.0)
        recent = h.duty_after(t0)
        check('no /joy: DEADMAN, duty 0 published at ~50 Hz',
              h.state().state == 'DEADMAN' and recent and all(d == 0.0 for _, d in recent) and 45 <= len(recent) <= 55,
              f'state {h.state().state}, {len(recent)} duty msgs/s')

        h.buttons = HELD
        time.sleep(0.5)
        check('dead-man already held at start-up is not accepted',
              h.state().state == 'DEADMAN' and 'release' in h.state().reason, h.state().reason)
        press(h)
        dt = wait_until(state_is(h, 'CMD_TIMEOUT'), 1.0)
        check('release + press without commands: CMD_TIMEOUT', dt is not None, h.state().state)

        steer = 0.2
        h.cmd = (0.6, steer)
        dt = wait_until(state_is(h, 'RUNNING'), 1.0)
        check('commands arrive: RUNNING', dt is not None, f'{dt:.2f} s' if dt is not None else h.state().state)
        ticks0, c0 = cpu_ticks(proc.pid), time.monotonic()
        time.sleep(5.0)
        cpu = (cpu_ticks(proc.pid) - ticks0) / os.sysconf('SC_CLK_TCK') / (time.monotonic() - c0) * 100
        with h.lock:
            servo = h.servos[-1][1]
            duty_max = max(d for _, d in h.duties)
        check('speed loop: plant speed 0.6 +- 0.03 m/s after 5 s', abs(h.v - 0.6) <= 0.03,
              f'v {h.v:.3f} m/s, phase {h.state().speed_phase}, measured {h.state().measured_speed_mps:.3f}')
        check('duty never above duty_limit', duty_max <= bridge_cfg['duty_limit'] + 1e-9, f'max {duty_max:.4f}')
        check('servo = team map of the steering command', abs(servo - servo_map.servo(steer)) < 1e-6,
              f'{servo:.4f} vs {servo_map.servo(steer):.4f} for {steer} rad')
        print(f'  [INFO] vesc_bridge CPU while running with /joy + /sensors/core at 50 Hz: {cpu:.1f} % of one core '
              '(mostly rclpy executor overhead; not a pass/fail check)', flush=True)

        h.cmd = (3.0, 0.0)
        time.sleep(0.5)
        check('max_speed_mps clipping', abs(h.state().target_speed_mps - max_speed) < 1e-6,
              f'target {h.state().target_speed_mps:.3f} for cmd 3.0')

        h.cmd = (0.6, 0.0)                    # settle again (no overspeed coast, duty > 0) before the cut
        wait_until(lambda: abs(h.v - 0.6) < 0.05 and h.duty > 0.0, 5.0)
        h.cmd = None
        time.sleep(0.06)                      # let the last command go out
        t_last = h.last_cmd_pub
        t_zero = first_zero_after(h, t_last)
        latency = None if t_zero is None else t_zero - t_last
        check('command stream stops: duty 0 after the 0.2 s timeout',
              latency is not None and 0.18 <= latency <= 0.27,
              f'{latency * 1e3:.0f} ms after the last command' if latency is not None else 'never')
        time.sleep(0.1)
        with h.lock:
            servo = h.servos[-1][1]
        check('CMD_TIMEOUT state, servo centred', h.state().state == 'CMD_TIMEOUT' and
              abs(servo - servo_map.center) < 1e-9, f'{h.state().state}, servo {servo:.3f}')

        h.cmd = (0.6, 0.0)
        wait_until(lambda: h.state().state == 'RUNNING' and h.duty > 0.0, 2.0)
        t_rel = time.monotonic()
        h.buttons = ONE_UP
        t_zero = first_zero_after(h, t_rel)
        latency = None if t_zero is None else t_zero - t_rel
        check('dead-man button released: duty 0 within one cycle', latency is not None and latency <= 0.06,
              f'{latency * 1e3:.0f} ms' if latency is not None else 'never')
        wait_until(state_is(h, 'DEADMAN'), 0.5)
        check('DEADMAN state', h.state().state == 'DEADMAN', h.state().reason)

        h.buttons = HELD
        dt = wait_until(lambda: h.state().state == 'RUNNING' and h.duty > 0.0, 2.0)
        check('dead-man held again: RUNNING', dt is not None)
        t_e = time.monotonic()
        h.estop_pub.publish(Bool(data=True))
        t_zero = first_zero_after(h, t_e)
        latency = None if t_zero is None else t_zero - t_e
        check('/estop True: duty 0 within one cycle', latency is not None and latency <= 0.06,
              f'{latency * 1e3:.0f} ms' if latency is not None else 'never')
        wait_until(state_is(h, 'ESTOP'), 0.5)
        check('ESTOP latched', h.state().state == 'ESTOP' and h.state().estop_latched)
        h.estop_pub.publish(Bool(data=False))
        time.sleep(0.5)
        check('/estop False alone does not resume (release pending)',
              h.state().state == 'ESTOP' and h.state().estop_release_pending, h.state().reason)
        press(h)
        dt = wait_until(state_is(h, 'RUNNING'), 1.0)
        check('release request + fresh dead-man press: RUNNING', dt is not None,
              h.state().state if dt is None else f'{dt:.2f} s')

        time.sleep(0.3)
        h.buttons = None
        time.sleep(0.03)
        t_last = h.last_joy_pub
        t_zero = first_zero_after(h, t_last)
        latency = None if t_zero is None else t_zero - t_last
        check('/joy stream stops: duty 0 after the 0.25 s joy timeout',
              latency is not None and 0.22 <= latency <= 0.33,
              f'{latency * 1e3:.0f} ms after the last /joy' if latency is not None else 'never')

        h.buttons = HELD
        wait_until(lambda: h.state().state == 'RUNNING' and h.duty > 0.0, 2.0)
        n_before = len(h.duties)
    finally:
        h.cmd = None
        rc = stop_bridge(proc, log)
    time.sleep(0.2)
    with h.lock:
        last_duty = h.duties[-1][1] if len(h.duties) > n_before else None
        last_servo = h.servos[-1][1] if h.servos else None
    check('Ctrl+C (SIGINT): bridge exits and sends duty 0 / servo centre last',
          rc == 0 and last_duty == 0.0 and last_servo is not None and abs(last_servo - servo_map.center) < 1e-9,
          f'exit {rc}, last duty {last_duty}, last servo {last_servo}')

    # ------------------------------------------------------------------ not armed
    with h.lock:
        h.duties.clear()
        h.servos.clear()
        h.states.clear()
    h.buttons = UP
    proc, log = start_bridge('false', 'disarmed')
    try:
        wait_until(lambda: h.state() is not None, 10.0)
        h.buttons = HELD
        h.cmd = (0.5, 0.1)
        wait_until(state_is(h, 'RUNNING'), 2.0)
        ramp = wait_until(lambda: h.state().duty > 0.0, 0.5)
        st = h.state()
        check('arm:=false: no /commands/* publishers',
              h.count_publishers('/commands/motor/duty_cycle') == 0 and
              h.count_publishers('/commands/servo/position') == 0)
        check('arm:=false: values reported on /clean/vesc/state only (breakaway ramp, armed false)',
              ramp is not None and not st.armed and st.speed_phase == 'BREAKAWAY',
              f'state {st.state}, phase {st.speed_phase}, reported duty {st.duty:.4f}')
        # the (unpowered) car does not move, so the launch must give up after breakaway_max_sec
        failed = wait_until(lambda: h.state().speed_phase == 'LAUNCH_FAIL' and h.state().duty == 0.0, 1.5)
        check('no motion after breakaway_max_sec: LAUNCH_FAIL, duty 0', failed is not None,
              h.state().speed_phase)
        time.sleep(0.3)
        check('arm:=false: nothing received on /commands/*', not h.duties and not h.servos,
              f'{len(h.duties)} duty / {len(h.servos)} servo messages')
    finally:
        h.cmd = None
        h.buttons = None
        stop_bridge(proc, log)

    executor.shutdown(timeout_sec=2.0)
    spin.join(timeout=2.0)
    h.destroy_node()
    rclpy.try_shutdown()
    failed = [name for name, passed, _ in results if not passed]
    print(f'\n{len(results) - len(failed)}/{len(results)} checks passed'
          + (f'; FAILED: {", ".join(failed)}' if failed else ''))
    print(f'bridge logs: {log_dir}/selftest_vesc_bridge_{{armed,disarmed}}.log')
    return 1 if failed else 0


ONE_UP = [0] * 8 + [1, 0] + [0] * 14

if __name__ == '__main__':
    sys.exit(main())
