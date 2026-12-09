"""vesc_bridge: /ackermann_cmd -> VESC duty / servo with the minimal safety gate (ARCHITECTURE.md 5.2).

Inputs (all best-effort depth 1, so any publisher QoS is accepted and only the newest value is kept):
  /ackermann_cmd  ackermann_msgs/AckermannDriveStamped  speed [m/s], steering_angle [rad, + = left]
  /joy            sensor_msgs/Joy                       dead-man buttons, optional E-Stop buttons
  /sensors/core   vesc_msgs/VescStateStamped            measured speed (ERPM) for the PI loop
  /estop          std_msgs/Bool                         True = latch E-Stop, False = request release
Outputs:
  /commands/motor/duty_cycle, /commands/servo/position  std_msgs/Float64, 50 Hz - ONLY when arm:=true
                                                        (with arm:=false the publishers do not exist)
  /clean/vesc/state                                     clean_msgs/VescBridgeState, 10 Hz
"""
import math
import signal
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions

from ackermann_msgs.msg import AckermannDriveStamped
from clean_msgs.msg import VescBridgeState
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, Float64
from vesc_msgs.msg import VescStateStamped

from .safety import SafetyGate
from .vesc_math import ServoMap, SpeedController, SpeedGains, clamp

LATEST = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
RELIABLE_1 = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                        reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)

GAIN_PARAMS = ('speed_to_erpm_gain', 'ff_speed_mps', 'ff_duty', 'ff_slope', 'kp', 'kp_overspeed', 'ki',
               'integral_limit', 'duty_rise_per_sec', 'duty_fall_per_sec', 'duty_limit', 'breakaway_duty',
               'breakaway_max_sec', 'breakaway_release_mps', 'breakaway_min_target_mps',
               'overspeed_coast_error_mps')


class VescBridge(Node):
    def __init__(self):
        super().__init__('vesc_bridge')
        defaults = SpeedGains()
        dp = self.declare_parameter
        dp('arm', False)
        dp('rate_hz', 50.0)
        dp('state_rate_hz', 10.0)
        dp('cmd_topic', '/ackermann_cmd')
        dp('cmd_timeout_sec', 0.2)
        dp('joy_topic', '/joy')
        dp('joy_timeout_sec', 0.25)
        dp('require_deadman', True)
        dp('deadman_buttons', [8, 9])
        dp('estop_button', -1)
        dp('estop_release_button', -1)
        dp('estop_topic', '/estop')
        dp('feedback_topic', '/sensors/core')
        dp('feedback_timeout_sec', 0.3)
        dp('max_speed_mps', 1.0)
        dp('max_steer_deg', 28.615)
        dp('servo_center', 0.455)
        dp('servo_full_left', 0.0)
        dp('servo_full_right', 0.94)
        dp('overspeed_coast_enable', True)
        for name in GAIN_PARAMS:
            dp(name, float(getattr(defaults, name)))
        gp = lambda name: self.get_parameter(name).value  # noqa: E731

        self.armed = bool(gp('arm'))
        rate = float(gp('rate_hz'))
        state_rate = float(gp('state_rate_hz'))
        self.max_speed = float(gp('max_speed_mps'))
        self.fb_timeout = float(gp('feedback_timeout_sec'))
        if not (10.0 <= rate <= 200.0 and 0.0 < state_rate <= rate):
            raise ValueError(f'rate_hz {rate} must be 10..200 and state_rate_hz in (0, rate_hz]')
        if not (math.isfinite(self.max_speed) and 0.0 <= self.max_speed <= 5.0):
            raise ValueError(f'max_speed_mps {self.max_speed} must be 0..5')
        if not (math.isfinite(self.fb_timeout) and self.fb_timeout > 0):
            raise ValueError('feedback_timeout_sec must be positive')
        gains = SpeedGains(**{name: float(gp(name)) for name in GAIN_PARAMS},
                           overspeed_coast_enable=bool(gp('overspeed_coast_enable')))
        self.speed = SpeedController(gains)
        self.servo_map = ServoMap(center=float(gp('servo_center')), full_left=float(gp('servo_full_left')),
                                  full_right=float(gp('servo_full_right')),
                                  max_steer_rad=math.radians(float(gp('max_steer_deg')))).validate()
        self.gate = SafetyGate(cmd_timeout_sec=float(gp('cmd_timeout_sec')),
                               joy_timeout_sec=float(gp('joy_timeout_sec')),
                               require_deadman=bool(gp('require_deadman')),
                               deadman_buttons=[int(b) for b in gp('deadman_buttons')],
                               estop_button=int(gp('estop_button')),
                               estop_release_button=int(gp('estop_release_button')))

        self.cmd_speed = 0.0
        self.cmd_steer = 0.0
        self.fb_speed = math.nan
        self.fb_t = -math.inf
        self.state = 'STARTING'
        self.reason = ''
        self.duty = 0.0
        self.servo = self.servo_map.center
        self.v_ref = 0.0
        self._last_tick = time.monotonic()
        self._ticks_per_state = max(1, int(round(rate / state_rate)))
        self._tick_count = 0
        self._warned = set()
        self._say = []               # (severity, text) to log at the end of the tick, after the motor command

        self.create_subscription(AckermannDriveStamped, str(gp('cmd_topic')), self._on_cmd, LATEST)
        self.create_subscription(Joy, str(gp('joy_topic')), self._on_joy, LATEST)
        self.create_subscription(VescStateStamped, str(gp('feedback_topic')), self._on_core, LATEST)
        self.create_subscription(Bool, str(gp('estop_topic')), self._on_estop, LATEST)
        self.duty_pub = self.servo_pub = None
        if self.armed:
            self.duty_pub = self.create_publisher(Float64, '/commands/motor/duty_cycle', RELIABLE_1)
            self.servo_pub = self.create_publisher(Float64, '/commands/servo/position', RELIABLE_1)
        self.state_pub = self.create_publisher(VescBridgeState, '/clean/vesc/state', RELIABLE_1)
        self.timer = self.create_timer(1.0 / rate, self._tick)

        log = self.get_logger()
        log.info(f'vesc_bridge {rate:g} Hz: max_speed {self.max_speed:g} m/s, '
                 f'max_steer {gp("max_steer_deg"):g} deg, servo {self.servo_map.full_left:g}/'
                 f'{self.servo_map.center:g}/{self.servo_map.full_right:g} (L/C/R), duty <= {gains.duty_limit:g}, '
                 f'cmd timeout {self.gate.cmd_timeout:g} s, dead-man '
                 f'{list(self.gate.deadman_buttons) if self.gate.require_deadman else "OFF"}, '
                 f'E-Stop {gp("estop_topic")}'
                 + (f' + button {self.gate.estop_button}' if self.gate.estop_button >= 0 else ''))
        if self.armed:
            log.warning('ARMED: publishing /commands/motor/duty_cycle and /commands/servo/position')
        else:
            log.info('not armed (arm:=false): no /commands/* publishers; values go to /clean/vesc/state only')

    # ---- callbacks: store the newest value only ------------------------------------------------
    def _on_cmd(self, msg):
        speed, steer = float(msg.drive.speed), float(msg.drive.steering_angle)
        if not (math.isfinite(speed) and math.isfinite(steer)):
            self._warn_once('cmd_nan', 'non-finite /ackermann_cmd ignored')
            return
        self.cmd_speed, self.cmd_steer = speed, steer
        self.gate.on_command(time.monotonic())

    def _on_joy(self, msg):
        self.gate.on_joy(msg.buttons, time.monotonic())
        if self.gate.joy_too_short:
            self._warn_once('joy_short', f'/joy has {len(msg.buttons)} buttons; dead-man needs '
                                         f'{list(self.gate.deadman_buttons)}')

    def _on_core(self, msg):
        erpm = float(msg.state.speed)
        if math.isfinite(erpm):
            self.fb_speed = self.speed.speed_from_erpm(erpm)
            self.fb_t = time.monotonic()

    def _on_estop(self, msg):
        was = self.gate.estop_latched
        self.gate.on_estop(bool(msg.data), time.monotonic())
        if self.gate.estop_latched and not was:
            self._say.append(('error', 'E-STOP latched (/estop)'))
        elif not msg.data and self.gate.release_pending:
            self._say.append(('warning', 'E-Stop release requested: release and press the dead-man again'))

    def _warn_once(self, key, text):
        if key not in self._warned:
            self._warned.add(key)
            self.get_logger().warning(text)

    # ---- 50 Hz loop ------------------------------------------------------------------------------
    def _tick(self):
        now = time.monotonic()
        dt, self._last_tick = now - self._last_tick, now
        state, reason = self.gate.evaluate(now)
        fb_fresh = (now - self.fb_t) <= self.fb_timeout
        if state == 'RUNNING':
            self.v_ref = clamp(self.cmd_speed, 0.0, self.max_speed)
            self.duty = self.speed.step(self.v_ref, self.fb_speed if fb_fresh else None, now, dt)
            self.servo = self.servo_map.servo(self.cmd_steer)
        else:
            self.speed.reset()
            self.v_ref, self.duty, self.servo = 0.0, 0.0, self.servo_map.center
        # the motor command first, words afterwards: a log call can wait on a slow disk or a full pipe (on the car's SD
        # card a write took 6.7 s once), and a stop must not wait behind it
        if self.armed:
            self.duty_pub.publish(Float64(data=float(self.duty)))
            self.servo_pub.publish(Float64(data=float(self.servo)))
        if state != self.state:
            self._say.append(('error' if state == 'ESTOP' else 'info', f'{self.state} -> {state}' + (f' ({reason})' if reason else '')))
            self.state = state
        self.reason = reason
        for severity, text in self._say:
            # one call site per severity: rclpy refuses a severity change at the same call site
            if severity == 'error':
                self.get_logger().error(text)
            elif severity == 'warning':
                self.get_logger().warning(text)
            else:
                self.get_logger().info(text)
        self._say.clear()
        self._tick_count += 1
        if self._tick_count % self._ticks_per_state == 0:
            self._publish_state(now, fb_fresh)

    def _publish_state(self, now, fb_fresh):
        g = self.gate
        m = VescBridgeState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'vesc'
        m.state, m.reason, m.armed = self.state, self.reason, self.armed
        m.estop_latched, m.estop_release_pending = g.estop_latched, g.release_pending
        m.deadman_ok = g.deadman_ok(now)
        m.cmd_age_s, m.joy_age_s = float(g.cmd_age(now)), float(g.joy_age(now))
        m.cmd_speed_mps, m.cmd_steer_rad = float(self.cmd_speed), float(self.cmd_steer)
        m.target_speed_mps = float(self.v_ref)
        m.measured_speed_mps = float(self.fb_speed) if fb_fresh else math.nan
        m.feedback_age_s = float(now - self.fb_t)
        m.speed_phase = self.speed.phase
        m.duty, m.servo = float(self.duty), float(self.servo)
        self.state_pub.publish(m)

    def send_stop(self):
        """Best effort duty 0 / servo centre before exiting (armed only). A crash cannot do this:
        then the VESC firmware's own command timeout (VESC Tool App > timeout) stops the motor."""
        if self.armed and rclpy.ok():
            for _ in range(3):
                self.duty_pub.publish(Float64(data=0.0))
                self.servo_pub.publish(Float64(data=float(self.servo_map.center)))
                time.sleep(0.02)
            self.get_logger().info('sent duty 0 / servo centre on exit')


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(args=None):
    # rclpy's own SIGINT handler would shut the context down before the final stop could be sent;
    # with NO, Ctrl+C / SIGTERM raise KeyboardInterrupt and the context stays valid until the end.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)
    node = None
    try:
        node = VescBridge()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl+C must not abort the stop
        if node is not None:
            node.send_stop()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
