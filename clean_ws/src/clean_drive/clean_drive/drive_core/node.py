"""drive_core: camera + LiDAR + measured speed -> a trained model -> /ackermann_cmd, 10 times a second.

Inputs
  camera           car: the OAK-D Lite, opened in this process (no ROS).  sim: /oak/rgb/image_raw/compressed
  /scan            sensor_msgs/LaserScan          the ranges go to the model as they are
  /sensors/core    vesc_msgs/VescStateStamped     measured speed = state.speed / speed_to_erpm_gain
  /clean/vesc/state clean_msgs/VescBridgeState    DEADMAN / ESTOP: stand still and start the model's memory empty
  yaw rate         only for a model that takes it (model.needs_yaw_rate). car: the gyro of the OAK's IMU, from the
                   same device as the camera.  sim: /oak/imu/data (sensor_msgs/Imu, sim_oak with publish_imu: true)
Outputs
  /ackermann_cmd     ackermann_msgs/AckermannDriveStamped   every tick, in every mode (vesc_bridge makes duty and servo)
  /clean/drive/state clean_msgs/DriveState                  2 Hz

This file is ROS wiring only. The decision of one tick is decide.py, the model is model.py, both without ROS.

The three topics have no callbacks: each tick takes the newest message of each (subscriptions with a queue of one,
on a second node that is never spun). The node needs every input 10 times a second; with callbacks it was woken
80 times a second for scan and speed (measured on the PC: 4.6 % of a core against 1.0 %, README.md of this folder).
"""
import math
import os
import signal
import time

import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.exceptions import ParameterUninitializedException
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions

from ackermann_msgs.msg import AckermannDriveStamped
from clean_drivers.camera.frame_source import DepthAISource, RosCompressedSource
from clean_msgs.msg import DriveState, VescBridgeState
from sensor_msgs.msg import Imu, LaserScan
from vesc_msgs.msg import VescStateStamped

from . import model as models
from .decide import Driver, Inputs
from .inputs import ScanSectors
from .record import Recorder
from .timing import Timing

LATEST = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
RELIABLE_1 = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                        reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
DISCOVERY_S = 1.5            # time to find the other nodes before the first command


def newest(subscription):
    """The newest message waiting in a queue-of-one subscription, or None. This is the call rclpy's own executor
    makes for a subscription (rclpy/executors.py); here the tick makes it instead of a callback."""
    with subscription.handle:
        taken = subscription.handle.take_message(subscription.msg_type, subscription.raw)
    return None if taken is None else taken[0]


class DriveCore(Node):
    def __init__(self):
        super().__init__('drive_core')
        dp = self.declare_parameter
        dp('model', '')                                   # a folder of models_dir (profile yaml, or model:=<name>)
        dp('models_dir', '~/clean_ws/models')             # drive.launch.py: this workspace's models/
        dp('providers', ['CPUExecutionProvider'])
        dp('threads', 1)
        dp('tensorrt_fp16', True)
        dp('jpeg_as_trained', True)
        dp('rate_hz', 10.0)
        dp('state_rate_hz', 2.0)
        dp('report_period_sec', 10.0)
        dp('stale_sec', 0.5)
        dp('follow_bridge_state', True)
        dp('camera_source', 'ros_compressed')
        dp('camera_width', 640)
        dp('camera_height', 360)
        dp('camera_fps', 30.0)
        dp('isp_num', 1)
        dp('isp_den', 3)
        dp('orientation', 'AUTO')
        dp('device_id', '')
        dp('camera_topic', '/oak/rgb/image_raw/compressed')
        dp('decode_reduction', 2)
        dp('scan_topic', '/scan')
        dp('scan_ignore_deg', rclpy.Parameter.Type.DOUBLE_ARRAY)   # [from, to, ...] raw angles that count as no return (the car's body)
        # the yaw rate, read only for a model that takes it
        dp('yaw_rate_source', 'topic')                    # oak: the gyro of the camera's own IMU (car) | topic: imu_topic (sim)
        dp('imu_topic', '/oak/imu/data')
        dp('gyro_hz', 100.0)                              # oak: the rate the IMU measures at
        dp('gyro_yaw_axis', 'y')                          # the gyro axis the car turns about, and its sign in a left turn:
        dp('gyro_yaw_sign', -1.0)                         #   yaw rate = sign * (axis - bias). Check on the car: tools/gyro_check.py
        dp('gyro_bias_radps', 0.0)
        dp('record_dir', '')                              # '' = keep nothing; drive.launch.py record:=true sets a folder under log/
        dp('speed_topic', '/sensors/core')
        dp('speed_to_erpm_gain', 4614.0)
        dp('bridge_state_topic', '/clean/vesc/state')
        dp('cmd_topic', '/ackermann_cmd')
        gp = lambda name: self.get_parameter(name).value  # noqa: E731
        log = self.get_logger()

        self.rate = float(gp('rate_hz'))
        state_rate = float(gp('state_rate_hz'))
        if not (1.0 <= self.rate <= 50.0 and 0.0 <= state_rate <= self.rate):
            raise ValueError(f'rate_hz {self.rate} must be 1..50 and state_rate_hz 0..rate_hz')
        self.erpm_per_mps = float(gp('speed_to_erpm_gain'))
        if not (math.isfinite(self.erpm_per_mps) and self.erpm_per_mps > 0):
            raise ValueError('speed_to_erpm_gain must be positive')
        folder = os.path.join(os.path.expanduser(str(gp('models_dir'))), str(gp('model')))
        if not gp('model') or not os.path.isfile(os.path.join(folder, 'spec.yaml')):
            raise ValueError(f'no model {gp("model")!r} in {gp("models_dir")} (a folder with spec.yaml; made by tools/model_export)')

        self.model = models.load(folder, providers=list(gp('providers')), threads=int(gp('threads')),
                                 tensorrt_fp16=bool(gp('tensorrt_fp16')), jpeg_as_trained=bool(gp('jpeg_as_trained')))
        one_step_ms = self.model.warm_up()
        self.driver = Driver(self.model, stale_s=float(gp('stale_sec')), follow_bridge=bool(gp('follow_bridge_state')))
        self.timing = Timing(1.0 / self.rate)
        log.info(f'model {self.model.name} on {self.model.backend}: one step takes {one_step_ms:.1f} ms '
                 f'({one_step_ms * self.rate / 10.0:.0f} % of the {1e3 / self.rate:.0f} ms period)')
        if abs(self.rate - self.model.rate_hz) > 0.01:
            log.warning(f'rate_hz {self.rate:g}, but the model was trained on {self.model.rate_hz:g} decisions per second')
        if one_step_ms > 500.0 / self.rate:
            log.warning('one step takes more than half the period on this computer: commands will be late')

        self.yaw_source = str(gp('yaw_rate_source')) if self.model.needs_yaw_rate else ''
        self.yaw_rate = self.yaw_rate_t = None
        if self.yaw_source:
            axis, sign = str(gp('gyro_yaw_axis')), float(gp('gyro_yaw_sign'))
            if self.yaw_source not in ('oak', 'topic') or axis not in ('x', 'y', 'z') or sign not in (-1.0, 1.0):
                raise ValueError('yaw_rate_source must be oak or topic, gyro_yaw_axis x, y or z, gyro_yaw_sign 1.0 or -1.0')
            if self.yaw_source == 'oak' and gp('camera_source') != 'depthai':
                raise ValueError('yaw_rate_source oak is the IMU of the camera this node opens: it needs camera_source depthai')
            self._gyro_axis, self._gyro_sign, self._gyro_bias = 'xyz'.index(axis), sign, float(gp('gyro_bias_radps'))
            where = f'the OAK\'s gyro at {gp("gyro_hz"):g} Hz' if self.yaw_source == 'oak' else str(gp('imu_topic'))
            log.info(f'yaw rate for the model: {"-" if sign < 0 else "+"}{axis} of {where}, bias {self._gyro_bias:g} rad/s')

        size = (int(gp('camera_width')), int(gp('camera_height')))
        if gp('camera_source') == 'depthai':
            self.camera = DepthAISource(width=size[0], height=size[1], fps=float(gp('camera_fps')),
                                        isp_num=int(gp('isp_num')), isp_den=int(gp('isp_den')),
                                        orientation=str(gp('orientation')), device_id=str(gp('device_id')), logger=log,
                                        gyro_hz=float(gp('gyro_hz')) if self.yaw_source == 'oak' else 0.0).start()
            log.info(f'camera: {self.camera.info}')
        elif gp('camera_source') == 'ros_compressed':
            self.camera = RosCompressedSource(self, topic=str(gp('camera_topic')), width=size[0], height=size[1],
                                              reduction=int(gp('decode_reduction'))).start()
            log.info(f'camera: {gp("camera_topic")} decoded at 1/{gp("decode_reduction")} to {size[0]}x{size[1]}')
        else:
            raise ValueError(f'camera_source must be depthai or ros_compressed, got {gp("camera_source")!r}')

        # inputs that are taken in the tick: on a node of their own that is never spun, so no message wakes anybody
        # (use_global_arguments=False: the launch file's "__node:=drive_core" would rename this node as well)
        self.inputs = rclpy.create_node('drive_core_inputs', use_global_arguments=False, start_parameter_services=False,
                                        enable_rosout=False)
        self.scan_sub = self.inputs.create_subscription(LaserScan, str(gp('scan_topic')), lambda m: None, LATEST)
        self.speed_sub = self.inputs.create_subscription(VescStateStamped, str(gp('speed_topic')), lambda m: None, LATEST)
        self.bridge_sub = self.inputs.create_subscription(VescBridgeState, str(gp('bridge_state_topic')), lambda m: None, LATEST)
        self.imu_sub = (self.inputs.create_subscription(Imu, str(gp('imu_topic')), lambda m: None, LATEST)
                        if self.yaw_source == 'topic' else None)
        try:
            ignore = gp('scan_ignore_deg')
        except ParameterUninitializedException:             # not in this profile's yaml (the simulation): nothing is ignored
            ignore = None
        self.body = ScanSectors(ignore)
        if self.body.sectors:
            log.info('scan: no return counted in ' + ', '.join(f'{a:g}..{b:g} deg' for a, b in self.body.sectors) + ' (the car itself)')
        self.recorder = Recorder(str(gp('record_dir')), self.model.name) if gp('record_dir') else None
        if self.recorder:
            log.info(f'recording every model step to {self.recorder.folder}')
        self.ranges = self.ranges_t = self.scan_stamp_ns = None
        self.speed = self.speed_t = None
        self.bridge_state, self.bridge_t = '', None

        self.cmd_topic = str(gp('cmd_topic'))
        self.cmd_pub = self.create_publisher(AckermannDriveStamped, self.cmd_topic, RELIABLE_1)
        self.state_pub = self.create_publisher(DriveState, '/clean/drive/state', RELIABLE_1) if state_rate > 0 else None
        self._ticks_per_state = max(1, int(round(self.rate / state_rate))) if state_rate > 0 else 0
        self._states_per_report = (max(1, int(round(float(gp('report_period_sec')) * state_rate)))
                                   if state_rate > 0 and float(gp('report_period_sec')) > 0 else 0)
        self._states = 0
        self._created = time.monotonic()
        self._alone = False
        self._mode = 'STARTING'
        self._frames_before, self._frames_t = 0, self._created
        self.fatal = ''
        self.timer = self.create_timer(1.0 / self.rate, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    # ---- one tick ---------------------------------------------------------------------------------
    def _take_inputs(self, now):
        scan = newest(self.scan_sub)
        if scan is not None:
            self.ranges = self.body.no_return(np.asarray(scan.ranges, dtype=np.float32), scan.angle_min, scan.angle_increment)
            self.ranges_t = now
            self.scan_stamp_ns = scan.header.stamp.sec * 1_000_000_000 + scan.header.stamp.nanosec
        core = newest(self.speed_sub)
        if core is not None and math.isfinite(core.state.speed):
            self.speed, self.speed_t = float(core.state.speed) / self.erpm_per_mps, now
        bridge = newest(self.bridge_sub)
        if bridge is not None:
            self.bridge_state, self.bridge_t = bridge.state, now
        if self.yaw_source == 'oak':
            gyro = self.camera.gyro()                       # (x, y, z, arrival): the mean of the newest group of samples
            if gyro is not None:
                self.yaw_rate, self.yaw_rate_t = self._gyro_sign * (gyro[self._gyro_axis] - self._gyro_bias), gyro[3]
        elif self.yaw_source == 'topic':
            imu = newest(self.imu_sub)
            if imu is not None:
                turning = (imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z)[self._gyro_axis]
                if math.isfinite(turning):
                    self.yaw_rate, self.yaw_rate_t = self._gyro_sign * (turning - self._gyro_bias), now

    def _tick(self):
        start = time.perf_counter()
        now = time.monotonic()
        if not self._alone:
            if now - self._created < DISCOVERY_S:
                return
            others = sorted({p.node_name for p in self.get_publishers_info_by_topic(self.cmd_topic)} - {self.get_name()})
            if others:
                self.fatal = f'another node already sends {self.cmd_topic}: {", ".join(others)}. Stop it first.'
                raise KeyboardInterrupt
            self._alone = True
        self._take_inputs(now)
        frame = self.camera.latest()
        command = self.driver.tick(Inputs(
            now=now, frame=None if frame is None else frame.image, frame_t=None if frame is None else frame.arrival_mono,
            ranges=self.ranges, ranges_t=self.ranges_t, speed_mps=self.speed, speed_t=self.speed_t,
            yaw_rate=self.yaw_rate, yaw_rate_t=self.yaw_rate_t,
            bridge_state=self.bridge_state, bridge_t=self.bridge_t, camera_error=getattr(self.camera, 'error', None) or ''))
        self._send(command.steering_rad, command.speed_mps)
        if self.recorder and command.decision is not None:
            self.recorder.add(now - self._created, self.model.rgb, self.model.picture.jpeg, self.ranges, self.speed,
                              command.speed_mps, command.decision, self.yaw_rate)
        self.timing.sent(time.monotonic(), (time.perf_counter() - start) * 1e3, command.decision)
        if command.mode != self._mode:
            self._log_mode(command)
        if self.recorder and command.decision is None and self.recorder.saved != self.recorder.steps:
            # the car is held and the model is not asked: now the stretch just driven goes to disk (never while driving)
            self.recorder.save()
            self.timing.interrupted()
        if self._ticks_per_state and self.timing.ticks % self._ticks_per_state == 0:
            self._publish_state(now, frame, command)

    def _send(self, steering, speed):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.steering_angle = float(steering)
        msg.drive.speed = float(speed)
        self.cmd_pub.publish(msg)

    def _log_mode(self, command):
        text = f'{self._mode} -> {command.mode}' + (f' ({command.reason})' if command.reason else '')
        # one call site per severity: rclpy refuses a severity change at the same call site
        if command.mode == 'FAULT':
            self.get_logger().error(text)
        elif command.mode == 'STALE':
            self.get_logger().warning(text)
        else:
            self.get_logger().info(text)
        self._mode = command.mode

    def _publish_state(self, now, frame, command):
        nan = float('nan')
        window = self.timing.window()
        d = command.decision
        m = DriveState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.mode, m.reason, m.model, m.backend = command.mode, command.reason, self.model.name, self.model.backend
        m.cmd_speed_mps, m.cmd_steer_rad = float(command.speed_mps), float(command.steering_rad)
        m.policy_speed_mps = d.speed_mps if d else nan
        m.policy_steer_rad = d.steering_rad if d else nan
        m.measured_speed_mps = nan if self.speed is None else float(self.speed)
        m.guard_stop = bool(d.stop) if d else False
        m.red_probability = d.red_probability if d else nan
        m.bridge_state = self.bridge_state
        m.camera_age_s = nan if frame is None else float(now - frame.capture_mono)
        scan_age = nan if self.scan_stamp_ns is None else (self.get_clock().now().nanoseconds - self.scan_stamp_ns) * 1e-9
        m.scan_age_s = float(scan_age) if -1.0 < scan_age < 60.0 else nan        # a stamp from another clock says nothing
        m.speed_age_s = nan if self.speed_t is None else float(now - self.speed_t)
        m.bridge_age_s = nan if self.bridge_t is None else float(now - self.bridge_t)
        m.tick_ms_median, m.tick_ms_max = float(window['tick_ms_median']), float(window['tick_ms_max'])
        m.picture_ms, m.policy_ms, m.guard_ms = float(window['picture_ms']), float(window['policy_ms']), float(window['guard_ms'])
        m.period_ms_max = float(window['period_ms_max'])
        m.ticks, m.model_steps = self.timing.ticks, self.driver.model_steps
        m.late_ticks, m.stale_ticks = self.timing.late_ticks, self.driver.stale_ticks
        frames = int(self.camera.received)
        m.camera_frames = frames
        m.camera_fps = float((frames - self._frames_before) / max(1e-3, now - self._frames_t))
        self._frames_before, self._frames_t = frames, now
        self.state_pub.publish(m)
        self._states += 1
        if self._states_per_report and self._states % self._states_per_report == 0:
            self.get_logger().info(
                f'{m.mode}{" (" + m.reason + ")" if m.reason else ""}: cmd {m.cmd_speed_mps:.2f} m/s {math.degrees(m.cmd_steer_rad):+.1f} deg, '
                f'measured {m.measured_speed_mps:.2f} m/s'
                + (f', yaw rate {"none yet" if self.yaw_rate is None else f"{self.yaw_rate:+.2f} rad/s"}' if self.yaw_source else '')
                + f'; tick {m.tick_ms_median:.1f} ms (max {m.tick_ms_max:.1f}), '
                f'camera {m.camera_fps:.0f} fps {m.camera_age_s * 1e3:.0f} ms old; late {m.late_ticks}, stale {m.stale_ticks} of {m.ticks} ticks')

    def stop_car(self):
        """Speed 0 before leaving. vesc_bridge stops the car by itself 0.2 s after the last command; this makes the end clean."""
        if rclpy.ok():
            for _ in range(3):
                self._send(0.0, 0.0)
                time.sleep(0.03)

    def close(self):
        if self.recorder:
            steps = self.recorder.close()
            self.get_logger().info(f'recorded {steps} model steps in {self.recorder.folder}'
                                   + (' (stopped at its limit)' if self.recorder.full else ''))
        self.camera.close()
        self.inputs.destroy_node()
        self.destroy_node()


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(args=None):
    # as vesc_bridge: Ctrl+C / SIGTERM raise KeyboardInterrupt and the context stays valid for the last command
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)
    node = None
    try:
        node = DriveCore()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            if node.fatal:
                node.get_logger().error(node.fatal)
            else:
                node.stop_car()
            node.close()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
