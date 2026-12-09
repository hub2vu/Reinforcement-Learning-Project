"""camera_node: stand-alone camera test (stage 3). Not started while driving: drive_core owns the camera.

car (source: depthai)        OAK-D Lite in this process. The device MJPEG (same 640x360 image) is published
                             as it is on /clean/debug/camera/compressed at the camera rate - no host
                             encoding. The BGR frames that drive_core will use are pulled at process_rate_hz
                             and measured (rate, capture age, exposure, brightness).
sim (source: ros_compressed) /oak/rgb/image_raw/compressed is decoded at process_rate_hz exactly like
                             drive_core will (IMREAD_REDUCED_COLOR_2) and re-encoded at debug_rate_hz.

Every report_period_sec one log line: input rate, processed rate, capture age p50/p95, decode ms,
brightness (V mean of the lower 2/3, [::4, ::4] subsample).
"""
from collections import deque
import math
import os
import signal
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage

from .frame_source import DepthAISource, RosCompressedSource, to_uint8_array

# reliable depth 1: viewers with the default QoS (rqt_image_view, rviz2) and best-effort ones (ros2 topic hz)
# both connect; with KEEP_LAST 1 a slow viewer only loses frames, it never blocks the publisher.
DEBUG_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.VOLATILE)


def brightness_v(image):
    """Mean of V = max(B, G, R) over the lower 2/3, every 4th pixel (same as drive_core)."""
    h = image.shape[0]
    sub = image[h // 3::4, ::4]
    return float(sub.max(axis=2).mean())


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else math.nan


class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')
        dp = self.declare_parameter
        dp('source', 'ros_compressed')        # depthai | ros_compressed
        dp('width', 640)
        dp('height', 360)
        dp('fps', 30.0)
        dp('isp_num', 1)
        dp('isp_den', 3)
        dp('orientation', 'AUTO')             # AUTO = device default = depthai_ros_driver default (team images)
        dp('device_id', '')
        dp('mjpeg_quality', 80)
        dp('input_topic', '/oak/rgb/image_raw/compressed')
        dp('decode_reduction', 2)
        dp('debug_topic', '/clean/debug/camera/compressed')
        dp('debug_rate_hz', 5.0)              # ros_compressed only (car publishes every device MJPEG)
        dp('process_rate_hz', 20.0)
        dp('report_period_sec', 5.0)
        dp('snapshot_path', '')               # '' = off; PNG of one processed frame after 2 s
        gp = lambda name: self.get_parameter(name).value  # noqa: E731

        self.kind = str(gp('source'))
        width, height = int(gp('width')), int(gp('height'))
        self.debug_pub = self.create_publisher(CompressedImage, str(gp('debug_topic')), DEBUG_QOS)
        self.frame_id = 'oak_rgb_640x360'
        self.snapshot_path = os.path.expanduser(str(gp('snapshot_path')))
        self.start_mono = time.monotonic()
        self.processed = 0
        self.debug_sent = 0
        self.last_seq = None
        self.ages = deque(maxlen=600)
        self.decode_ms = deque(maxlen=600)
        self.process_ms = deque(maxlen=600)
        self.last_v = math.nan
        self.last_exposure = (math.nan, math.nan)
        self._last_report = (time.monotonic(), 0, 0, 0)
        self._quality = int(gp('mjpeg_quality'))
        if self.kind == 'depthai':
            self.source = DepthAISource(width, height, float(gp('fps')), int(gp('isp_num')), int(gp('isp_den')),
                                        str(gp('orientation')), mjpeg_quality=self._quality,
                                        on_mjpeg=self._publish_mjpeg, device_id=str(gp('device_id')),
                                        logger=self.get_logger()).start()
            self.get_logger().info('camera: ' + self.source.info)
            self._debug_period = None
        elif self.kind == 'ros_compressed':
            self.source = RosCompressedSource(self, str(gp('input_topic')), width, height,
                                              int(gp('decode_reduction'))).start()
            self.get_logger().info(f'camera: {self.source.topic} -> decode 1/{int(gp("decode_reduction"))} '
                                   f'to {width}x{height} at <= {float(gp("process_rate_hz")):g} Hz')
            rate = float(gp('debug_rate_hz'))
            self._debug_period = 1.0 / rate if rate > 0 else None
            self._next_debug = 0.0
            import cv2
            self._cv2 = cv2
        else:
            raise ValueError(f"source must be 'depthai' or 'ros_compressed', got {self.kind!r}")
        self.create_timer(1.0 / float(gp('process_rate_hz')), self._process)
        self.create_timer(float(gp('report_period_sec')), self._report)

    # car: device MJPEG -> debug topic, called from the OAK thread
    def _publish_mjpeg(self, data, capture_mono, seq):
        msg = CompressedImage()
        msg.header.stamp = self._stamp(capture_mono)
        msg.header.frame_id = self.frame_id
        msg.format = 'bgr8; jpeg compressed bgr8'
        msg.data = to_uint8_array(data)
        self.debug_pub.publish(msg)
        self.debug_sent += 1

    def _stamp(self, capture_mono):
        age_ns = int((time.monotonic() - capture_mono) * 1e9)
        return Time(nanoseconds=self.get_clock().now().nanoseconds - max(0, age_ns)).to_msg()

    def _process(self):
        t0 = time.perf_counter()
        frame = self.source.latest()
        if frame is None or frame.seq == self.last_seq:
            return
        self.last_seq = frame.seq
        now = time.monotonic()
        self.processed += 1
        self.ages.append((now - frame.capture_mono) * 1e3)
        if frame.decode_ms:
            self.decode_ms.append(frame.decode_ms)
        self.last_v = brightness_v(frame.image)
        self.last_exposure = (frame.exposure_us, frame.iso)
        self.process_ms.append((time.perf_counter() - t0) * 1e3)
        if self._debug_period is not None and now >= self._next_debug:
            self._next_debug = now + self._debug_period
            ok, buf = self._cv2.imencode('.jpg', frame.image, [self._cv2.IMWRITE_JPEG_QUALITY, self._quality])
            if ok:
                msg = CompressedImage()
                msg.header.stamp = self._stamp(frame.capture_mono)
                msg.header.frame_id = self.frame_id
                msg.format = 'bgr8; jpeg compressed bgr8'
                msg.data = to_uint8_array(buf)
                self.debug_pub.publish(msg)
                self.debug_sent += 1
        if self.snapshot_path and now - self.start_mono >= 2.0:
            self._save_snapshot(frame.image)

    def _save_snapshot(self, image):
        import cv2
        path, self.snapshot_path = self.snapshot_path, ''
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        if cv2.imwrite(path, image):
            self.get_logger().info(f'snapshot {image.shape[1]}x{image.shape[0]} -> {path}')
        else:
            self.get_logger().error(f'could not write snapshot {path}')

    def _report(self):
        now = time.monotonic()
        t_prev, rx_prev, proc_prev, dbg_prev = self._last_report
        dt = max(1e-6, now - t_prev)
        rx = self.source.received
        self._last_report = (now, rx, self.processed, self.debug_sent)
        error = getattr(self.source, 'error', None)
        if rx == rx_prev:
            self.get_logger().warning(f'camera: no frames in the last {dt:.1f} s'
                                      + (f' ({error})' if error else ''))
            return
        exposure_us, iso = self.last_exposure
        extra = (f', exposure {exposure_us / 1e3:.1f} ms ISO {iso:.0f}' if math.isfinite(exposure_us) else '')
        skew = getattr(self.source, 'clock_skew', 0)
        if skew:   # e.g. a bag replay with old stamps: ages are then measured from arrival only
            extra += f', {skew} stamps not usable (age from arrival)'
        decode = (f', decode p50 {percentile(self.decode_ms, 50):.1f} / p95 {percentile(self.decode_ms, 95):.1f} ms'
                  if self.decode_ms else '')
        self.get_logger().info(
            f'camera: in {(rx - rx_prev) / dt:.1f} Hz, processed {(self.processed - proc_prev) / dt:.1f} Hz, '
            f'debug {(self.debug_sent - dbg_prev) / dt:.1f} Hz, capture age p50 {percentile(self.ages, 50):.0f} / '
            f'p95 {percentile(self.ages, 95):.0f} ms{decode}, process p95 {percentile(self.process_ms, 95):.2f} ms, '
            f'V {self.last_v:.0f}{extra}')
        self.decode_ms.clear()
        self.ages.clear()
        self.process_ms.clear()

    def destroy_node(self):
        self.source.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CameraNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
