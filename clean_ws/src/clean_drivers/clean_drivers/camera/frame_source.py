"""Camera frame sources shared by camera_node (stage 3) and drive_core (stage 4).

Both give the newest frame as 640x360 BGR uint8 in the same pixel frame as the 1112 BEV calibration
scaled by 0.5 (u_1280 = 2*u_640 + 0.5), so the consumer code is identical on the car and in the sim.

  DepthAISource       (car)  OAK-D Lite opened in this process (depthai 2.x). ColorCamera 1080P ->
                             ISP 1/3 = 640x360 on the device, preview BGR interleaved: no host resize or
                             colour conversion. Optional on-device MJPEG of the same image (camera_node).
                             Optional gyro of the OAK's own IMU from the same device (drive_core, for a
                             model that takes the yaw rate): gyro_hz > 0, read with gyro().
  RosCompressedSource (sim)  /oak/rgb/image_raw/compressed (sim_oak, 1280x720 JPEG). The callback only
                             stores the message; latest() decodes the newest one once with
                             IMREAD_REDUCED_COLOR_2 (libjpeg scaled decode straight to 640x360).

Times are time.monotonic() seconds. capture_mono is the best estimate of the exposure time:
DepthAI device timestamps are synced to the host steady clock (= CLOCK_MONOTONIC); for the ROS
source the header stamp age at arrival is subtracted from the arrival time.
"""
import array
from dataclasses import dataclass
import math
import threading
import time
from typing import Optional

import numpy as np

ORIENTATIONS = ('AUTO', 'NORMAL', 'ROTATE_180_DEG', 'HORIZONTAL_MIRROR', 'VERTICAL_FLIP')
GYRO_MESSAGES_PER_S = 20.0     # the gyro samples come in groups: this many messages a second wake the reading thread


@dataclass
class Frame:
    image: np.ndarray            # (H, W, 3) uint8 BGR
    seq: int
    capture_mono: float
    arrival_mono: float
    exposure_us: float = math.nan
    iso: float = math.nan
    decode_ms: float = 0.0


def to_uint8_array(data) -> array.array:
    """bytes or uint8 ndarray -> array('B'), which rclpy's uint8[] setter takes as is
    (any other sequence is checked element by element in Python: ~ms per JPEG)."""
    out = array.array('B')
    out.frombytes(data.tobytes() if isinstance(data, np.ndarray) else bytes(data))
    return out


class RosCompressedSource:
    """Newest sensor_msgs/CompressedImage, decoded lazily (sim)."""

    name = 'ros_compressed'

    def __init__(self, node, topic='/oak/rgb/image_raw/compressed', width=640, height=360, reduction=2,
                 callback_group=None):
        import cv2
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage
        self._cv2 = cv2
        self._clock = node.get_clock()
        self.size = (int(width), int(height))
        flags = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
                 8: cv2.IMREAD_REDUCED_COLOR_8}
        if int(reduction) not in flags:
            raise ValueError(f'decode reduction must be 1, 2, 4 or 8, got {reduction}')
        self._flag = flags[int(reduction)]
        self._pending = None          # (msg, arrival_mono, capture_mono, seq) - replaced atomically
        self._decoded: Optional[Frame] = None
        self._seq = 0
        self.received = 0
        self.decoded = 0
        self.resized = 0
        self.decode_errors = 0
        self.clock_skew = 0
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.subscription = node.create_subscription(CompressedImage, topic, self._on_msg, qos,
                                                     callback_group=callback_group)
        self.topic = topic

    def start(self):
        return self

    def _on_msg(self, msg):
        arrival = time.monotonic()
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        age = (self._clock.now().nanoseconds - stamp_ns) * 1e-9
        if not 0.0 <= age <= 2.0:
            self.clock_skew += 1
            age = 0.0
        self._seq += 1
        self.received += 1
        self._pending = (msg, arrival, arrival - age, self._seq)

    def latest(self) -> Optional[Frame]:
        pending = self._pending
        if pending is None:
            return None
        if self._decoded is not None and self._decoded.seq == pending[3]:
            return self._decoded
        msg, arrival, capture, seq = pending
        t0 = time.perf_counter()
        image = self._cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), self._flag)
        if image is None or image.ndim != 3:
            self.decode_errors += 1
            return self._decoded
        if (image.shape[1], image.shape[0]) != self.size:
            image = self._cv2.resize(image, self.size, interpolation=self._cv2.INTER_AREA)
            self.resized += 1
        self.decoded += 1
        self._decoded = Frame(image, seq, capture, arrival, decode_ms=(time.perf_counter() - t0) * 1e3)
        return self._decoded

    def close(self):
        pass


class DepthAISource:
    """OAK-D Lite in this process (depthai 2.x API). One process only can own the device.

    gyro_hz > 0: the device's IMU sends its raw gyroscope at that rate (the BMI270 of the OAK-D Lite takes 25, 50,
    100, 200 or 250), a few samples per message. gyro() gives the mean of the newest message in the sensor's own
    axes; which axis is the car's yaw is the caller's business (car.yaml). 0: the IMU is not touched."""

    name = 'depthai'

    def __init__(self, width=640, height=360, fps=30.0, isp_num=1, isp_den=3, orientation='AUTO',
                 mjpeg_quality=0, on_mjpeg=None, device_id='', logger=None, gyro_hz=0.0):
        if orientation not in ORIENTATIONS:
            raise ValueError(f'orientation must be one of {ORIENTATIONS}, got {orientation!r}')
        if (1920 * isp_num) % isp_den or (1080 * isp_num) % isp_den:
            raise ValueError(f'ISP scale {isp_num}/{isp_den} does not divide 1920x1080 exactly')
        if (1920 * isp_num // isp_den, 1080 * isp_num // isp_den) != (width, height):
            raise ValueError(f'ISP {isp_num}/{isp_den} of 1920x1080 is not {width}x{height}: the BEV calibration '
                             'needs the full field of view scaled, not cropped')
        self.size = (int(width), int(height))
        self.fps = float(fps)
        self.isp = (int(isp_num), int(isp_den))
        self.orientation = orientation
        self.mjpeg_quality = int(mjpeg_quality)
        self.on_mjpeg = on_mjpeg
        self.device_id = str(device_id)
        self.gyro_hz = float(gyro_hz)
        if not 0.0 <= self.gyro_hz <= 400.0:
            raise ValueError(f'gyro_hz must be 0 (off) .. 400, got {gyro_hz}')
        self._gyro = None             # (x, y, z [rad/s], arrival_mono) - replaced atomically
        self.gyro_samples = 0
        self._log = logger
        self._latest: Optional[Frame] = None
        self._stop = threading.Event()
        self._threads = []
        self.device = None
        self.error = None
        self.received = 0
        self.mjpeg_received = 0
        self.clock_skew = 0
        self.info = ''

    def start(self):
        try:
            import depthai as dai
        except ImportError as error:
            raise RuntimeError('depthai is not importable in this environment (pip install depthai==2.*; '
                               'check diag_readonly.sh 1-3)') from error
        if not dai.__version__.startswith('2.'):
            raise RuntimeError(f'depthai {dai.__version__}: DepthAISource is written for the 2.x API')
        self._dai = dai
        sockets = dai.CameraBoardSocket
        rgb_socket = sockets.CAM_A if hasattr(sockets, 'CAM_A') else sockets.RGB
        pipeline = dai.Pipeline()
        cam = pipeline.create(dai.node.ColorCamera)
        cam.setBoardSocket(rgb_socket)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam.setIspScale(*self.isp)
        cam.setFps(self.fps)
        if self.orientation != 'AUTO':
            cam.setImageOrientation(getattr(dai.CameraImageOrientation, self.orientation))
        cam.setPreviewSize(*self.size)
        cam.setPreviewKeepAspectRatio(True)
        cam.setInterleaved(True)
        cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
        xout = pipeline.create(dai.node.XLinkOut)
        xout.setStreamName('bgr')
        xout.input.setBlocking(False)
        xout.input.setQueueSize(1)
        cam.preview.link(xout.input)
        if self.mjpeg_quality > 0:
            cam.setVideoSize(*self.size)
            enc = pipeline.create(dai.node.VideoEncoder)
            enc.setDefaultProfilePreset(self.fps, dai.VideoEncoderProperties.Profile.MJPEG)
            enc.setQuality(self.mjpeg_quality)
            cam.video.link(enc.input)
            xjpg = pipeline.create(dai.node.XLinkOut)
            xjpg.setStreamName('mjpeg')
            enc.bitstream.link(xjpg.input)
        if self.gyro_hz > 0:
            imu = pipeline.create(dai.node.IMU)
            imu.enableIMUSensor(dai.IMUSensor.GYROSCOPE_RAW, int(round(self.gyro_hz)))
            group = max(1, int(round(self.gyro_hz / GYRO_MESSAGES_PER_S)))
            imu.setBatchReportThreshold(group)
            imu.setMaxBatchReports(max(10, 2 * group))
            ximu = pipeline.create(dai.node.XLinkOut)
            ximu.setStreamName('gyro')
            ximu.input.setBlocking(False)
            ximu.input.setQueueSize(2)
            imu.out.link(ximu.input)
        if self.device_id:
            self.device = dai.Device(pipeline, dai.DeviceInfo(self.device_id))
        else:
            self.device = dai.Device(pipeline)
        try:
            usb = self.device.getUsbSpeed().name
        except Exception:  # noqa: BLE001 - informational only
            usb = '?'
        self.info = (f'depthai {dai.__version__}, device {self.device.getMxId()}, usb {usb}, '
                     f'{self.size[0]}x{self.size[1]} @ {self.fps:g} fps, ISP {self.isp[0]}/{self.isp[1]}, '
                     f'orientation {self.orientation}' + (f', MJPEG q{self.mjpeg_quality}' if self.mjpeg_quality else ''))
        if self.gyro_hz > 0:
            try:
                imu_name = str(self.device.getConnectedIMU())
            except Exception:  # noqa: BLE001 - informational only (an older depthai does not tell)
                imu_name = '?'
            self.info += f', gyro of IMU {imu_name} @ {self.gyro_hz:g} Hz'
        streams = [('bgr', self._on_bgr)] + ([('mjpeg', self._on_mjpeg)] if self.mjpeg_quality > 0 else [])
        streams += [('gyro', self._on_gyro)] if self.gyro_hz > 0 else []
        for name, handler in streams:
            queue = self.device.getOutputQueue(name=name, maxSize=2 if name == 'gyro' else 1, blocking=False)
            thread = threading.Thread(target=self._run, args=(name, queue, handler), name=f'oak-{name}', daemon=True)
            thread.start()
            self._threads.append(thread)
        return self

    def _capture_time(self, message, arrival):
        try:
            capture = message.getTimestamp().total_seconds()
        except Exception:  # noqa: BLE001 - very old firmware without timestamps
            return arrival
        if not 0.0 <= arrival - capture <= 2.0:
            self.clock_skew += 1
            return arrival
        return capture

    def _run(self, name, queue, handler):
        while not self._stop.is_set():
            try:
                message = queue.get()          # blocks; device.close() makes it raise
            except Exception as error:  # noqa: BLE001 - XLink errors are RuntimeError subclasses
                if not self._stop.is_set():
                    self.error = f'{name}: {error}'
                    if self._log is not None:
                        self._log.error(f'OAK stream {name} stopped: {error}')
                return
            handler(message, time.monotonic())

    def _on_bgr(self, frame, arrival):
        image = frame.getCvFrame()
        try:
            exposure_us = frame.getExposureTime().total_seconds() * 1e6
            iso = float(frame.getSensitivity())
        except Exception:  # noqa: BLE001 - optional metadata
            exposure_us, iso = math.nan, math.nan
        self.received += 1
        self._latest = Frame(image, frame.getSequenceNum(), self._capture_time(frame, arrival), arrival,
                             exposure_us, iso)

    def _on_mjpeg(self, packet, arrival):
        self.mjpeg_received += 1
        if self.on_mjpeg is not None:
            self.on_mjpeg(packet.getData(), self._capture_time(packet, arrival), packet.getSequenceNum())

    def _on_gyro(self, message, arrival):
        x = y = z = 0.0
        count = 0
        for packet in message.packets:
            sample = packet.gyroscope
            x, y, z, count = x + sample.x, y + sample.y, z + sample.z, count + 1
        if count:
            self.gyro_samples += count
            self._gyro = (x / count, y / count, z / count, arrival)

    def latest(self) -> Optional[Frame]:
        return self._latest

    def gyro(self):
        """(x, y, z [rad/s] in the IMU's own axes, arrival time.monotonic()): the mean of the newest message's
        samples, or None while none has come (gyro_hz 0, or a device without an IMU)."""
        return self._gyro

    def close(self):
        self._stop.set()
        if self.device is not None:
            try:
                self.device.close()
            except Exception:  # noqa: BLE001 - closing anyway
                pass
        for thread in self._threads:
            thread.join(timeout=2.0)
        self.device = None
