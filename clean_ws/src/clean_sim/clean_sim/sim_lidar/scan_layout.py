"""Resample the Unity 2D LiDAR into the layout recorded from the SLLIDAR T1.

Recorded /scan (sllidar_ros2, angle_compensate=true, frame_id=laser):
  2160 samples, angle_min=-pi, angle_max=+pi, angle_increment=2*pi/2159,
  range_min=0.05 m, range_max=40 m, invalid returns are +inf, intensities are
  present. In the raw scan, angle 0 points to the vehicle rear (the controller
  applies scan_yaw_deg=180) and the mount blocks about +-45.5 deg around it.

Unity LIDAR.cs sample j points at vehicle angle (counter-clockwise, 0=front)
  Min + j*Res            when MinimumAngularRange <= 0
  Min - j*Res            otherwise
with ranges in metres, "inf" for misses or hits closer than MinimumLinearRange.
"""
import base64
from dataclasses import dataclass
import gzip
import io
import math

import numpy as np

RECORDED_SAMPLES = 2160
RECORDED_ANGLE_MIN = -math.pi
RECORDED_ANGLE_MAX = math.pi
RECORDED_RANGE_MIN = 0.05
RECORDED_RANGE_MAX = 40.0
RECORDED_FRAME_ID = 'laser'
MAX_DECODED_BYTES = 4 * 1024 * 1024


def decode_array(encoded, max_bytes=MAX_DECODED_BYTES):
    """Unity DataCompressor: string[] -> newline UTF-8 -> gzip -> base64."""
    if not isinstance(encoded, str) or not encoded:
        raise ValueError('empty LiDAR array')
    compressed = base64.b64decode(encoded, validate=True)
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError('decoded LiDAR array exceeds %d bytes' % max_bytes)
    text = raw.decode('utf-8')
    if not text.strip():
        raise ValueError('empty LiDAR array')
    values = np.array(text.split(), dtype=np.float32)
    if np.isnan(values).any():
        raise ValueError('LiDAR array contains NaN')
    return values


@dataclass(frozen=True)
class UnityLayout:
    min_angle_deg: float
    max_angle_deg: float
    resolution_deg: float

    def __post_init__(self):
        if not (math.isfinite(self.min_angle_deg) and math.isfinite(self.max_angle_deg)
                and math.isfinite(self.resolution_deg)):
            raise ValueError('LiDAR layout must be finite')
        if self.resolution_deg <= 0 or self.max_angle_deg <= self.min_angle_deg:
            raise ValueError('LiDAR layout needs resolution > 0 and max > min')

    @property
    def nominal_samples(self):
        # LIDAR.cs CountMeasurements: RoundToInt((Max - Min) / Resolution) + 1 (rounded, so 360 / 0.1666667 gives 2161)
        return int(round((self.max_angle_deg - self.min_angle_deg) / self.resolution_deg)) + 1

    @property
    def step_deg(self):
        return self.resolution_deg if self.min_angle_deg <= 0 else -self.resolution_deg

    def covers_full_circle(self, samples):
        return (samples - 1) * self.resolution_deg >= 360.0 - self.resolution_deg * 0.5

    @classmethod
    def parse(cls, text):
        parts = [float(v) for v in str(text).split()]
        if len(parts) != 3:
            raise ValueError('expected "min max resolution"')
        return cls(*parts)


def wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


def wrap_rad(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class ScanResampler:
    """Nearest-neighbour map from the recorded angle grid to Unity samples."""

    def __init__(self, layout, unity_samples, scan_yaw_deg=180.0,
                 blind_center_deg=0.0, blind_half_deg=45.5,
                 samples=RECORDED_SAMPLES, angle_min=RECORDED_ANGLE_MIN,
                 angle_max=RECORDED_ANGLE_MAX):
        if unity_samples < 1 or samples < 2:
            raise ValueError('sample counts must be positive')
        self.layout = layout
        self.unity_samples = int(unity_samples)
        self.samples = int(samples)
        self.angle_min = float(angle_min)
        self.angle_max = float(angle_max)
        self.angle_increment = (self.angle_max - self.angle_min) / (self.samples - 1)
        raw = self.angle_min + np.arange(self.samples, dtype=np.float64) * self.angle_increment
        vehicle_deg = np.degrees(raw) + float(scan_yaw_deg)
        # Position along the Unity sweep in samples, folded onto one turn [0, period).
        period = 360.0 / layout.resolution_deg
        position = np.mod((vehicle_deg - layout.min_angle_deg) / layout.step_deg, period)
        index = np.rint(position).astype(np.int64)
        period_int = int(round(period))
        if abs(period - period_int) < 1e-6:
            index[index == period_int] = 0  # just short of sample 0 on the circle
            if layout.covers_full_circle(self.unity_samples):
                index = np.mod(index, period_int)
        covered = (index >= 0) & (index < self.unity_samples)
        safe_index = np.clip(index, 0, self.unity_samples - 1)
        sampled_deg = layout.min_angle_deg + layout.step_deg * safe_index
        covered &= np.abs(wrap_deg(sampled_deg - vehicle_deg)) <= layout.resolution_deg * 0.5 + 1e-6
        blind = np.abs(wrap_rad(raw - math.radians(blind_center_deg))) < math.radians(blind_half_deg)
        self.index = safe_index
        self.valid = covered & ~blind
        self.covered_fraction = float(covered.mean())
        self.blind_fraction = float(blind.mean())

    def resample(self, unity_ranges, unity_intensities=None, range_min=RECORDED_RANGE_MIN,
                 range_max=RECORDED_RANGE_MAX, default_intensity=47.0):
        if len(unity_ranges) != self.unity_samples:
            raise ValueError('expected %d Unity samples, got %d' % (self.unity_samples, len(unity_ranges)))
        picked = np.asarray(unity_ranges, dtype=np.float32)[self.index]
        usable = self.valid & np.isfinite(picked) & (picked >= range_min) & (picked <= range_max)
        ranges = np.where(usable, picked, np.float32(np.inf)).astype(np.float32)
        if unity_intensities is not None and len(unity_intensities) == self.unity_samples:
            intensity = np.asarray(unity_intensities, dtype=np.float32)[self.index]
        else:
            intensity = np.full(self.samples, default_intensity, dtype=np.float32)
        intensities = np.where(usable, intensity, np.float32(0.0)).astype(np.float32)
        return ranges, intensities
