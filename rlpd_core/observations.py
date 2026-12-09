"""Sensor and actuator units shared by archive conversion and Unity collection."""
from dataclasses import dataclass
import math

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ActionScale:
    steer_min: float = -math.radians(25)
    steer_max: float = math.radians(25)
    speed_min: float = 0.0
    speed_max: float = 1.1

    def __post_init__(self):
        if not np.isfinite([*self.low, *self.high]).all() or np.any(self.high <= self.low):
            raise ValueError("physical action bounds must be finite and increasing")

    @property
    def low(self):
        return np.array([self.steer_min, self.speed_min], np.float32)

    @property
    def high(self):
        return np.array([self.steer_max, self.speed_max], np.float32)

    def normalize(self, action_phys):
        action = _action_array(action_phys)
        return np.clip(2.0 * (action - self.low) / (self.high - self.low) - 1.0, -.999, .999)

    def physical(self, action_norm):
        action = np.clip(_action_array(action_norm), -1.0, 1.0)
        return self.low + 0.5 * (action + 1.0) * (self.high - self.low)


def _action_array(value):
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape[-1:] != (2,) or not np.isfinite(arr).all():
        raise ValueError("expected finite [..., steering, speed] action pairs")
    return arr


def normalize_lidar(scan):
    """Ordered raw ranges in metres. Preserve the nearest return in each angular bin."""
    ranges = np.asarray(scan, np.float32)
    if ranges.ndim < 1 or ranges.shape[-1] < 360:
        raise ValueError("expected at least 360 ordered scan rays")
    ranges = np.nan_to_num(ranges, nan=15.0, posinf=15.0, neginf=15.0)
    np.clip(ranges, 0, 15, out=ranges)
    starts = np.arange(360) * ranges.shape[-1] // 360
    return np.minimum.reduceat(ranges, starts, axis=-1) / 15.0


def rgb_image(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    pixels = np.asarray(image)
    if pixels.dtype != np.uint8 or pixels.ndim != 3:
        raise ValueError("expected an RGB uint8 image (CHW or HWC)")
    if pixels.shape[-1] != 3 and pixels.shape[0] == 3:
        pixels = np.moveaxis(pixels, 0, -1)
    if pixels.shape[-1] != 3:
        raise ValueError("expected three RGB channels")
    return Image.fromarray(pixels)


def fpv_uint8(image):
    pixels = rgb_image(image).resize((320, 180), Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(pixels).transpose(2, 0, 1))

