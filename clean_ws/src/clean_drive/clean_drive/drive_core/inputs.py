"""Sensor values -> the arrays a driving model was trained on (no ROS).

How (picture size and scale, how 2160 LiDAR ranges become 360 numbers, the speed scale) is written in the model's
spec.yaml, because it belongs to the training and not to this code. model.py reads the spec and builds these.

  Picture   camera frame, BGR uint8 -> RGB uint8 at the model's size -> float32 [1, 3, H, W]
            (uint8 [1, 3, H, W] for a model that scales the pixels itself)
  ScanSectors  the car's scan -> the same scan without the rays that hit the car itself (car.yaml, not the model's spec)
  Lidar     ranges [m] of one scan  -> float32 [1, 1, bins] in 0..1  ([1, bins] with flat=True)
  speed()   measured speed [m/s]    -> float32 [1, 1] in 0..1

Every tick does the same amount of work; the output arrays are made once and filled again.
"""
import cv2
import numpy as np

cv2.setNumThreads(1)        # the pictures are small: more threads only wake up cores between two decisions


class Picture:
    """jpeg_quality > 0: the small picture goes through JPEG at that quality before the model sees it, as every
    training picture did (make_samples.py stored them as JPEG). Without it the steering of the recorded drives moved
    by 0.1 deg on average (small CNN) to 0.6 deg (resnet18); it costs about 0.5 ms on the PC (README.md).

    mean and std None: the model takes the pixels as they are (uint8) and scales them itself."""

    def __init__(self, width, height, mean=None, std=None, jpeg_quality=0):
        self.size = (int(width), int(height))
        self.jpeg_quality = int(jpeg_quality)
        if not 0 <= self.jpeg_quality <= 100:
            raise ValueError('jpeg_quality must be 0 (off) .. 100')
        self.as_pixels = mean is None and std is None
        if self.as_pixels:
            self._tensor = np.empty((1, 3, self.size[1], self.size[0]), np.uint8)
        else:
            mean, std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
            if mean.shape != (3,) or std.shape != (3,) or not np.all(std > 0):
                raise ValueError('picture mean and std must be three numbers (RGB), std above 0')
            self._scale = (1.0 / (255.0 * std)).astype(np.float32).reshape(3, 1, 1)
            self._offset = (-mean / std).astype(np.float32).reshape(3, 1, 1)
            self._tensor = np.empty((1, 3, self.size[1], self.size[0]), np.float32)
        self.jpeg = None

    def rgb(self, frame_bgr):
        """The frame at the model's size, RGB. A larger frame is averaged down (INTER_AREA), as the training
        samples were made from the full camera picture (tools/teach/make_samples.py)."""
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
            raise ValueError(f'expected a BGR uint8 picture, got {frame_bgr.dtype} {frame_bgr.shape}')
        if (frame_bgr.shape[1], frame_bgr.shape[0]) != self.size:
            frame_bgr = cv2.resize(frame_bgr, self.size, interpolation=cv2.INTER_AREA)
        self.jpeg = None                # the JPEG the model's picture was decoded from (record.py keeps it), None without the round trip
        if self.jpeg_quality:
            self.jpeg = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])[1]
            frame_bgr = cv2.imdecode(self.jpeg, cv2.IMREAD_COLOR)
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def tensor(self, rgb):
        """(pixel / 255 - mean) / std per colour, as [1, 3, H, W] (the pixels themselves without mean and std).
        The returned array is reused by the next call."""
        if self.as_pixels:
            self._tensor[0] = rgb.transpose(2, 0, 1)
            return self._tensor
        np.multiply(rgb.transpose(2, 0, 1), self._scale, out=self._tensor[0])
        self._tensor[0] += self._offset
        return self._tensor


class Lidar:
    """rule 'nearest': the shortest range of each bin; no return counts as max_range, a negative range as 0.
    rule 'every_nth': the first ray of each bin; no return counts as max_range.
    Bin i starts at ray i * rays // bins, so any scan with at least `bins` rays in the trained order fits.

    What a training counted as "no return" beyond that (rule 'nearest' only, both off by default):
      min_range_m    a range below it (the sensor's own shortest range)
      no_return_deg  [from, to, ...] raw scan angles, the scan taken as one turn from -180 to +180 deg (0 = rear, the
                     recorded layout): every ray strictly between from and to. The training of such a model saw
                     nothing there (the mount hides that part), whatever the real sensor returns.
      keep_m, side_m the corridor ahead of the car, applied to the bins (as the training did, on its 360 values): a bin
                     whose range is above keep_m, or whose point lies farther to the side than side_m
                     (range * |sin(raw angle of the bin's middle)|, raw 0 = rear), counts as no return. 0 = off.
                     For a model trained to steer by the camera, with the LiDAR only for what stands in its way.
    flat: the array is [1, bins] and not [1, 1, bins]."""
    RULES = ('nearest', 'every_nth')

    def __init__(self, bins, max_range_m, rule, min_range_m=0.0, no_return_deg=(), flat=False, keep_m=0.0, side_m=0.0):
        if rule not in self.RULES:
            raise ValueError(f'lidar rule must be one of {self.RULES}, got {rule!r}')
        if not (bins >= 1 and np.isfinite(max_range_m) and max_range_m > 0):
            raise ValueError('lidar bins must be at least 1 and max_range_m positive')
        self.bins, self.max_range, self.rule = int(bins), float(max_range_m), rule
        self.min_range = float(min_range_m)
        sectors = [float(v) for v in (no_return_deg or ())]
        if len(sectors) % 2 or not 0.0 <= self.min_range < self.max_range:
            raise ValueError('lidar no_return_deg comes in pairs [from, to, ...] and min_range_m lies below max_range_m')
        self.sectors = [(min(a, b), max(a, b)) for a, b in zip(sectors[::2], sectors[1::2])]
        self.keep, self.side = float(keep_m or 0.0), float(side_m or 0.0)
        if self.keep < 0 or self.side < 0:
            raise ValueError('lidar keep_m and side_m are distances (0 = off)')
        if rule != 'nearest' and (self.sectors or self.min_range > 0 or self.keep > 0 or self.side > 0):
            raise ValueError("lidar min_range_m, no_return_deg, keep_m and side_m belong to rule 'nearest'")
        middle = np.radians(-180.0 + (np.arange(self.bins) + 0.5) * 360.0 / self.bins)
        self._sideways = np.abs(np.sin(middle)).astype(np.float32)
        self.flat = bool(flat)
        self._rays, self._starts, self._hidden = 0, None, None
        self._tensor = np.empty((1, 1, self.bins), np.float32)

    def tensor(self, ranges_m):
        ranges = np.asarray(ranges_m, dtype=np.float32)
        if ranges.ndim != 1 or ranges.shape[0] < self.bins:
            raise ValueError(f'expected one scan with at least {self.bins} ranges, got shape {ranges.shape}')
        if ranges.shape[0] != self._rays:
            self._rays = ranges.shape[0]
            self._starts = np.arange(self.bins) * self._rays // self.bins
            self._hidden = None
            if self.sectors:
                angles = np.linspace(-180.0, 180.0, self._rays)
                self._hidden = np.zeros(self._rays, dtype=bool)
                for low, high in self.sectors:
                    self._hidden |= (angles > low) & (angles < high)
        if self.rule == 'nearest':
            clean = np.nan_to_num(ranges, nan=self.max_range, posinf=self.max_range, neginf=0.0)
            if self.min_range > 0:
                clean[clean < self.min_range] = self.max_range
            if self._hidden is not None:
                clean[self._hidden] = self.max_range
            np.clip(clean, 0.0, self.max_range, out=clean)
            binned = self._tensor[0, 0]
            np.minimum.reduceat(clean, self._starts, out=binned)
            if self.keep > 0:
                binned[binned > self.keep] = self.max_range
            if self.side > 0:
                binned[binned * self._sideways > self.side] = self.max_range
        else:
            picked = np.nan_to_num(ranges[self._starts], nan=self.max_range, posinf=self.max_range, neginf=self.max_range)
            np.clip(picked, 0.0, self.max_range, out=self._tensor[0, 0])
        self._tensor /= np.float32(self.max_range)
        return self._tensor[0] if self.flat else self._tensor


class ScanSectors:
    """Directions of a scan that count as "no return" before the model gets it.

    On the car the LiDAR sees the car's own body: in the recordings of 2026-11-25 the rays at raw angles -59..-47 and
    45..54 deg (0 = rear) returned 6 cm in 88 % of the scans. The simulated scans the models were trained on have
    nothing there, and with those rays left in, the small model's steering on the real recordings moved by 0.9 deg
    on average. sectors_deg: flat list [from, to, from, to, ...] of raw scan angles in degrees (car.yaml)."""

    def __init__(self, sectors_deg=()):
        values = [float(v) for v in (sectors_deg or ())]
        if len(values) % 2:
            raise ValueError('scan sectors come in pairs: [from_deg, to_deg, from_deg, to_deg, ...]')
        self.sectors = [(min(a, b), max(a, b)) for a, b in zip(values[::2], values[1::2])]
        self._layout, self._rays = None, None

    def no_return(self, ranges_m, angle_min_rad, angle_increment_rad):
        """The scan with the rays of the sectors set to inf (a copy; the scan itself when there are no sectors)."""
        if not self.sectors:
            return ranges_m
        layout = (len(ranges_m), float(angle_min_rad), float(angle_increment_rad))
        if layout != self._layout:
            angles = np.degrees(layout[1] + np.arange(layout[0]) * layout[2])
            rays = np.zeros(layout[0], dtype=bool)
            for low, high in self.sectors:
                rays |= (angles >= low) & (angles <= high)
            self._layout, self._rays = layout, rays
        out = np.array(ranges_m, dtype=np.float32)
        out[self._rays] = np.inf
        return out


def speed(measured_mps, scale_mps):
    """Measured speed as the model's input: 0..1 of the fastest trained speed."""
    return np.array([[min(1.0, max(0.0, float(measured_mps) / float(scale_mps)))]], dtype=np.float32)
