"""Ground-truth track geometry and transition rewards for both replay sources."""
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RewardWeights:
    progress: float = 1.0
    lateral: float = 1.0
    heading: float = 0.25
    steering_change: float = 0.05
    alive: float = 0.1
    crash: float = 15.0


DEFAULT_WEIGHTS = RewardWeights()
STAGE2_WEIGHTS = RewardWeights(progress=2.5, alive=-0.1)


def reward_weights(values=None):
    """RewardWeights from a mapping such as the `reward` section of a stage file (None = the stage 1 weights)."""
    if values is None:
        return DEFAULT_WEIGHTS
    if isinstance(values, RewardWeights):
        return values
    weights = RewardWeights(**{key: float(value) for key, value in values.items()})
    if not all(math.isfinite(v) for v in asdict(weights).values()):
        raise ValueError("reward weights must be finite")
    return weights


class Centerline:
    """Projection onto consecutive waypoints in Unity's rear-axle (x,z) map frame.

    CSV columns x,y are metres. Order points forward and repeat the first point
    as the last for a loop. An open practice lane has no artificial closing edge.
    """
    def __init__(self, points):
        points = np.asarray(points, np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("centerline requires at least two finite x,y points")
        self.closed = bool(np.array_equal(points[0], points[-1]))
        self.starts = points[:-1]
        self.segments = np.diff(points, axis=0)
        self.lengths = np.linalg.norm(self.segments, axis=1)
        if np.any(self.lengths < 1e-7):
            raise ValueError("duplicate consecutive waypoints in centerline")
        self.tangents = self.segments / self.lengths[:, None]
        self.distances = np.r_[0.0, np.cumsum(self.lengths)]
        self.length = float(self.distances[-1])

    @classmethod
    def from_csv(cls, path):
        rows = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8-sig")
        if not {"x", "y"}.issubset(rows.dtype.names or ()):
            raise ValueError(f"{path}: expected CSV header x,y")
        return cls(np.column_stack((rows["x"], rows["y"])))

    def state(self, x, y, yaw, speed, crash=False):
        """yaw in radians CCW from +x, signed longitudinal ground speed in m/s."""
        if not np.isfinite((x, y, yaw, speed)).all():
            raise ValueError("track pose and speed must be finite")
        delta = np.array((x, y)) - self.starts
        along = np.clip(np.einsum("ij,ij->i", delta, self.tangents), 0, self.lengths)
        offset = delta - along[:, None] * self.tangents
        i = int(np.argmin(np.einsum("ij,ij->i", offset, offset)))
        tx, ty = self.tangents[i]
        yaw_error = math.remainder(yaw - math.atan2(ty, tx), 2 * math.pi)
        return dict(d_lat=float(tx * offset[i, 1] - ty * offset[i, 0]),
                    heading_error=yaw_error, v_progress=float(speed * math.cos(yaw_error)),
                    route_s=float(self.distances[i] + along[i]), crash=bool(crash))


def priv_state(state_info, priv_dim):
    """Optional critic-only state in stable column order."""
    if priv_dim not in (0, 1, 2, 3):
        raise ValueError("priv_dim must be 0..3 (d_lat, heading_error, v_progress)")
    keys = ("d_lat", "heading_error", "v_progress")[:priv_dim]
    return np.asarray([state_info[k] for k in keys], np.float32)


def proximity_bonus(distance, rule):
    """Clipped bonus for distance to the expert path, in metres; also accepts arrays for replay relabels."""
    return rule["proximity_peak"] * np.maximum(0., 1. - (distance / rule["proximity_radius_m"])**2)


def compute_reward(state_info, action_norm, prev_action_norm, weights=DEFAULT_WEIGHTS):
    """Evaluate the outcome of action[t] at the resulting pose (and contact) t+1.

    state_info["v_target"] (optional): the target speed of the zone that pose lies in (rlpd_core/zones.py). With
    one, the progress weight multiplies target - |v_progress - target| instead of v_progress.
    state_info["path_weights"] (optional): {"lateral", "heading"} of that zone, in place of the weights' own.
    state_info["slow"] (optional): {"below", "weight", ...} of that zone: weight * (below - v_progress) is taken
    off while the car is slower than `below`.
    """
    steering_change = abs(float(action_norm[0]) - float(prev_action_norm[0]))
    target = state_info.get("v_target")
    paid = state_info["v_progress"] if target is None else target - abs(state_info["v_progress"] - target)
    path = state_info.get("path_weights") or {}
    reward = (weights.progress * paid
              - path.get("lateral", weights.lateral) * state_info["d_lat"] ** 2
              - path.get("heading", weights.heading) * abs(state_info["heading_error"])
              - weights.steering_change * steering_change
              + weights.alive - weights.crash * bool(state_info["crash"]))
    if "proximity_peak" in path:
        reward += proximity_bonus(state_info["d_lat"], path)
    slow = state_info.get("slow")
    if slow:
        reward -= slow["weight"] * max(0.0, slow["below"] - state_info["v_progress"])
    if not math.isfinite(reward):
        raise ValueError("nonfinite transition reward")
    return float(reward)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bundled_track(scenario):
    sources = {"Data--FullLap_Empty", "Data--FullLap_Boxes", "Data--TrafficSignal",
               "Data--ConeZigzag", "Data--ConeCurve"}
    if scenario not in sources:
        raise ValueError(f"No bundled waypoints for {scenario}; supply a centerline CSV")
    path = Path(__file__).resolve().parents[1] / "config" / "tracks" / (scenario + ".csv")
    if not path.is_file():
        raise FileNotFoundError(f"No bundled waypoints for {scenario}; supply a centerline CSV")
    return path


def replay_contract(bev_checkpoint, action_scale, centerlines, exclude_red_light_stops=True, offtrack_m=.55,
                    weights=DEFAULT_WEIGHTS):
    return {
        "version": 1, "offtrack_m": float(offtrack_m), "bev_sha256": file_sha256(bev_checkpoint),
        "action_bounds": asdict(action_scale), "reward_weights": asdict(weights),
        "centerlines": {name: file_sha256(path) for name, path in centerlines.items()},
        "exclude_red_light_stops": bool(exclude_red_light_stops),
    }

