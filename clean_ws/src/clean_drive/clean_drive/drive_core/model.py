"""A driving model as files, and one decision of it (no ROS).

    models/<name>/spec.yaml     what the model was trained on: picture, LiDAR bins, scales, guard numbers
                  policy.onnx   one step of the policy (its inputs and outputs: `interface` below)
                  guard.onnx    top of the picture -> probability of a red light
                  check.npz     recorded inputs with the answers the PC gave (tools/drive_bench.py compares)
    made by tools/model_export from the training results; run here with ONNX Runtime.

    model = load(folder, providers=['CPUExecutionProvider'], threads=1, jpeg_as_trained=True)
    model.reset()                                  # empty memory: whenever driving (re)starts
    d = model.step(frame_bgr, ranges_m, speed_mps[, yaw_rate_radps])   # -> Decision

The policy keeps a memory (GRU state, spec `memory` numbers) from step to step; it was trained on 10 steps per second.
The guard is separate from the policy: "red" from the 3rd picture in a row with probability above its threshold.

spec `interface` says what policy.onnx takes and gives:

  steering_speed (the first models; also when the spec names none)
      fpv float32 [1,3,H,W] (mean/std of the spec), lidar [1,1,bins], current_speed [1,1] as a share of
      speed_scale_mps, h_prev  ->  steering (x steering_scale_rad), target_speed (x speed_scale_mps), h_next
  action (the RLPD actor, Model--RLPD)
      fpv uint8 [1,3,H,W], lidar [1,bins], current_speed [1,1] in m/s, yaw_rate [1,1] in rad/s (left turn positive),
      prev_action [1,2] = its own last answer, h_prev  ->  action [1,2] in -1..1, h_next
      steering and speed are the action spread over the spec's `action` ranges. model.needs_yaw_rate is True.
      With guard `policy_waits: true` the policy is not asked while the guard sees red (wheels straight, speed 0)
      and starts with empty memory when the red is over, as its training did: there another controller held the
      car at a red light and every drive began again afterwards.
"""
import math
import os
import time
from typing import NamedTuple

import numpy as np
import yaml

from .inputs import Lidar, Picture, speed as speed_input

STEERING_SPEED, ACTION = 'steering_speed', 'action'


class Decision(NamedTuple):
    steering_rad: float        # wheel angle, left positive
    speed_mps: float           # what the policy wants (the guard does not change it: see `stop`)
    stop: bool                 # the guard sees a red light
    red_probability: float
    picture_ms: float          # time the three parts took
    policy_ms: float
    guard_ms: float


def read_spec(folder):
    with open(os.path.join(folder, 'spec.yaml'), encoding='utf-8') as f:
        spec = yaml.safe_load(f)
    interface = spec.setdefault('interface', STEERING_SPEED)
    if interface not in (STEERING_SPEED, ACTION):
        raise ValueError(f'{folder}/spec.yaml: interface must be {STEERING_SPEED} or {ACTION}, got {interface!r}')
    scales = ('speed_scale_mps', 'steering_scale_rad') if interface == STEERING_SPEED else ('action',)
    for key in ('name', 'picture', 'lidar', 'memory', 'policy', 'guard') + scales:
        if key not in spec:
            raise ValueError(f'{folder}/spec.yaml has no "{key}"')
    return spec


def session(path, providers, threads=1, tensorrt_fp16=True):
    """One ONNX Runtime session. providers: tried in this order, each must exist in the installed build
    (tools/install_pydeps.sh --check lists them). The CPU provider works everywhere; CUDA and TensorRT need
    NVIDIA's Jetson build. A TensorRT engine is built at the first start (minutes) and kept next to the model."""
    import onnxruntime as ort
    missing = [p for p in providers if p not in ort.get_available_providers()]
    if missing:
        raise RuntimeError(f'this ONNX Runtime has no {", ".join(missing)} (it has: {", ".join(ort.get_available_providers())})')
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(threads)
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    # worker threads sleep between two decisions instead of spinning through the 90 ms pause (only matters for threads > 1)
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    wanted = []
    for name in providers:
        if name == 'TensorrtExecutionProvider':
            cache = os.path.join(os.path.dirname(path), 'trt_cache')
            os.makedirs(cache, exist_ok=True)
            wanted.append((name, {'trt_fp16_enable': bool(tensorrt_fp16), 'trt_engine_cache_enable': True,
                                  'trt_engine_cache_path': cache}))
        else:
            wanted.append(name)
    return ort.InferenceSession(str(path), sess_options=options, providers=wanted)


class Guard:
    """Traffic-light guard. The crop and the 160x64 resize are made with PIL's bilinear filter, as both trainings
    made them (another resize filter gives the classifier pictures it has not seen)."""

    def __init__(self, run, spec):
        from PIL import Image
        self._image = Image
        self._run = run
        self.crop, self.size = float(spec['crop_top_ratio']), (int(spec['width']), int(spec['height']))
        self.threshold, self.stop_frames = float(spec['threshold']), int(spec['stop_frames'])
        self._tensor = np.empty((1, 3, self.size[1], self.size[0]), np.float32)
        self.streak = 0

    def reset(self):
        self.streak = 0

    def step(self, rgb):
        top = rgb[:max(1, int(rgb.shape[0] * self.crop))]
        small = np.asarray(self._image.fromarray(top).resize(self.size, self._image.BILINEAR))
        np.multiply(small.transpose(2, 0, 1), np.float32(1.0 / 255.0), out=self._tensor[0])
        probability = float(self._run(self._tensor))
        self.streak = min(self.stop_frames, self.streak + 1) if probability > self.threshold else 0
        return probability, self.streak >= self.stop_frames


class Model:
    def __init__(self, folder, spec, policy_session, guard_session, jpeg_as_trained=False):
        self.folder, self.spec, self.name = folder, spec, str(spec['name'])
        self.interface = spec.get('interface', STEERING_SPEED)
        acts = self.interface == ACTION
        picture, lidar = spec['picture'], spec['lidar']
        self.picture = Picture(picture['width'], picture['height'], None if acts else picture['mean'], None if acts else picture['std'],
                               jpeg_quality=int(picture.get('jpeg_quality', 0)) if jpeg_as_trained else 0)
        self.lidar = Lidar(lidar['bins'], lidar['max_range_m'], lidar['rule'], min_range_m=float(lidar.get('min_range_m', 0.0)),
                           no_return_deg=lidar.get('no_return_deg', ()), flat=acts,
                           keep_m=float(lidar.get('keep_m', 0.0)), side_m=float(lidar.get('side_m', 0.0)))
        if acts:
            action = spec['action']
            self._low = np.array([action['steering_rad'][0], action['speed_mps'][0]], np.float64)
            self._high = np.array([action['steering_rad'][1], action['speed_mps'][1]], np.float64)
            self._previous_limit = float(action.get('previous_limit', 1.0))
            if not (np.all(np.isfinite([self._low, self._high])) and np.all(self._high > self._low) and 0 < self._previous_limit <= 1):
                raise ValueError(f'{folder}/spec.yaml: action needs steering_rad and speed_mps as [low, high] and previous_limit in 0..1')
            self.speed_scale, self.steering_scale = float(self._high[1]), float(max(abs(self._low[0]), abs(self._high[0])))
        else:
            self.speed_scale, self.steering_scale = float(spec['speed_scale_mps']), float(spec['steering_scale_rad'])
        self.needs_yaw_rate = acts
        self.policy_waits = bool(spec['guard'].get('policy_waits', False))     # at a red light the policy is not asked
        self.rate_hz = float(spec.get('decisions_per_second', 10))
        self._policy = policy_session
        self._guard_session = guard_session
        self.guard = Guard(lambda top: guard_session.run(['stop_probability'], {'fpv_top': top})[0].reshape(-1)[0], spec['guard'])
        self._empty = np.zeros((1, 1, int(spec['memory'])), np.float32)
        self._no_action = np.zeros((1, 2), np.float32)
        self.memory, self.previous, self._waited = self._empty, self._no_action, False
        self.rgb = None
        import onnxruntime as ort
        threads = policy_session.get_session_options().intra_op_num_threads
        self.backend = f'onnxruntime {ort.__version__} {policy_session.get_providers()[0]} x{threads}'

    def reset(self):
        """Empty memory and no red-light streak: every drive starts like this (as in training and in the test drives)."""
        self.memory, self.previous, self._waited = self._empty, self._no_action, False
        self.guard.reset()

    def step(self, frame_bgr, ranges_m, measured_speed_mps, yaw_rate_radps=None):
        """yaw_rate_radps: how fast the car turns, left turn positive; only a model with needs_yaw_rate takes it."""
        a = time.perf_counter()
        rgb = self.rgb = self.picture.rgb(frame_bgr)             # kept for record.py: the picture of this step
        if self.interface == ACTION:
            return self._act(rgb, ranges_m, measured_speed_mps, yaw_rate_radps, a)
        feed = {'fpv': self.picture.tensor(rgb), 'lidar': self.lidar.tensor(ranges_m),
                'current_speed': speed_input(measured_speed_mps, self.speed_scale), 'h_prev': self.memory}
        b = time.perf_counter()
        steering, target, self.memory = self._policy.run(['steering', 'target_speed', 'h_next'], feed)
        c = time.perf_counter()
        probability, stop = self.guard.step(rgb)
        d = time.perf_counter()
        return Decision(float(steering.reshape(-1)[0]) * self.steering_scale, float(target.reshape(-1)[0]) * self.speed_scale,
                        stop, probability, (b - a) * 1e3, (c - b) * 1e3, (d - c) * 1e3)

    def _act(self, rgb, ranges_m, measured_speed_mps, yaw_rate_radps, a):
        """One step of interface `action`. The guard goes first: while it sees red a waiting policy is not asked."""
        if yaw_rate_radps is None or not math.isfinite(yaw_rate_radps) or not math.isfinite(measured_speed_mps):
            raise ValueError(f'model {self.name} needs the measured speed [m/s] and the yaw rate [rad/s] of every step')
        feed = {'fpv': self.picture.tensor(rgb), 'lidar': self.lidar.tensor(ranges_m),
                'current_speed': np.array([[measured_speed_mps]], np.float32),
                'yaw_rate': np.array([[yaw_rate_radps]], np.float32)}
        b = time.perf_counter()
        probability, stop = self.guard.step(rgb)
        c = time.perf_counter()
        if stop and self.policy_waits:
            self._waited = True
            return Decision(0.0, 0.0, True, probability, (b - a) * 1e3, 0.0, (c - b) * 1e3)
        if self._waited:                                         # the red is over: a new drive for the policy
            self.memory, self.previous, self._waited = self._empty, self._no_action, False
        feed['prev_action'], feed['h_prev'] = self.previous, self.memory
        action, self.memory = self._policy.run(['action', 'h_next'], feed)
        d = time.perf_counter()
        action = np.clip(action.reshape(2).astype(np.float64), -1.0, 1.0)
        self.previous = np.clip(action, -self._previous_limit, self._previous_limit).astype(np.float32).reshape(1, 2)
        steering, speed = self._low + 0.5 * (action + 1.0) * (self._high - self._low)
        return Decision(float(steering), float(speed), stop, probability, (b - a) * 1e3, (d - c) * 1e3, (c - b) * 1e3)

    def warm_up(self, times=5):
        """The first runs of a session are slow (memory, kernels, a TensorRT engine). Makes them on a grey picture
        and returns what one step takes afterwards [ms]. Memory and guard are empty again when it returns."""
        width, height = self.picture.size
        frame = np.full((height, width, 3), 128, np.uint8)
        ranges = np.full(max(self.lidar.bins, 2160), np.inf, np.float32)
        took = []
        for _ in range(times):
            start = time.perf_counter()
            self.step(frame, ranges, 0.0, 0.0)
            took.append((time.perf_counter() - start) * 1e3)
        self.reset()
        return float(np.median(took[-3:]))


def load(folder, providers=('CPUExecutionProvider',), threads=1, tensorrt_fp16=True, jpeg_as_trained=False):
    """jpeg_as_trained: pass camera frames through JPEG as the training pictures were (spec picture.jpeg_quality).
    True for frames straight from a camera (drive_core); False for pictures that already are training samples
    (check.npz, the export's comparison)."""
    folder = os.path.abspath(os.path.expanduser(str(folder)))
    spec = read_spec(folder)
    policy = session(os.path.join(folder, spec['policy']), list(providers), threads, tensorrt_fp16)
    guard = session(os.path.join(folder, spec['guard']['file']), list(providers), 1, tensorrt_fp16)   # a small network: one thread
    return Model(folder, spec, policy, guard, jpeg_as_trained)
