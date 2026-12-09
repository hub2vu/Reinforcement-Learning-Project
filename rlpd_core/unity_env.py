"""Synchronous 10 Hz AutoDRIVE interface. Wire messages are scoped to one action."""
import base64
from functools import lru_cache
import io
import json
import math
import socket

import numpy as np
from PIL import Image

from .mirror import mirror_sensors
from .observations import ActionScale, fpv_uint8, normalize_lidar
from .rewards import DEFAULT_WEIGHTS, compute_reward, priv_state


class UnityConnection:
    """One newline-delimited request/response at a time; a timeout invalidates the session."""
    def __init__(self, host, port, timeout):
        self.address = (host, port)
        self.timeout = timeout
        self.socket = None
        self.reader = None
        self.serial = 0

    def request(self, op, **fields):
        if self.socket is None:
            self.socket = socket.create_connection(self.address, timeout=self.timeout)
            self.reader = self.socket.makefile("rb")
        self.serial += 1
        try:
            command = dict(version=2, id=self.serial, op=op, **fields)
            self.socket.sendall(json.dumps(command, allow_nan=False).encode("ascii") + b"\n")
            line = self.reader.readline(16 * 1024 * 1024)
            if not line.endswith(b"\n"):
                raise ConnectionError("Incomplete Unity response; reset with a new connection")
            result = json.loads(line)
            if (result.get("version"), result.get("id")) != (2, self.serial):
                raise ConnectionError("Unity response does not match the pending action")
            if result.get("error"):
                raise RuntimeError(f"Unity bridge: {result['error']}")
            return result
        except Exception:
            self.close()
            raise

    def close(self):
        if self.reader is not None:
            self.reader.close()
        if self.socket is not None:
            self.socket.close()
        self.reader = self.socket = None


def _rgb(frame, key):
    with Image.open(io.BytesIO(base64.b64decode(frame[key], validate=True))) as img:
        return np.asarray(img.convert("RGB"))


@lru_cache(maxsize=8)
def _scan_grid(count, resolution):
    """Match clean_sim's /scan grid: raw zero faces rear, both +/-pi face front."""
    if count < 360 or resolution <= 0 or abs((count - 1) * resolution - 360) > 0.51 * resolution:
        raise ValueError("Expected a full Unity LiDAR revolution including the duplicate endpoint")
    raw = np.linspace(-180., 180., 2160)
    position = np.mod((raw + 360.) / resolution, 360. / resolution)
    indexes = np.rint(position).astype(np.int64)
    indexes[indexes == count - 1] = 0
    return indexes, np.abs(raw) < 45.5


def _scan(frame):
    ray = np.asarray(frame["lidar_m"], dtype=np.float32)
    indexes, blind = _scan_grid(len(ray), float(frame["lidar_resolution_deg"]))
    samples = ray[indexes]
    samples[blind | (samples < .05) | (samples > 40.)] = np.inf
    return normalize_lidar(samples)


SPAWN_TOLERANCE_M, SPAWN_TOLERANCE_RAD = 0.10, 0.10


class StallCounter:
    """Standing still as a failure: `limit` steps in a row with the measured speed below `speed` (m/s).

    step() takes the speed measured after a step and says whether the limit was reached with it. Any step at or
    above the speed starts the count again; so does reset().
    """
    def __init__(self, speed=0.08, limit=25, penalty=5.0):
        if not (speed > 0 and limit >= 1 and penalty >= 0 and math.isfinite(speed) and math.isfinite(penalty)):
            raise ValueError("stall termination needs a positive speed and step count and a penalty of 0 or more")
        self.speed, self.limit, self.penalty = float(speed), int(limit), float(penalty)
        self.steps = 0

    def reset(self):
        self.steps = 0

    def step(self, current_speed):
        # compared as the observation stores it (float32): a speed of exactly the threshold is not below it
        self.steps = self.steps + 1 if np.float32(current_speed) < np.float32(self.speed) else 0
        return self.steps >= self.limit


class UnityEnv:
    """Gym-style reset/step; actions at this boundary are [left-positive rad, m/s].

    reward_weights: the weights of rewards.compute_reward (default: stage 1). stall: a StallCounter, or None for
    no stall termination. With one, the step that completes the stall ends the episode as a failure
    (terminated, the stall penalty taken off its reward, info["stall"]), and the next reset() starts the drive anew.

    A drive can be driven mirrored (reset(options={"mirror": True}), rlpd_core/mirror.py): the observations come
    with left and right exchanged and the steering of step() is sent to the other side, so the caller drives a
    track that turns the other way. observations, prev_action and what the caller stores are all in that mirrored
    frame; the info of step() stays the simulator's own (d_lat, heading_error, route_s) and has "mirror".
    use_track() changes the centerline (and the rules by zone) the next drive is judged by.
    """
    def __init__(self, centerline, *, action_scale=None, priv_dim=0, host="127.0.0.1",
                 port=9876, timeout=60., max_steps=1000, offtrack_m=0.55,
                 exclude_red_light_stops=True, scenario=None, transport=None,
                 reward_weights=DEFAULT_WEIGHTS, stall=None, speed_targets=None, laps_per_episode=1):
        if type(laps_per_episode) is not int or laps_per_episode < 1 or (laps_per_episode > 1 and not centerline.closed):
            raise ValueError("Multiple continuous laps require a closed course and a positive integer lap count")
        self.laps_per_episode = laps_per_episode
        if max_steps < 1 or offtrack_m <= 0 or not np.isfinite(offtrack_m):
            raise ValueError("max_steps and offtrack_m must be positive")
        self.weights = reward_weights
        self.stall = stall
        self.speed_targets = speed_targets
        self.centerline = centerline
        self.scale = ActionScale() if action_scale is None else action_scale
        self.priv_dim = priv_dim
        self.connection = transport or UnityConnection(host, port, timeout)
        self.max_steps = max_steps
        self.offtrack_m = offtrack_m
        self.exclude_red = exclude_red_light_stops
        self.scenario = scenario
        self._ready = self._red_cut = False
        self._red_frame = None
        self._spawn = None
        self.wide_cones = False
        self.reverse_route = False
        self.layout_tracks = {}
        self._mirror = False
        self._actuation = None
        self._pending = []
        self._prev = np.zeros(2, np.float32)
        self._steps = 0
        self._along = self._progress = 0.0

    def use_track(self, centerline, speed_targets=None):
        """The centerline (and its rules by zone) from the next drive on: for a scene whose line was changed, e.g.
        the cones mirrored (rlpd_core/cones.py). The drive in progress is over: the next reset() starts a new one."""
        if centerline is self.centerline and speed_targets is self.speed_targets:
            return
        self.centerline, self.speed_targets = centerline, speed_targets
        self._ready = self._red_cut = False
        self._red_frame = None

    @property
    def mirror(self):
        """True while the drive in progress is given to the caller mirrored."""
        return self._mirror

    def _request(self, op, **kwargs):
        frame = self.connection.request(op, **kwargs)
        if self.reverse_route and (frame.get("reverse_route") is not True or frame.get("npc_disabled") is not True or frame.get("npc") != []):
            raise RuntimeError("Reverse episode requires the Unity reverse route and an empty disabled NPC set")
        if not self.reverse_route and (frame.get("reverse_route") or frame.get("npc_disabled")):
            raise RuntimeError("Reverse-only overrides leaked into the forward episode")
        if self.scenario is not None and frame["scenario"] != self.scenario:
            raise ValueError(f"Centerline scenario {self.scenario!r} differs from Unity {frame['scenario']!r}")
        return frame

    def _filtered_red(self, frame):
        return self.exclude_red and self.signal_is_red(frame)

    def signal_is_red(self, frame):
        return not self.reverse_route and "TrafficSignal" in frame["scenario"] and bool(frame["red_light"])

    def _state(self, frame):
        pose = tuple(float(frame[k]) for k in ("x", "y", "yaw", "true_speed"))
        if not all(map(math.isfinite, pose)) or not all(
                math.isfinite(float(frame[k])) for k in ("measured_speed", "yaw_rate")):
            raise ValueError("Nonfinite pose, speed or yaw rate in Unity telemetry")
        state = self.centerline.state(*pose, crash=bool(frame["collision"]))
        state["crash"] = bool(state["crash"] or abs(state["d_lat"]) > self.offtrack_m)
        if self.speed_targets is not None:
            state["v_target"] = self.speed_targets(state["route_s"])
            state["path_weights"] = self.speed_targets.path_at(state["route_s"])
            state["slow"] = self.speed_targets.slow_at(state["route_s"])
        return state

    def _observation(self, frame, state):
        obs = {
            "fpv_img": fpv_uint8(_rgb(frame, "fpv")),
            "bev_img": np.ascontiguousarray(_rgb(frame, "bev").transpose(2, 0, 1)),
            "lidar": _scan(frame),
            "current_speed": np.array([frame["measured_speed"]], np.float32),
            "yaw_rate": np.array([frame["yaw_rate"]], np.float32),
            "prev_action": self._prev.copy(),
            "priv_state": priv_state(state, self.priv_dim),
        }
        return mirror_sensors(obs) if self._mirror else obs

    def _track_progress(self, state):
        along = state["route_s"]
        delta = along - self._along
        if self.centerline.closed:
            length = self.centerline.length
            delta = (delta + length / 2) % length - length / 2
        self._progress += delta
        self._along = along

    def _hard_reset(self, seed, spawn=None, mirror=None, actuation=False):
        """mirror: None keeps what the drive had (a restart inside a wait at a red light). actuation: False keeps
        the drive's actuator, None is the plain one, an anchor.Actuation is the new drive's."""
        if mirror is not None:
            if mirror and not math.isclose(self.scale.steer_min, -self.scale.steer_max, rel_tol=1e-6):
                raise ValueError("a mirrored drive needs steering bounds that are the same to both sides")
            self._mirror = bool(mirror)
        if actuation is not False:
            self._actuation = actuation
        self._pending = []
        fields = dict(seed=int(seed) if seed is not None else -1)
        if self.wide_cones:
            fields["wide_cones"] = True
        if self.reverse_route:
            fields["reverse_route"] = True
        if spawn is not None:
            fields.update(spawn=1, spawn_x=float(spawn["x"]), spawn_z=float(spawn["y"]), spawn_yaw=float(spawn["yaw"]))
        if self._actuation is not None:
            a = self._actuation
            fields.update(steer_gain=a.gain, steer_trim_rad=a.trim_rad, action_delay_steps=a.delay,
                          speed_scale=a.speed_scale, spawn_speed_mps=a.spawn_speed if spawn else 0.,
                          cone_pos_jitter_m=a.cone_jitter, cone_seed=a.cone_seed)
        frame = self._request("reset", **fields)
        if self.wide_cones or self.layout_tracks:
            if frame.get("cone_layout") != ("wide" if self.wide_cones else "base"):
                raise RuntimeError("Unity did not load the requested cone-width snapshot")
        self.reset_dr = dict(bridge_version=int(frame.get("reset_dr_version", 0)),
                             jittered_cones=int(frame.get("jittered_cones", 0)),
                             initial_speed_mps=float(frame["true_speed"]))
        state = self._state(frame)
        if spawn is not None:
            # A bridge from before 2026-12-02 does not know these fields and leaves the car at the scene's start.
            miss = math.hypot(float(frame["x"]) - spawn["x"], float(frame["y"]) - spawn["y"])
            turn = abs(math.remainder(float(frame["yaw"]) - spawn["yaw"], 2 * math.pi))
            if miss > SPAWN_TOLERANCE_M or turn > SPAWN_TOLERANCE_RAD:
                raise RuntimeError(f"Unity did not put the car at the requested start: {miss:.2f} m and {turn:.2f} rad "
                                   "off (is the RlpdBridge.cs of the Unity project the present one?)")
        self._spawn = None if spawn is None else spawn.get("name", "spawn")
        self._along = state["route_s"]
        self._progress = 0.0
        self._steps = 0
        if state["crash"]:
            raise RuntimeError("Unity reset pose collides or is outside the configured centerline tolerance")
        return frame, state

    @property
    def continues(self):
        """True when reset() without a seed goes on from where the car stands (a red light cut the sequence)."""
        return bool(self._red_cut)

    def reset(self, *, seed=None, options=None):
        """options={"spawn": dict(x, y, yaw[, name])}: a new drive begins there (rear axle, standing still) and not
        at the scene's start. options={"mirror": True}: the new drive is given mirrored (see the class); without it
        a new drive is not mirrored. options={"actuation": anchor.Actuation}: the new drive's commands go through
        that actuator (steering gain and trim, speed scale, a delay of whole steps) on their way to the simulator;
        without it they go as they are. All are ignored when the reset only goes on after a red light. The info
        says what happened: hard_reset, spawn (its name or None), mirror and route_s of the first observation."""
        self._ready = False
        hard = not (self._red_cut and seed is None)
        if hard:
            self.wide_cones = bool((options or {}).get("wide_cones", False))
            self.reverse_route = bool((options or {}).get("reverse_route", False))
            if self.layout_tracks:
                layout=(self.wide_cones,bool((options or {}).get("physical_cone_mirror",False)))
                if self.reverse_route: layout=(*layout,True)
                self.centerline,self.speed_targets=self.layout_tracks[layout]
            frame, state = self._hard_reset(seed, (options or {}).get("spawn"), bool((options or {}).get("mirror", False)),
                                            (options or {}).get("actuation"))
        else:
            frame, state = self._red_frame
        self._pending = []
        self._red_cut = False
        self._red_frame = None
        # Red-origin actions belong to the independent stop controller. Resume in
        # green with fresh recurrent history, without joining across the pause.
        for _ in range(self.max_steps):
            if not self._filtered_red(frame):
                self._prev.fill(0)
                if self.stall is not None:
                    self.stall.reset()
                obs = self._observation(frame, state)
                self._ready = True
                return obs, {"scenario": frame["scenario"], "hard_reset": hard, "spawn": self._spawn if hard else None,
                             "reset_dr": self.reset_dr,
                             "mirror": self._mirror, "route_s": state["route_s"]}
            frame = self._request("step", steer=0., speed=0.)
            self._steps += 1
            state = self._state(frame)
            self._track_progress(state)
            if state["crash"] or self._steps >= self.max_steps:
                frame, state = self._hard_reset(None)
                hard = True
        raise RuntimeError("Unity traffic signal remained red throughout the reset wait")

    def step(self, action_phys):
        if not self._ready:
            raise RuntimeError("Call reset() before step() and after an episode boundary")
        action = np.asarray(action_phys, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Expected a finite (steering_rad, speed_mps) action")
        low, high = self.scale.low, self.scale.high
        if np.any(action < low - 1e-6) or np.any(action > high + 1e-6):
            raise ValueError("Physical action lies outside configured bounds")
        norm = self.scale.normalize(action)
        # Invalidate before sending: after a lost response we cannot replay the action.
        self._ready = False
        # a mirrored drive: the caller's left is the simulator's right
        steer, speed = float(-action[0] if self._mirror else action[0]), float(action[1])
        if self._actuation is not None:
            # this drive's actuator: another gain and zero of the steering, another speed response, a delay
            drawn = self._actuation
            steer = float(np.clip(drawn.gain * steer + drawn.trim_rad, self.scale.steer_min, self.scale.steer_max))
            self._pending.append((steer, float(np.clip(drawn.speed_scale * speed, self.scale.speed_min, self.scale.speed_max))))
            steer, speed = self._pending.pop(0) if len(self._pending) > drawn.delay else (0.0, 0.0)
        frame = self._request("step", steer=steer, speed=speed)
        state = self._state(frame)
        self._steps += 1
        self._track_progress(state)
        reward = compute_reward(state, norm, self._prev, self.weights)
        self._prev = norm.copy()
        collision = state["crash"]
        route_finished = (not self.centerline.closed and self._progress > 0 and
                          state["route_s"] >= self.centerline.length - 1e-5)
        lap = bool(route_finished or (
            self.centerline.closed and self._progress >= self.laps_per_episode * self.centerline.length
        ))
        timeout = self._steps >= self.max_steps
        red = self._filtered_red(frame)
        truncated = not collision and (lap or timeout or red)
        self._red_cut = bool(red and not (collision or lap or timeout))
        self._red_frame = (frame, state) if self._red_cut else None
        obs = self._observation(frame, state)
        # A crash at the same step stays a crash, without the stall penalty on top.
        on_red = self.signal_is_red(frame)
        if self.stall is not None and on_red:
            self.stall.reset()
        stalled = bool(self.stall is not None and not on_red and self.stall.step(float(obs["current_speed"][0])) and not collision)
        if stalled:
            # a zone may charge more for standing still in it than the stall rule does (zones.py, zone_slow)
            reward -= (state.get("slow") or {}).get("stall_penalty", self.stall.penalty)
            truncated = False
            self._red_cut, self._red_frame = False, None
        terminated = bool(collision or stalled)
        self._ready = not (terminated or truncated)
        info = dict(state, scenario=frame["scenario"], red_light=bool(frame["red_light"]),
                    lap_complete=lap and not stalled, time_limit=timeout and not stalled, stall=stalled,
                    mirror=self._mirror, include_in_replay=True)
        return obs, float(reward), terminated, bool(truncated), info

    @property
    def progress_m(self):
        """Metres along the centerline since the last start of a drive (hard reset)."""
        return float(self._progress)

    def close(self):
        self._ready = self._red_cut = False
        self._red_frame = None
        self.connection.close()
