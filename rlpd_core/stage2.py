"""Change of stage inside one run: a new reward on the weights and the replay data of the stage before.

What a stage file (config/rlpd_stage2_speed.yaml) sets, and what uses it:

    reward              rewards.RewardWeights of the new stage (UnityEnv, the offline contract)
    stall_termination   unity_env.StallCounter
    stage2_transition   the steps below
    zone_speed          (optional) targets: {zone: m/s}: speed targets by stretch of the track (rlpd_core/zones.py).
                        Both buffers must have been changed to them: scripts/zone_speed_transition.py
    zone_path           (optional) {zone: {lateral, heading}}: the path terms' weights in those zones (zones.py).
                        Both buffers must have been changed to them: scripts/zone_rules_transition.py
    zone_slow           (optional) {zone: {below, weight, stall_penalty}}: going too slowly and standing still cost
                        more in those zones (zones.py). Changed in the buffers by the same script
    evaluation          (optional) min_mean_speed: the mean speed an evaluation needs to pass (default MIN_MEAN_SPEED)

    scripts/stage2_transition.py    copies of the stage 1 checkpoint and reward columns, then relabel_buffer_rewards
                                    on both buffers
    train_rlpd.py --stage2 FILE     weights of the stage 1 checkpoint with new optimizers, critic_warmup, alpha,
                                    then training goes on with evaluate() every eval_interval_steps
"""
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from .rewards import DEFAULT_WEIGHTS, RewardWeights, reward_weights
from .zones import check_path, check_slow, check_targets

STATE = "stage2_state.json"
RELABEL = "reward_relabel.json"
STEP_SECONDS = 0.1

# A deterministic evaluation passes with all four of these (two passes in a row end the run):
MIN_LAP_RATE = 0.90
MIN_MEAN_SPEED = 0.75
MAX_STALLS = 0
MAX_K_OMEGA = 0.0


@dataclass(frozen=True)
class Transition:
    enabled: bool = True
    resume_ckpt_path: str = "checkpoints/stage1_20k.pt"
    backup_before_relabel: bool = True
    relabel_offline_buffer: bool = True
    relabel_online_buffer: bool = True
    clear_online_buffer: bool = False
    reset_optimizers: bool = True
    critic_warmup_steps: int = 1000
    reset_alpha_after_warmup: float = 0.15
    additional_env_steps: int = 15000
    eval_interval_steps: int = 2000
    eval_episodes: int = 10


@dataclass(frozen=True)
class Stall:
    enabled: bool = True
    speed_threshold_mps: float = 0.08
    max_consecutive_steps: int = 25
    penalty: float = 5.0


@dataclass(frozen=True)
class Stage2:
    transition: Transition = field(default_factory=Transition)
    reward: RewardWeights = DEFAULT_WEIGHTS
    stall: Stall = field(default_factory=Stall)
    zone_speed: dict | None = None
    evaluation: dict | None = None
    zone_path: dict | None = None
    zone_slow: dict | None = None

    @property
    def slow(self):
        """{zone name: rule for going too slowly}, or None when the stage has none."""
        return self.zone_slow

    @property
    def path(self):
        """{zone name: path weights}, or None when the stage weighs the path terms the same everywhere."""
        return self.zone_path

    @property
    def targets(self):
        """{zone name: target speed}, or None when the stage has no speed targets."""
        return None if self.zone_speed is None else self.zone_speed["targets"]

    @property
    def min_mean_speed(self):
        return MIN_MEAN_SPEED if self.evaluation is None else self.evaluation["min_mean_speed"]

    def as_dict(self):
        # the optional sections only when they are there: what a run of before noted stays equal to its stage file
        extra = {name: value for name, value in (("zone_speed", self.zone_speed), ("evaluation", self.evaluation),
                                                 ("zone_path", self.zone_path), ("zone_slow", self.zone_slow))
                 if value is not None}
        return dict(stage2_transition=asdict(self.transition), reward=asdict(self.reward),
                    stall_termination=asdict(self.stall), **extra)


def load_stage2(path):
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    unknown = raw.keys() - {"stage2_transition", "reward", "stall_termination", "zone_speed", "evaluation", "zone_path",
                            "zone_slow"}
    if unknown:
        raise ValueError(f"Unknown sections in {path}: {sorted(unknown)}")
    zone_speed, evaluation = raw.get("zone_speed"), raw.get("evaluation")
    zone_path = check_path(raw["zone_path"], f"{path}: zone_path") if raw.get("zone_path") is not None else None
    zone_slow = check_slow(raw["zone_slow"], f"{path}: zone_slow") if raw.get("zone_slow") is not None else None
    if zone_speed is not None:
        if not isinstance(zone_speed, dict) or set(zone_speed) != {"targets"}:
            raise ValueError(f"{path}: zone_speed needs targets (zone: m/s)")
        zone_speed = dict(targets=check_targets(zone_speed["targets"], f"{path}: zone_speed"))
    if evaluation is not None:
        speed = evaluation.get("min_mean_speed") if isinstance(evaluation, dict) else None
        if set(evaluation) != {"min_mean_speed"} or isinstance(speed, bool) or not isinstance(speed, (int, float)) \
                or not (math.isfinite(speed) and speed >= 0):
            raise ValueError(f"{path}: evaluation needs min_mean_speed (m/s, 0 or more)")
        evaluation = dict(min_mean_speed=float(speed))
    try:
        stage = Stage2(Transition(**(raw.get("stage2_transition") or {})), reward_weights(raw.get("reward")),
                       Stall(**(raw.get("stall_termination") or {})), zone_speed, evaluation, zone_path, zone_slow)
    except TypeError as error:
        raise ValueError(f"{path}: {error}") from None
    t = stage.transition
    if not t.enabled:
        raise ValueError(f"{path}: stage2_transition.enabled is false")
    if t.clear_online_buffer:
        raise ValueError("clear_online_buffer is not supported: the online replay of stage 1 is kept and relabelled")
    if not (t.backup_before_relabel and t.relabel_offline_buffer and t.relabel_online_buffer):
        raise ValueError("both buffers must be relabelled, with a backup: one reward for every row that is sampled")
    if min(t.critic_warmup_steps, t.additional_env_steps, t.eval_interval_steps, t.eval_episodes) < 1:
        raise ValueError("warm-up steps, additional steps, evaluation interval and episodes must be positive")
    if not (t.reset_alpha_after_warmup > 0 and math.isfinite(t.reset_alpha_after_warmup)):
        raise ValueError("reset_alpha_after_warmup must be positive")
    return stage


def reward_delta(v_progress, old, new):
    """What a transition's reward changes by when only the progress and alive weights change (float64)."""
    same = ("lateral", "heading", "steering_change", "crash")
    if any(getattr(old, name) != getattr(new, name) for name in same):
        raise ValueError("only the progress and alive weights may differ: the other terms are not stored per row")
    return (new.progress - old.progress) * np.asarray(v_progress, np.float64) + (new.alive - old.alive)


def relabel_buffer_rewards(buffer, v_progress, old=DEFAULT_WEIGHTS, new=DEFAULT_WEIGHTS):
    """In place: reward[:size] += (new.progress - old.progress) * v_progress + (new.alive - old.alive).

    v_progress: per valid row, the speed along the centerline at the pose its action led to (m/s), the quantity
    the progress weight multiplies. Rows, size and write position of the buffer stay as they are; a memmap column
    is flushed to disk at once. Calling it twice would add the difference twice: scripts/stage2_transition.py
    guards against that with a marker file (RELABEL) beside the columns.
    """
    size = len(buffer)
    v = np.asarray(v_progress, np.float64)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError(f"v_progress must be {size} finite values, one per valid row")
    reward = buffer.arrays["reward"]
    changed = (np.asarray(reward[:size], np.float64) + reward_delta(v, old, new)).astype(reward.dtype)
    if not np.isfinite(changed).all():
        raise ValueError("relabelling gave a nonfinite reward")
    reward[:size] = changed
    if hasattr(reward, "flush"):
        reward.flush()
    return size


def estimate_v_progress(buffer, weights=DEFAULT_WEIGHTS):
    """v_progress of every valid row of a buffer that did not store it, from what it did store.

    A row holds the observation before its action, and its reward was computed at the pose after it:
        reward = progress * v_progress - lateral * d_lat^2 - heading * |heading_error| - ... + alive - crash
    The speed after the action is the measured speed of the next row of the same episode, and v_progress is that
    speed times cos(heading_error), so a little below it. The last row of an episode has no next row: its own
    speed is taken. The two penalties with unknown size (lateral, heading) only take away, so
        floor = (reward - alive + steering_change * |d steer| + crash * terminated) / progress <= v_progress
    and the estimate is never below that floor.

    Returns (estimate, floor, has_next): float64, float64, bool, each of len(buffer).
    """
    size = len(buffer)
    if buffer.total > buffer.capacity:
        raise ValueError("the buffer has wrapped: its rows are no longer in the order they were written")
    column = lambda name: np.asarray(buffer.arrays[name][:size])
    speed = column("current_speed").reshape(size).astype(np.float64)
    episode, terminated, truncated = column("episode_id"), column("terminated"), column("truncated")
    has_next = np.zeros(size, np.bool_)
    has_next[:-1] = (episode[1:] == episode[:-1]) & ~terminated[:-1] & ~truncated[:-1]
    after = speed.copy()
    after[:-1][has_next[:-1]] = speed[1:][has_next[:-1]]
    steer = np.abs(column("action")[:, 0].astype(np.float64) - column("prev_action")[:, 0].astype(np.float64))
    floor = (column("reward").astype(np.float64) - weights.alive + weights.steering_change * steer
             + weights.crash * terminated) / weights.progress
    return np.maximum(after, floor), floor, has_next


def read_state(run_dir):
    path = Path(run_dir) / STATE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write_state(run_dir, state):
    path = Path(run_dir) / STATE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def check_buffer_weights(folder, weights, what, targets=None, path=None, slow=None):
    """The reward column of a buffer directory must be in the weights that training is about to use, and with the
    same speed targets and path weights by zone (None: without any)."""
    marker = Path(folder) / RELABEL
    noted = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
    now = noted.get("to", asdict(DEFAULT_WEIGHTS))
    if now != asdict(weights):
        raise ValueError(f"The rewards of the {what} replay ({folder}) are in other weights than this run uses: "
                         f"{now} against {asdict(weights)}. Run scripts/stage2_transition.py first.")
    if noted.get("zone_speed") != targets:
        raise ValueError(f"The rewards of the {what} replay ({folder}) have the speed targets {noted.get('zone_speed')}, "
                         f"this run uses {targets}. Run scripts/zone_speed_transition.py first.")
    if noted.get("zone_path") != path:
        raise ValueError(f"The rewards of the {what} replay ({folder}) have the path weights by zone {noted.get('zone_path')}, "
                         f"this run uses {path}. Run scripts/zone_rules_transition.py first.")
    if noted.get("zone_slow") != slow:
        raise ValueError(f"The rewards of the {what} replay ({folder}) have the rule for going slowly {noted.get('zone_slow')}, "
                         f"this run uses {slow}. Run scripts/zone_rules_transition.py first.")


def critic_warmup(learner, sample, steps, log=None, log_every=100):
    """`steps` critic-only updates on relabelled replay, no simulator involved (learner.critic_warmup_step)."""
    metrics = {}
    for step in range(1, steps + 1):
        metrics = learner.critic_warmup_step(learner.augment(sample()))
        if log is not None and (step % log_every == 0 or step == steps):
            log(dict(critic_warmup_step=step, of=steps, **metrics))
    return metrics


KEYS = ("fpv_img", "lidar", "current_speed", "yaw_rate", "prev_action")


def by_kind(results, counted):
    """{kind of drive: how many, and how many ended in each of the ways `counted`} for results that name their kind
    (rlpd_core/mirror.py Worlds.setup: the map mirrored or not, the cones mirrored or not)."""
    kinds = {}
    for r in results:
        entry = kinds.setdefault(r["kind"], dict(drives=0, **{label: 0 for label in counted.values()}))
        entry["drives"] += 1
        if r["ended_by"] in counted:
            entry[counted[r["ended_by"]]] += 1
    return kinds


def evaluate(policy, env, scale, episodes, device, seed, yaw_rate_gain=None, after_drive=None,
             min_mean_speed=MIN_MEAN_SPEED, setup=None):
    """Deterministic drives (the mean action, as on the car) from the start: how each one ends.

    A red light cuts the sequence as in training (the car waits and goes on with a new recurrent state). A drive
    ends with a crash, a stall, a finished lap or the step limit. Nothing is written to a replay.
    yaw_rate_gain(policy, inputs, hidden) -> (action, hidden, gain) is rlpd_core/feedback.py's probe: with it
    the summary has mean_K_omega. after_drive(index, result) is called after every drive (index from 0).
    setup(index) -> dict(name, options): called before drive `index`; it puts that drive's kind of world in place
    (rlpd_core/mirror.py) and gives the options for env.reset(). Each result then has its "kind" and the summary
    "by_kind".
    """
    results, speeds_all, gains_all = [], [], []
    for index in range(episodes):
        made = setup(index) if setup is not None else None
        obs, _ = env.reset(seed=seed + index, options=made["options"] if made else None)
        hidden, steps, red, speeds, lateral, gains = None, 0, 0, [], [], []
        while True:
            inputs = [torch.as_tensor(obs[k], device=device).unsqueeze(0) for k in KEYS]
            with torch.inference_mode():
                if yaw_rate_gain is None:
                    action, hidden = policy(*inputs, hidden=hidden, deterministic=True)
                else:
                    action, hidden, gain = yaw_rate_gain(policy, inputs, hidden)
                    gains.append(gain)
            after, _, terminated, truncated, info = env.step(
                scale.physical(action[0].clamp(-0.999, 0.999).cpu().numpy()))
            steps += 1
            speeds.append(float(after["current_speed"][0]))
            lateral.append(abs(info["d_lat"]))
            if terminated:
                how = "stall" if info.get("stall") else "crash"
                break
            if truncated and (info["lap_complete"] or info["time_limit"]):
                how = "lap" if info["lap_complete"] else "step limit"
                break
            if truncated:
                obs, _ = env.reset()
                hidden, red = None, red + 1
                continue
            obs = after
        result = dict(drive=index + 1, ended_by=how, steps=steps, metres=env.progress_m, red_light_stops=red,
                      mean_speed=float(np.mean(speeds)), mean_abs_lateral=float(np.mean(lateral)),
                      route_s=float(info["route_s"]))
        if gains:
            result["mean_K_omega"] = float(np.mean(gains))
        if made:
            result["kind"] = made["name"]
        results.append(result)
        speeds_all += speeds
        gains_all += gains
        if after_drive is not None:
            after_drive(index, result)
    ended = [r["ended_by"] for r in results]
    metres = [r["metres"] for r in results]
    summary = dict(deterministic=True, episodes=episodes, drives=results,
                   laps=ended.count("lap"), crashes=ended.count("crash"), stalls=ended.count("stall"),
                   step_limits=ended.count("step limit"), lap_rate=ended.count("lap") / episodes,
                   mean_speed=float(np.mean(speeds_all)), mean_metres=float(np.mean(metres)),
                   max_metres=float(np.max(metres)),
                   mean_K_omega=float(np.mean(gains_all)) if gains_all else None)
    checks = dict(no_stall=summary["stalls"] <= MAX_STALLS, lap_rate=summary["lap_rate"] >= MIN_LAP_RATE,
                  mean_speed=summary["mean_speed"] >= min_mean_speed,
                  K_omega=summary["mean_K_omega"] is not None and summary["mean_K_omega"] < MAX_K_OMEGA)
    summary.update(checks=checks, passed=all(checks.values()), min_mean_speed=min_mean_speed)
    if setup is not None:
        summary["by_kind"] = by_kind(results, {"lap": "laps", "crash": "crashes", "stall": "stalls"})
    return summary
