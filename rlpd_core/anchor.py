"""BC anchor (2026-12-03, the user's spec "RLPD + Q-filtered BC 앵커 전환"): the run keeps its checkpoint and both
buffers, and the actor gets an imitation term on the offline half of every batch.

    actor loss = SAC loss (offline and online rows) + lambda_bc * L_BC (offline rows)
    L_BC = sum of m * (w_steer * (mu_steer - a_steer)^2 + w_speed * (mu_speed - a_speed)^2) / max(sum of m, 1)

mu = tanh(mean) is the policy's deterministic action and a the action stored in the buffer, both normalised to
[-1, 1]. m is 1 on the offline rows at their valid training steps (not the burn-in); with the Q-filter it is 1
only where the critic rates the stored action above the policy's own: min_k Q_k(s, a) > min_k Q_k(s, mu) + margin
(computed without gradient). The sensor encoders keep learning from the critic's loss only, as before.

Two phases, both with the reward the run has now (nothing is relabelled):

  A  offline refinement, no simulator step: `steps` updates on the usual offline + online batches with
     lambda_bc 5, no Q-filter, the temperature held at fixed_alpha (its optimizer does not step). The critic's TD
     loss, the BEV loss and the EMA targets are updated along, so the critic follows the corrected actor.
     Then checkpoints/phase_a_refined.pt, and drives without exploration: does the car get through the zigzag?
     A pass rate of at least pass_rate goes on to phase B. Below it: with fallback_bc_ckpt_path the actor's
     modules are taken from that checkpoint, the critic is warmed up alone, and phase B begins; without it the
     run stops there (no checkpoint of this architecture trained by imitation exists yet).
  B  online fine-tuning: lambda_bc 2 with the Q-filter, the temperature free again from alpha_init and cut off
     at alpha_max, additional_env_steps more steps with an evaluation every eval_interval_steps.

What each new drive of phase B gets (domain_randomization), as far as the simulator takes it:
  in use   part of the drives begin before the zigzag (zigzag_spawn_prob; the spawn file gives the place, the
           sideways and heading jitter); the commands go through a drawn actuator (Actuation: steering gain and
           trim, a delay of whole steps, a speed scale), on the way from the learner to the simulator.
  reset    moving zigzag starts and per-cone offsets in the updated Unity bridge. Older bridges can use the
           Python-side actuator; drive_starts.jsonl records the bridge response for each randomized reset.

train_rlpd.py --bc-anchor FILE. The file's sections are those of the spec:
bc_anchor_transition, phase_a_offline_refine, phase_b_online_finetune, domain_randomization.
What was done is kept in <run>/bc_anchor_state.json.
"""
from dataclasses import dataclass
import filecmp
import json
import math
from pathlib import Path
import shutil
import time
import tempfile

import numpy as np
import torch
import yaml

STATE = "bc_anchor_state.json"
ACTOR_MODULES = ("fpv_encoder", "lidar_encoder", "proprio_actor", "gru_actor", "head")


@dataclass(frozen=True)
class AnchorTerm:
    """The imitation term of the actor loss (learner.anchor)."""
    lambda_bc: float
    w_steer: float = 1.0
    w_speed: float = 1.0
    use_q_filter: bool = False
    q_margin: float = 0.0


@dataclass(frozen=True)
class BcAnchor:
    transition: dict
    phase_a: dict
    phase_b: dict
    randomization: dict
    upgrade: dict | None = None
    robustness: dict | None = None

    def as_dict(self):
        return dict(bc_anchor_transition=self.transition, phase_a_offline_refine=self.phase_a,
                    phase_b_online_finetune=self.phase_b, domain_randomization=self.randomization)

    @property
    def term_a(self):
        a = self.phase_a
        return AnchorTerm(a["lambda_bc"], a["w_steer"], a["w_speed"], a["use_q_filter"], 0.0)

    @property
    def term_b(self):
        b = self.phase_b
        return AnchorTerm(b["lambda_bc"], b["w_steer"], b["w_speed"], b["use_q_filter"], b["q_filter_margin"])


def _number(section, key, where, low=None, high=None, whole=False):
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or (
            whole and not float(value).is_integer()) or (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{where}: {key} must be a{' whole' if whole else ''} number"
                         + ("" if low is None else f" of {low} or more") + ("" if high is None else f", at most {high}"))
    return int(value) if whole else float(value)


def _flag(section, key, where):
    if not isinstance(section.get(key), bool):
        raise ValueError(f"{where}: {key} must be true or false")
    return section[key]


def _range(section, key, where, low=None, whole=False):
    value = section.get(key)
    if not (isinstance(value, list) and len(value) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                                and math.isfinite(v) for v in value) and value[0] <= value[1]):
        raise ValueError(f"{where}: {key} must be [low, high]")
    if low is not None and value[0] < low or whole and not all(float(v).is_integer() for v in value):
        raise ValueError(f"{where}: {key} is out of range")
    return [int(v) if whole else float(v) for v in value]


def load_anchor(path):
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    names = ("bc_anchor_transition", "phase_a_offline_refine", "phase_b_online_finetune", "domain_randomization")
    optional = {"lidar_pool_upgrade", "lidar_modality_robustness"}
    if set(values) - optional != set(names) or not all(isinstance(values[n], dict) for n in names):
        raise ValueError(f"{path}: needs the sections {', '.join(names)}")
    t, a, b, d = (dict(values[n]) for n in names)
    where = str(path)
    if not _flag(t, "enabled", where) or not _flag(a, "enabled", where):
        raise ValueError(f"{path}: bc_anchor_transition and phase_a_offline_refine must be enabled (leave --bc-anchor out to turn it off)")
    for key in ("resume_ckpt_path", "backup_ckpt_path"):
        if not (isinstance(t.get(key), str) and t[key]):
            raise ValueError(f"{path}: {key} must be a path inside the run folder")
    if t.get("fallback_bc_ckpt_path") is not None and not isinstance(t["fallback_bc_ckpt_path"], str):
        raise ValueError(f"{path}: fallback_bc_ckpt_path must be a path or null")
    transition = dict(enabled=True, resume_ckpt_path=t["resume_ckpt_path"], backup_ckpt_path=t["backup_ckpt_path"],
                      reset_actor_optimizer=_flag(t, "reset_actor_optimizer", where),
                      fallback_bc_ckpt_path=t.get("fallback_bc_ckpt_path"),
                      fallback_critic_warmup_steps=_number(t, "fallback_critic_warmup_steps", where, 0, whole=True))
    phase_a = dict(enabled=True, steps=_number(a, "steps", where, 1, whole=True), lambda_bc=_number(a, "lambda_bc", where, 0),
                   use_q_filter=_flag(a, "use_q_filter", where), w_steer=_number(a, "w_steer", where, 0),
                   w_speed=_number(a, "w_speed", where, 0), fixed_alpha=_number(a, "fixed_alpha", where, 1e-6),
                   eval_after_refine=_flag(a, "eval_after_refine", where),
                   eval_episodes=_number(dict(a, eval_episodes=a.get("eval_episodes", 10)), "eval_episodes", where, 1, whole=True),
                   pass_rate=_number(dict(a, pass_rate=a.get("pass_rate", 0.5)), "pass_rate", where, 0, 1),
                   zigzag_pass_route_s=_number(dict(a, zigzag_pass_route_s=a.get("zigzag_pass_route_s", 22.0)),
                                               "zigzag_pass_route_s", where, 0),
                   bc_unfreeze_encoder_in_phase_a=_flag({"flag": a.get("bc_unfreeze_encoder_in_phase_a", False)}, "flag", where))
    phase_b = dict(additional_env_steps=_number(b, "additional_env_steps", where, 1, whole=True),
                   eval_interval_steps=_number(b, "eval_interval_steps", where, 1, whole=True),
                   eval_episodes=_number(b, "eval_episodes", where, 1, whole=True),
                   lambda_bc=_number(b, "lambda_bc", where, 0), use_q_filter=_flag(b, "use_q_filter", where),
                   q_filter_margin=_number(b, "q_filter_margin", where), w_steer=_number(b, "w_steer", where, 0),
                   w_speed=_number(b, "w_speed", where, 0), alpha_init=_number(b, "alpha_init", where, 1e-6),
                   alpha_max=_number(b, "alpha_max", where, 1e-6))
    if phase_b["alpha_init"] > phase_b["alpha_max"]:
        raise ValueError(f"{path}: alpha_init is above alpha_max")
    randomization = dict(enabled=_flag(d, "enabled", where), zigzag_spawn_prob=_number(d, "zigzag_spawn_prob", where, 0, 1),
                         spawn_lat_jitter_m=_number(d, "spawn_lat_jitter_m", where, 0),
                         spawn_yaw_jitter_deg=_number(d, "spawn_yaw_jitter_deg", where, 0),
                         steer_gain_range=_range(d, "steer_gain_range", where, 0.1),
                         steer_trim_deg_range=_range(d, "steer_trim_deg_range", where),
                         action_delay_steps_range=_range(d, "action_delay_steps_range", where, 0, whole=True),
                         speed_scale_range=_range(d, "speed_scale_range", where, 0.1),
                         cone_pos_jitter_m=_number(d, "cone_pos_jitter_m", where, 0))
    for key in ("spawn_speed_range_mps", "not_yet"):
        if key in d:
            randomization[key] = d[key]
    if "spawn_speed_range_mps" in d:
        randomization["spawn_speed_range_mps"] = _range(d, "spawn_speed_range_mps", where, 0)
    upgrade = values.get("lidar_pool_upgrade")
    if upgrade is not None:
        if _flag(upgrade, "enabled", where):
            if (upgrade["pool_type"], upgrade["pool_bins"]) != ("max", 16):
                raise ValueError("This migration supports avg/8 to max/16")
            _flag(upgrade, "allow_partial_load_on_lidar_mismatch", where)
            if not _flag(upgrade, "reset_critic_encoder_optimizer_on_upgrade", where):
                raise ValueError("LiDAR migration requires a fresh critic optimizer")
            warm = upgrade["realign_warmup"]
            for key in ("enabled", "unfreeze_lidar_for_actor_bc", "eval_after_realign"):
                _flag(warm, key, where)
            _number(warm, "steps", where, 1, whole=True)
            _number(warm, "lidar_realign_lr", where, 1e-12)
        else:
            upgrade = None
    robust = values.get("lidar_modality_robustness")
    if robust is not None:
        for key in ("camera_dropout_prob", "lidar_ray_dropout_prob"):
            _number(robust, key, where, 0, 1)
        _number(robust, "lidar_range_noise_std", where, 0)
    return BcAnchor(transition, phase_a, phase_b, randomization, upgrade, robust)


def read_state(run_dir):
    path = Path(run_dir) / STATE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write_state(run_dir, state):
    path = Path(run_dir) / STATE
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def backup_once(source, backup):
    """Publish a complete snapshot; a matching preflight backup is reusable."""
    source, backup = Path(source), Path(backup)
    if backup.exists():
        if not filecmp.cmp(source, backup, shallow=False):
            raise FileExistsError(f"Existing backup differs from {source}: {backup}")
        return
    backup.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=backup.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        shutil.copy2(source, tmp)
        tmp.rename(backup)
    finally:
        tmp.unlink(missing_ok=True)


def begin(run_dir, anchor, step):
    """The first call with --bc-anchor: copy the weights as they are (never over an existing copy) and start the
    state file. Returns the state."""
    run_dir = Path(run_dir)
    source, backup = run_dir / anchor.transition["resume_ckpt_path"], run_dir / anchor.transition["backup_ckpt_path"]
    if not source.is_file():
        raise FileNotFoundError(f"{source}: the checkpoint to go on from is not there")
    backup_once(source, backup)
    actor = run_dir / "deploy_actor.pt"
    if actor.is_file():
        backup_once(actor, backup.with_name(backup.stem + "_deploy_actor.pt"))
    state = dict(version=1, config=anchor.as_dict(), began_at_step=int(step), backup=str(backup),
                 time=time.strftime("%Y-%m-%d %H:%M:%S"), phase_a=dict(done=False), gate=None, phase_b=None)
    write_state(run_dir, state)
    return state


def offline_refine(learner, sample, steps, log=None, log_every=100):
    """Phase A: `steps` full updates (critic steps with the BEV loss and the EMA targets, then the actor with the
    anchor term) on batches from the two buffers, no simulator involved. Returns the last metrics."""
    metrics = {}
    for step in range(1, steps + 1):
        metrics = learner.update(sample)
        if log is not None and (step % log_every == 0 or step == steps):
            log(dict(phase_a_step=step, of=steps, **metrics))
    return metrics


def load_actor_from(learner, path):
    """The fallback of the spec: the actor's modules (FPV encoder, LiDAR encoder, the actor's proprio encoder, its
    GRU and the policy head) from another checkpoint, a training checkpoint or an exported actor of this
    architecture. Everything else of the learner stays (critic, targets, temperature)."""
    ckpt = torch.load(path, map_location=learner.device, weights_only=True)
    if ckpt.get("format") == "rlpd_learner_v1":
        weights = {k.removeprefix("policy."): v for k, v in ckpt["model"].items() if k.startswith("policy.")}
    elif ckpt.get("format") == "rlpd_actor_v1":
        weights = ckpt["actor"]
    else:
        # Plain BC exports of this topology may contain just the inference state_dict.
        weights = ckpt.get("state_dict", ckpt.get("actor", ckpt))
        if not isinstance(weights, dict):
            raise ValueError(f"{path}: expected an actor state_dict")
        weights = {k.removeprefix("policy."): v for k, v in weights.items()}
    if "architecture" in ckpt:
        architecture = {"pool_type": "avg", "pool_bins": 8, **ckpt["architecture"]}
        if architecture != learner.policy.architecture:
            raise ValueError(f"{path}: incompatible actor architecture")
    if "input_contract" in ckpt and ckpt["input_contract"] != learner.policy.input_contract:
        raise ValueError(f"{path}: incompatible sensor/action contract")
    own = learner.policy.state_dict()
    taken = {k: v for k, v in weights.items() if k.split(".")[0] in ACTOR_MODULES}
    missing = [k for k in own if k.split(".")[0] in ACTOR_MODULES and k not in taken]
    invalid = [k for k, v in taken.items() if k not in own or not torch.is_tensor(v) or v.shape != own[k].shape]
    if missing or invalid:
        raise ValueError(f"{path}: incompatible BC actor tensors (missing={missing[:3]}, invalid={invalid[:3]})")
    learner.policy.load_state_dict(dict(own, **taken))
    learner.fallback_requires_gate = bool(ckpt.get("distillation"))
    return sorted({k.split(".")[0] for k in taken})


@dataclass(frozen=True)
class Actuation:
    """What lies between the learner's command and the simulator for one drive: the steering is multiplied by `gain`
    and shifted by `trim_rad`, the speed command multiplied by `speed_scale`, and both arrive `delay` steps late
    (until then the car gets the stop command). The default changes nothing."""
    gain: float = 1.0
    trim_rad: float = 0.0
    delay: int = 0
    speed_scale: float = 1.0
    spawn_speed: float = 0.0
    cone_jitter: float = 0.0
    cone_seed: int = 0

    def describe(self):
        return dict(steer_gain=round(self.gain, 3), steer_trim_deg=round(math.degrees(self.trim_rad), 2),
                    delay_steps=self.delay, speed_scale=round(self.speed_scale, 3))


class Actuators:
    """Draws the Actuation of each new training drive from the ranges of domain_randomization."""

    def __init__(self, randomization, seed):
        self.ranges = randomization
        self.rng = np.random.default_rng(seed)

    def draw(self):
        r = self.ranges
        low, high = r["action_delay_steps_range"]
        return Actuation(gain=float(self.rng.uniform(*r["steer_gain_range"])),
                         trim_rad=math.radians(float(self.rng.uniform(*r["steer_trim_deg_range"]))),
                         delay=int(self.rng.integers(low, high + 1)),
                         speed_scale=float(self.rng.uniform(*r["speed_scale_range"])),
                         spawn_speed=float(self.rng.uniform(*r.get("spawn_speed_range_mps", [0., 0.]))),
                         cone_jitter=r["cone_pos_jitter_m"], cone_seed=int(self.rng.integers(1, 2**31-1)))
