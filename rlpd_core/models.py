"""Public observation policy, recurrent modules, and asymmetric Q ensemble."""

import math
from collections.abc import Mapping
from dataclasses import asdict

import torch
from torch import nn
from torch.nn import functional as F

from .encoders import FPVEncoder, LiDAREncoder, ProprioEncoder, RGBPreprocessor
from .observations import ActionScale


def option(config, name, default):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


class SquashedGaussianPolicyHead(nn.Module):
    def __init__(self, hidden_dim, log_std_min=-5.0, log_std_max=2.0):
        super().__init__()
        self.params = nn.Linear(hidden_dim, 4)
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def forward(self, states):
        mu, raw = self.params(states).float().chunk(2, dim=-1)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (raw.tanh() + 1)
        return mu, log_std

    @staticmethod
    def _log_density(pre_tanh, noise, log_std):
        gaussian = -0.5 * noise.square() - log_std - 0.5 * math.log(2 * math.pi)
        jacobian = 2 * (math.log(2) - pre_tanh - F.softplus(-2 * pre_tanh))
        return (gaussian - jacobian).sum(dim=-1)

    def sample(self, states):
        mu, log_std = self(states)
        with torch.autocast(states.device.type, enabled=False):
            noise = torch.randn_like(mu)
            u = mu + log_std.exp() * noise
            return u.tanh(), self._log_density(u, noise, log_std)

    def log_prob(self, states, action):
        """Evaluate previously squashed actions, including commands rounded to ±1."""
        mu, log_std = self(states)
        with torch.autocast(states.device.type, enabled=False):
            u = torch.atanh(action.float().clamp(-1 + 1e-6, 1 - 1e-6))
            return self._log_density(u, (u - mu) * (-log_std).exp(), log_std)


class FrameStack(nn.Module):
    """Causal fixed window with zero history at reset, usable for single-step rollout."""

    def __init__(self, input_dim, hidden_dim, frames):
        super().__init__()
        self.frames = frames
        self.project = nn.Sequential(nn.Linear(input_dim * frames, hidden_dim), nn.LayerNorm(hidden_dim),
                                     nn.SiLU())

    def forward(self, features, hidden=None):
        # Hidden holds the latest frames in chronological order.
        history = self.frames - 1
        if hidden is None:
            hidden = features.new_zeros(features.size(0), history, features.size(2))
        padded = torch.cat((hidden, features), dim=1)
        windows = padded.unfold(1, self.frames, 1).transpose(-1, -2)
        next_hidden = padded[:, features.size(1):].contiguous()
        return self.project(windows.flatten(2)), next_hidden


def temporal_module(config, input_dim, hidden_dim):
    mode = option(config, "temporal_mode", "gru")
    if mode == "gru":
        return nn.GRU(input_dim, hidden_dim, batch_first=True)
    if mode == "frame_stack":
        return FrameStack(input_dim, hidden_dim, option(config, "burn_in_len", 4) + 1)
    raise ValueError(f"unsupported temporal_mode: {mode}")


def recurrent(module, features, hidden=None):
    # FP32 recurrence works with CUDA/cuDNN versions that lack a BF16 GRU kernel.
    with torch.autocast(features.device.type, enabled=False):
        return module(features.float(), hidden)


class DeployActor(nn.Module):
    """Only what the car has at deployment enters this model.

    Inputs: raw RGB uint8, normalized 360-bin LiDAR, measured forward speed (m/s), yaw rate (rad/s, left turn
    positive like the steering command; no heading is used) and the normalized previous executed action.
    Outputs: normalized command, new state.

        FPV -> fpv_encoder (256) ---+
        LiDAR -> lidar_encoder (128)-+-- detached --+
        [speed / v_max, yaw_rate / yaw_rate_max, prev_action] -> proprio_actor (32) --+--> 416 -> gru_actor -> head
    """

    def __init__(self, config, *, pretrained=None, action_scale=None):
        super().__init__()
        self.action_scale = ActionScale() if action_scale is None else action_scale
        self.input_contract = {
            "version": 3, "control_hz": 10, "fpv_img": "RGB uint8 CHW 180x320; bilinear resize",
            "fpv_normalization": "model scales by 1/255 then applies ImageNet mean/std",
            "lidar": "360 ordered nearest-bin ranges; nonfinite=15m; clip [0m,15m] and divide by 15m",
            "current_speed": "measured forward speed, m/s",
            "yaw_rate": "rad/s, left turn positive (the sign of the steering command); absolute heading is not used",
            "proprio": "clip(current_speed / v_max, 0, 1), clip(yaw_rate / yaw_rate_max, -1, 1), prev_action",
            "prev_action": "previous normalized executed command; zeros at reset",
            "action": ["left-positive steering (rad)", "target speed (m/s)"],
            "action_scale": asdict(self.action_scale), "deterministic_output": "tanh(mu), normalized [-1,1]",
        }
        architecture = {
            "fpv_backbone": "convnext_atto", "use_grad_checkpointing": False,
            "replace_bn_with_gn": True, "spatial_head": "conv1x1",
            "lidar_dim": 128, "hidden_dim": 256, "log_std_min": -5.0,
            "log_std_max": 2.0, "temporal_mode": "gru", "burn_in_len": 4,
            "proprio_dim": 32, "v_max": 1.2, "yaw_rate_max": 3.5,
            "pool_type": "avg", "pool_bins": 8,
        }
        self.architecture = {k: option(config, k, v) for k, v in architecture.items()}
        a = self.architecture
        if pretrained is None:
            pretrained = option(config, "pretrained", True)
        self.preprocessor = RGBPreprocessor()
        self.fpv_encoder = FPVEncoder(a["fpv_backbone"], pretrained, a["replace_bn_with_gn"],
                                      a["use_grad_checkpointing"], a["spatial_head"])
        self.lidar_encoder = LiDAREncoder(a["lidar_dim"], a["pool_type"], a["pool_bins"])
        self.proprio_actor = ProprioEncoder(a["proprio_dim"])
        self.sensor_dim = 256 + a["lidar_dim"]
        self.feature_dim = self.sensor_dim + a["proprio_dim"]
        self.gru_actor = temporal_module(config, self.feature_dim, a["hidden_dim"])
        self.head = SquashedGaussianPolicyHead(a["hidden_dim"], a["log_std_min"], a["log_std_max"])

    def sensors(self, rgb, lidar):
        """Sensor embeddings of aligned sequences (RGB already preprocessed): (FPV and LiDAR joined, FPV alone)."""
        b, t = rgb.shape[:2]
        fpv = self.fpv_encoder(rgb.flatten(0, 1)).reshape(b, t, 256)
        scan = self.lidar_encoder(lidar.flatten(0, 1)).reshape(b, t, -1)
        return torch.cat((fpv, scan), dim=-1), fpv

    def proprio_input(self, current_speed, yaw_rate, prev_action):
        """[speed in 0..1, yaw rate in -1..1, previous steering, previous speed command]: only these four are scaled
        and clipped; the embeddings that go into the GRU are not."""
        a = self.architecture
        return torch.cat(((current_speed.float() / a["v_max"]).clamp(0.0, 1.0),
                          (yaw_rate.float() / a["yaw_rate_max"]).clamp(-1.0, 1.0),
                          prev_action.float()), dim=-1)

    def actor_input(self, sensors, proprio):
        """The sensor encoders are trained by the critic only: the actor reads them detached."""
        return torch.cat((sensors.detach(), self.proprio_actor(proprio)), dim=-1)

    def forward(self, fpv_img, lidar, current_speed, yaw_rate, prev_action, hidden=None, deterministic=True):
        single_frame = fpv_img.ndim == 4
        if single_frame:
            fpv_img, lidar, current_speed, yaw_rate, prev_action = (
                x.unsqueeze(1) for x in (fpv_img, lidar, current_speed, yaw_rate, prev_action))
        rgb = self.preprocessor(fpv_img)
        sensors, _ = self.sensors(rgb, lidar)
        fused = self.actor_input(sensors, self.proprio_input(current_speed, yaw_rate, prev_action))
        states, hidden = recurrent(self.gru_actor, fused, hidden)
        action = self.head(states)[0].tanh() if deterministic else self.head.sample(states)[0]
        return (action[:, 0] if single_frame else action), hidden


class CriticEnsemble(nn.Module):
    """Returns a Q vector for every observation/action pair, [..., E]."""

    def __init__(self, hidden_dim, num_critics):
        super().__init__()
        self.members = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim + 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
                          nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
                          nn.Linear(hidden_dim, 1)) for _ in range(num_critics)
        ])

    def forward(self, states, action, indices=None):
        inputs = torch.cat((states, action), dim=-1)
        critics = self.members if indices is None else (self.members[i] for i in indices)
        return torch.cat([critic(inputs) for critic in critics], dim=-1)


def load_deploy(path, device="cpu"):
    """Load deterministic vehicle inference without constructing a learner or a Unity client."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != "rlpd_actor_v1":
        raise ValueError("expected an RLPD deployment checkpoint")
    contract = ckpt["input_contract"]
    actor = DeployActor(ckpt["architecture"], pretrained=False, action_scale=ActionScale(**contract["action_scale"]))
    if contract != actor.input_contract:
        raise ValueError("unsupported sensor preprocessing or action contract")
    actor.load_state_dict(ckpt["actor"])
    return actor.to(device).eval()
