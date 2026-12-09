from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    fpv_backbone: str = "convnext_atto"
    pretrained: bool = True
    spatial_head: str = "conv1x1"
    replace_bn_with_gn: bool = True
    use_grad_checkpointing: bool = False
    amp_dtype: str = "bfloat16"
    temporal_mode: str = "gru"
    batch_size: int = 32
    microbatch_size: int = 4
    seq_len: int = 8
    burn_in_len: int = 4
    utd_ratio: int = 2
    num_critics: int = 5
    num_subsample: int = 2
    hidden_dim: int = 256
    lidar_dim: int = 128
    proprio_dim: int = 32
    v_max: float = 1.2
    yaw_rate_max: float = 3.5
    yaw_rate_noise_std_min: float = 0.03
    yaw_rate_noise_std_max: float = 0.05
    yaw_rate_bias_max: float = 0.02
    speed_mask_prob: float = 0.0
    priv_dim: int = 0
    buffer_storage_mode: str = "memmap"
    online_capacity: int = 80000
    min_online_steps: int = 2000
    gamma: float = 0.99
    tau: float = 0.005
    backbone_freeze_steps: int = 1000
    lr_backbone: float = 3e-5
    lr_critic_head: float = 3e-4
    lr_actor: float = 3e-4
    lr_alpha: float = 3e-4
    weight_decay: float = 1e-4
    lambda_bev: float = 0.1
    init_alpha: float = 0.2
    target_entropy: float = -2.0
    backup_entropy: bool = True
    actor_updates_encoder: bool = False
    bc_aux_coef: float = 0.0
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    drq_pad: int = 4
    max_grad_norm: float = 10.0
    exclude_red_light_stops: bool = True

    def __post_init__(self):
        if self.amp_dtype != "bfloat16" or self.actor_updates_encoder:
            raise ValueError("RLPD requires bfloat16 AMP and critic-only encoder updates")
        if self.buffer_storage_mode not in {"memmap", "ram"}:
            raise ValueError("buffer_storage_mode must be memmap or ram")
        if self.buffer_storage_mode == "ram" and self.online_capacity > 30000:
            raise ValueError("Set online_capacity <= 30000 for RAM replay")
        if not (1 <= self.burn_in_len < self.seq_len < self.online_capacity
                and self.seq_len < self.min_online_steps <= self.online_capacity):
            raise ValueError("Check sequence, burn-in, warm-up and online buffer sizes")
        if self.batch_size % 2 or not 1 <= self.microbatch_size <= self.batch_size:
            raise ValueError("An even batch size and positive microbatch size are required")
        if not (1 <= self.num_subsample <= self.num_critics and self.utd_ratio >= 1):
            raise ValueError("Invalid ensemble or UTD settings")
        if self.priv_dim not in {0, 1, 2, 3}:
            raise ValueError("Select priv_dim=0..3 for track features")
        if not (0 <= self.drq_pad < 8 and 0 < self.tau <= 1 and 0 <= self.gamma <= 1):
            raise ValueError("Invalid shift, Polyak rate or discount")
        if not (self.proprio_dim > 0 and self.v_max > 0 and self.yaw_rate_max > 0 and 0 <= self.speed_mask_prob < 1
                and 0 <= self.yaw_rate_noise_std_min <= self.yaw_rate_noise_std_max and self.yaw_rate_bias_max >= 0):
            raise ValueError("Invalid proprio scale or augmentation settings")
        if not (self.init_alpha > 0 and self.max_grad_norm > 0 and self.backbone_freeze_steps >= 0
                and self.lambda_bev >= 0 and self.log_std_min < self.log_std_max):
            raise ValueError("Invalid optimization settings")


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "rlpd_rtx4060.yaml"


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle) or {}
    unknown = settings.keys() - {field.name for field in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    return Config(**settings)
