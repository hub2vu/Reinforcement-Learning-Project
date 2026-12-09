"""Recurrent asymmetric SAC, with masked losses accumulated over a mixed batch."""

import copy
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from .encoders import ProprioEncoder
from .models import CriticEnsemble, DeployActor, load_deploy, option, recurrent, temporal_module


def optimizer_groups(modules, lr, decay):
    # AdamW on affine weights; omit bias, normalization, and recurrent parameters.
    weights, other = [], []
    for module in modules:
        for name, param in module.named_parameters():
            if param.ndim >= 2 and name.endswith("weight"):
                weights.append(param)
            else:
                other.append(param)
    return [{"params": weights, "lr": lr, "weight_decay": decay},
            {"params": other, "lr": lr, "weight_decay": 0.0}]


@contextmanager
def fixed_weights(module):
    # Actions must remain differentiable through Q during the policy update.
    try:
        module.requires_grad_(False)
        yield
    finally:
        module.requires_grad_(True)


def _save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


class RLPDLearner(nn.Module):
    def __init__(self, cfg, device="cpu", *, action_scale=None):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)
        self.policy = DeployActor(cfg, action_scale=action_scale)
        hidden = option(cfg, "hidden_dim", 256)
        priv = option(cfg, "priv_dim", 0)
        # Critic path: [FPV 256, LiDAR 128, proprio_critic 32, BEV 128, priv] -> gru_critic -> ensemble.
        # The actor has its own proprio encoder (policy.proprio_actor); the target critic has an EMA copy of this one.
        self.proprio_critic = ProprioEncoder(self.policy.architecture["proprio_dim"])
        self.gru_critic = temporal_module(cfg, self.policy.feature_dim + 128 + priv, hidden)
        self.critics = CriticEnsemble(hidden, option(cfg, "num_critics", 5))
        self.target_proprio_critic = copy.deepcopy(self.proprio_critic).requires_grad_(False)
        self.target_gru_critic = copy.deepcopy(self.gru_critic).requires_grad_(False)
        self.target_critics = copy.deepcopy(self.critics).requires_grad_(False)
        self.predictor = nn.Linear(256, 128)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(option(cfg, "init_alpha", 0.2))))
        self.to(self.device)
        self.total_utd_steps = 0
        self.warmup_steps = 0
        self.burn = option(cfg, "burn_in_len", 4)
        self.length = option(cfg, "seq_len", 8)
        self.pad = option(cfg, "drq_pad", 4)
        self.microbatch = option(cfg, "microbatch_size", 4)
        if not 0 <= self.burn < self.length or self.microbatch < 1:
            raise ValueError("invalid burn-in/sequence or microbatch size")
        if option(cfg, "actor_updates_encoder", False):
            raise ValueError("encoder updates belong to the critic optimizer")
        if option(cfg, "amp_dtype", "bfloat16") not in {"bfloat16", "float32"}:
            raise ValueError("amp_dtype must be bfloat16 or float32")
        self.amp_enabled = self.device.type == "cuda" and option(cfg, "amp_dtype", "bfloat16") == "bfloat16"
        if self.amp_enabled and not torch.cuda.is_bf16_supported():
            raise ValueError("device does not support bfloat16; use amp_dtype=float32")
        self.max_norm = option(cfg, "max_grad_norm", 10.0)
        # train-time changes of the car's own motion (augment): gyro noise and bias on the yaw rate, speed drop-outs
        self.yaw_noise = (option(cfg, "yaw_rate_noise_std_min", 0.03), option(cfg, "yaw_rate_noise_std_max", 0.05))
        self.yaw_bias = option(cfg, "yaw_rate_bias_max", 0.02)
        self.speed_mask = option(cfg, "speed_mask_prob", 0.0)
        # Demo focus (rlpd_core/focus.py): weight of an imitation term on the batch rows marked "demo". Set by the
        # caller for a while; not a part of the configuration and not saved. 0 = off.
        self.demo_bc = 0.0
        # BC anchor (rlpd_core/anchor.py): an imitation term on the offline half of every batch, optionally only
        # where the critic rates the stored action above the policy's (Q-filter). An anchor.AnchorTerm, or None.
        # alpha_frozen: the temperature keeps its value (phase A). alpha_max: the temperature is cut off there.
        # Set by the caller; not a part of the configuration and not saved.
        self.anchor = None
        self.alpha_frozen = False
        self.alpha_max = None
        self.bc_sensor_optimizer = None
        self.bc_train_fpv = False
        self.camera_dropout_prob = self.lidar_noise_m = self.ray_dropout_prob = 0.0
        self.realign_eval_pending = False

        decay = option(cfg, "weight_decay", 1e-4)
        self.critic_optimizer = self._new_critic_optimizer()
        self.actor_optimizer = torch.optim.AdamW(optimizer_groups(
            [self.policy.proprio_actor, self.policy.gru_actor, self.policy.head], option(cfg, "lr_actor", 3e-4), decay))
        self.alpha_optimizer = torch.optim.AdamW([self.log_alpha], lr=option(cfg, "lr_alpha", 3e-4),
                                                weight_decay=0.0)
        self._set_backbone_trainable()

    def _new_critic_optimizer(self):
        fpv = self.policy.fpv_encoder
        decay = option(self.cfg, "weight_decay", 1e-4)
        groups = optimizer_groups([fpv.backbone], option(self.cfg, "lr_backbone", 3e-5), decay)
        groups += optimizer_groups([fpv.spatial_head, self.policy.lidar_encoder, self.proprio_critic, self.gru_critic,
                                    self.critics, self.predictor], option(self.cfg, "lr_critic_head", 3e-4), decay)
        return torch.optim.AdamW(groups)

    def _set_backbone_trainable(self):
        training = self.total_utd_steps >= option(self.cfg, "backbone_freeze_steps", 1000)
        self.policy.fpv_encoder.backbone.requires_grad_(training)

    def configure_robustness(self, settings):
        self.camera_dropout_prob = settings["camera_dropout_prob"]
        self.lidar_noise_m = settings["lidar_range_noise_std"]
        self.ray_dropout_prob = settings["lidar_ray_dropout_prob"]

    @contextmanager
    def realign_lidar(self, settings):
        if self.bc_sensor_optimizer is not None:
            raise RuntimeError("A sensor update is already active")
        if settings["unfreeze_lidar_for_actor_bc"]:
            self.bc_sensor_optimizer = torch.optim.Adam(self.policy.lidar_encoder.parameters(),
                                                        lr=settings["lidar_realign_lr"])
        try:
            yield
        finally:
            self.bc_sensor_optimizer = None

    def _amp(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp_enabled)

    def _offsets(self, batch):
        return torch.randint(2 * self.pad + 1, (len(batch["fpv_img"]), 2))

    def _parts(self, batch):
        b = len(batch["fpv_img"])
        for start in range(0, b, self.microbatch):
            ids = slice(start, min(start + self.microbatch, b))
            yield ids, {k: v[ids].to(self.device) for k, v in batch.items() if k != "episode_id"}

    def _mask(self, batch):
        mask = batch["valid_mask"]
        if mask.shape[1] == self.length:
            mask = mask[:, self.burn:]
        if mask.shape[1] != self.length - self.burn:
            raise ValueError("valid_mask must cover the training segment")
        return mask.float()

    def augment(self, batch):
        """Train-time changes of the car's own motion, drawn once per sampled batch (the images are shifted apart).

        yaw rate: noise per frame (its std drawn per sequence) plus one offset per sequence, as a gyro's noise and
        bias, in rad/s before scaling. speed: a frame's value becomes 0 with speed_mask_prob. prev_action stays.
        A left-right flip is not used here; if it is added, prev_action[0] and yaw_rate change sign with it.
        """
        if not self.training:
            return batch
        b, t = batch["yaw_rate"].shape[:2]
        std = torch.empty(b, 1, 1).uniform_(*self.yaw_noise)
        bias = torch.empty(b, 1, 1).uniform_(-self.yaw_bias, self.yaw_bias) if self.yaw_bias > 0 else 0.0
        out = dict(batch)
        if self.camera_dropout_prob:
            out["camera_keep"] = torch.rand(b, 1, 1, device=batch["lidar"].device) >= self.camera_dropout_prob
        lidar = batch["lidar"]
        if self.lidar_noise_m:
            lidar = (lidar + torch.randn_like(lidar) * (self.lidar_noise_m / 15.0)).clamp(0, 1)
        if self.ray_dropout_prob:
            lidar = lidar.masked_fill(torch.rand_like(lidar) < self.ray_dropout_prob, 1.)
        out["lidar"] = lidar
        out["yaw_rate"] = batch["yaw_rate"] + torch.randn(b, t, 1) * std + bias
        if self.speed_mask > 0:
            out["current_speed"] = batch["current_speed"] * (torch.rand(b, t, 1) >= self.speed_mask)
        return out

    def _sensors(self, batch, rgb, selection):
        sensors, fpv = self.policy.sensors(rgb[:, selection], batch["lidar"][:, selection])
        if self.training and "camera_keep" in batch:
            sensors = torch.cat((fpv * batch["camera_keep"], sensors[..., fpv.shape[-1]:]), dim=-1)
        return sensors, fpv

    def _proprio(self, batch, selection):
        return self.policy.proprio_input(batch["current_speed"][:, selection], batch["yaw_rate"][:, selection],
                                         batch["prev_action"][:, selection])

    def _critic_input(self, batch, sensors, selection, proprio_encoder):
        features = [sensors, proprio_encoder(self._proprio(batch, selection)), batch["bev_emb"][:, selection].float()]
        if option(self.cfg, "priv_dim", 0):
            features.append(batch["priv_state"][:, selection].float())
        return torch.cat(features, dim=-1)

    def _actor_input(self, batch, sensors, selection):
        return self.policy.actor_input(sensors, self._proprio(batch, selection))

    def _warm(self, module, x):
        with torch.no_grad():
            return recurrent(module, x)[1] if x.shape[1] else None

    def _encode_current(self, batch, offsets):
        """Critic states of the training segment, and the sensor embeddings (burn-in part without gradient)."""
        rgb = self.policy.preprocessor(batch["fpv_img"][:, :self.length], self.pad, offsets)
        prefix, tail = slice(0, self.burn), slice(self.burn, self.length)
        with torch.no_grad():
            if self.burn:
                sensors_burn, _ = self._sensors(batch, rgb, prefix)
                critic_hidden = self._warm(self.gru_critic,
                                           self._critic_input(batch, sensors_burn, prefix, self.proprio_critic))
            else:
                sensors_burn, critic_hidden = None, None
        sensors, fpv = self._sensors(batch, rgb, tail)
        states, _ = recurrent(self.gru_critic, self._critic_input(batch, sensors, tail, self.proprio_critic),
                              critic_hidden)
        return states, sensors_burn, sensors, fpv

    @torch.no_grad()
    def _backup(self, batch, offsets, indices):
        # Process obs[0] as well: the recurrent state at obs[t+1] includes obs[t].
        window = slice(0, self.length + 1)
        rgb = self.policy.preprocessor(batch["fpv_img"][:, window], self.pad, offsets)
        sensors, _ = self._sensors(batch, rgb, window)
        critic_states, _ = recurrent(self.target_gru_critic,
                                     self._critic_input(batch, sensors, window, self.target_proprio_critic))
        actor_states, _ = recurrent(self.policy.gru_actor, self._actor_input(batch, sensors, window))
        future = slice(self.burn + 1, self.length + 1)
        action, log_pi = self.policy.head.sample(actor_states[:, future])
        tail = slice(self.burn, self.length)
        with torch.autocast(self.device.type, enabled=False):
            next_q = self.target_critics(critic_states[:, future].float(), action.float(), indices).amin(-1)
            if option(self.cfg, "backup_entropy", True):
                next_q = next_q - self.log_alpha.exp() * log_pi
            future_value = torch.where(batch["terminated"][:, tail].bool(), 0.0, next_q)
            return batch["reward"][:, tail].float() + option(self.cfg, "gamma", 0.99) * future_value

    @torch.no_grad()
    def polyak_update(self):
        tau = option(self.cfg, "tau", 0.005)
        for target, online in ((self.target_proprio_critic, self.proprio_critic),
                               (self.target_gru_critic, self.gru_critic), (self.target_critics, self.critics)):
            for slow, fast in zip(target.parameters(), online.parameters(), strict=True):
                slow.lerp_(fast, tau)

    def _step(self, optimizer):
        params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        nn.utils.clip_grad_norm_(params, self.max_norm, error_if_nonfinite=True)
        optimizer.step()

    def critic_step(self, batch, offsets=None, *, critic_only=False):
        """One TD step of the critic path with its EMA targets. Normally the BEV prediction loss goes with it and
        the sensor encoders learn from both; critic_only leaves that loss out (see critic_warmup_step)."""
        if not critic_only:
            self._set_backbone_trainable()
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.alpha_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        offsets = self._offsets(batch) if offsets is None else offsets
        next_offsets = self._offsets(batch)
        count = option(self.cfg, "num_subsample", 2)
        if not 1 <= count <= len(self.critics.members):
            raise ValueError("invalid number of target critics")
        indices = torch.randperm(len(self.critics.members))[:count].tolist()
        denominator = self._mask(batch).sum().to(self.device).clamp_min(1)
        sums = torch.zeros(2, device=self.device)
        tail = slice(self.burn, self.length)
        for ids, part in self._parts(batch):
            with self._amp():
                target = self._backup(part, next_offsets[ids], indices)
                states, _, _, fpv = self._encode_current(part, offsets[ids])
                q = self.critics(states, part["action"][:, tail]).float()
                prediction = None if critic_only else self.predictor(fpv).float()
            mask = self._mask(part)
            q_loss = ((q - target.unsqueeze(-1)).square().mean(-1) * mask).sum() / denominator
            if critic_only:
                q_loss.backward()
                sums += torch.stack((q_loss.detach(), sums.new_zeros(())))
                continue
            bev_loss = ((prediction - part["bev_emb"][:, tail].float()).square().mean(-1) * mask).sum() / denominator
            (q_loss + option(self.cfg, "lambda_bev", 0.1) * bev_loss).backward()
            sums += torch.stack((q_loss.detach(), bev_loss.detach()))
        self._step(self.critic_optimizer)
        self.polyak_update()
        critic_loss, bev_loss = sums.tolist()
        if critic_only:
            self.warmup_steps += 1
            return {"critic_loss": critic_loss}
        self.total_utd_steps += 1
        self._set_backbone_trainable()
        return {"critic_loss": critic_loss, "bev_loss": bev_loss}

    def critic_warmup_step(self, batch, offsets=None):
        """Let the critic catch up with a changed reward before the actor follows it.

        Only proprio_critic, gru_critic and the ensemble take the TD loss, and their EMA targets follow as in any
        critic step. The FPV encoder, the LiDAR encoder and the BEV predictor are frozen for the step; the actor,
        the temperature and the BEV loss are left out. An optimizer skips parameters without a gradient, so the
        frozen ones are not touched by weight decay either.
        """
        frozen = (self.policy.fpv_encoder, self.policy.lidar_encoder, self.predictor)
        for module in frozen:
            module.requires_grad_(False)
        try:
            return self.critic_step(batch, offsets, critic_only=True)
        finally:
            for module in frozen:
                module.requires_grad_(True)
            self._set_backbone_trainable()
            self.critic_optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def set_alpha(self, value):
        """Set the entropy coefficient (exploration) to a value; the automatic adjustment goes on from there."""
        if not (value > 0 and math.isfinite(value)):
            raise ValueError("alpha must be positive")
        self.log_alpha.fill_(math.log(value))

    def alpha_objective(self, log_pi):
        return -self.log_alpha * (log_pi.detach() + option(self.cfg, "target_entropy", -2.0))

    def actor_alpha_step(self, batch, offsets=None):
        self.critic_optimizer.zero_grad(set_to_none=True)
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.alpha_optimizer.zero_grad(set_to_none=True)
        offsets = self._offsets(batch) if offsets is None else offsets
        mask_full = self._mask(batch)
        denominator = mask_full.sum().to(self.device).clamp_min(1)
        bc = option(self.cfg, "bc_aux_coef", 0.0)
        if bc:
            expert_count = (mask_full * batch["offline"][:, None]).sum().to(self.device).clamp_min(1)
        demo_bc = self.demo_bc if "demo" in batch else 0.0
        if demo_bc:
            demo_count = (mask_full * batch["demo"][:, None]).sum().to(self.device).clamp_min(1)
        demo_error = torch.zeros((), device=self.device)
        sums = torch.zeros(2, device=self.device)
        anchor = self.anchor if "offline" in batch else None
        sac_sum = torch.zeros((), device=self.device)
        if anchor is not None:
            # The anchor's mean runs over the samples that pass the Q-filter, and how many pass is only known
            # after the whole batch: its gradient is collected unscaled per part and added once the count is there.
            anchor_params = [p for group in self.actor_optimizer.param_groups for p in group["params"]]
            if self.bc_sensor_optimizer is not None:
                self.bc_sensor_optimizer.zero_grad(set_to_none=True)
                modules = [self.policy.lidar_encoder]
                if self.bc_train_fpv:
                    modules.append(self.policy.fpv_encoder)
                anchor_params.extend(p for module in modules for p in module.parameters() if p.requires_grad)
            anchor_grads = [None] * len(anchor_params)
            anchor_weights = torch.tensor([anchor.w_steer, anchor.w_speed], device=self.device)
            # weighted squared error over the gated samples, gated samples, offline samples, |steering error| over them
            anchor_sums = torch.zeros(4, device=self.device)
        with fixed_weights(self.critics):
            for ids, part in self._parts(batch):
                with self._amp():
                    # Recompute latest features after all UTD optimizer steps.
                    burn, tail = slice(0, self.burn), slice(self.burn, self.length)
                    with torch.no_grad():
                        critic_h, sensors_burn, sensors, _ = self._encode_current(part, offsets[ids])
                        actor_h = (self._warm(self.policy.gru_actor, self._actor_input(part, sensors_burn, burn))
                                   if sensors_burn is not None else None)
                    # gradient reaches proprio_actor, gru_actor and the head only (the sensors come in detached)
                    states, _ = recurrent(self.policy.gru_actor, self._actor_input(part, sensors, tail), actor_h)
                    action, log_pi = self.policy.head.sample(states)
                    qs = self.critics(critic_h, action).float().mean(-1)
                mask = self._mask(part)
                actor_loss = ((self.log_alpha.detach().exp() * log_pi - qs) * mask).sum() / denominator
                sac_sum += actor_loss.detach()
                if anchor is not None:
                    # the deterministic action tanh(mean) toward the stored one, both normalised to [-1, 1], on
                    # the offline rows at their valid training steps (not the burn-in, not after an episode's end)
                    anchor_states = states
                    if self.bc_sensor_optimizer is not None:
                        # Only the imitation loss can reach the reopened encoders. SAC keeps detached features.
                        with self._amp():
                            if self.bc_train_fpv:
                                rgb = self.policy.preprocessor(part["fpv_img"][:, :self.length], self.pad, offsets[ids])
                                bc_sensors, _ = self._sensors(part, rgb, tail)
                            else:
                                scan = part["lidar"][:, tail]
                                feature = self.policy.lidar_encoder(scan.flatten(0, 1)).reshape(*scan.shape[:2], -1)
                                bc_sensors = torch.cat((sensors[..., :256].detach(), feature), dim=-1)
                            fused = torch.cat((bc_sensors, self.policy.proprio_actor(self._proprio(part, tail))), dim=-1)
                            anchor_states, _ = recurrent(self.policy.gru_actor, fused, actor_h)
                    mu = self.policy.head(anchor_states)[0].float().tanh()
                    stored = part["action"][:, tail].float()
                    offline = mask.bool() & part["offline"][:, None].bool()
                    stored, mu = stored[offline], mu[offline]
                    error = mu - stored
                    gate = torch.ones_like(stored[..., 0], dtype=torch.bool)
                    if anchor.use_q_filter:
                        # only where the critic rates the stored action above the policy's own; no gradient
                        with torch.no_grad():
                            h = critic_h[offline].float()
                            q_stored = self.critics(h, stored).amin(-1)
                            q_policy = self.critics(h, mu.detach()).amin(-1)
                        gate = q_stored > q_policy + anchor.q_margin
                    gated = (error[gate].square() * anchor_weights).sum()
                    if gate.any():
                        found = torch.autograd.grad(gated, anchor_params, retain_graph=True, allow_unused=True)
                        anchor_grads = [g if f is None else f if g is None else g + f
                                        for g, f in zip(anchor_grads, found)]
                    anchor_sums += torch.stack((gated.detach(), gate.sum(), offline.sum(),
                                                error[..., 0].detach().abs().sum()))
                if bc:
                    mu, _ = self.policy.head(states)
                    target = part["action"][:, self.burn:self.length]
                    mse = (mu.tanh() - target).square().mean(-1)
                    actor_loss = actor_loss + bc * (mse * mask * part["offline"][:, None]).sum() / expert_count
                if demo_bc:
                    # the mean action toward the teacher's, on the demonstration rows only (the rest: critic alone)
                    mu, _ = self.policy.head(states)
                    error = (mu.float().tanh() - part["action"][:, self.burn:self.length].float()).square().mean(-1)
                    error = (error * mask * part["demo"][:, None]).sum() / demo_count
                    actor_loss = actor_loss + demo_bc * error
                    demo_error += error.detach()
                actor_loss.backward()
                alpha_loss = (self.alpha_objective(log_pi) * mask).sum() / denominator
                if not self.alpha_frozen:
                    alpha_loss.backward()
                sums += torch.stack((actor_loss.detach(), alpha_loss.detach()))
        if anchor is not None:
            # actor loss = SAC part (above) + lambda_bc * (gated weighted squared error / gated samples, at least 1)
            weighted, passed, offline_count, steer_error = anchor_sums.tolist()
            scale = anchor.lambda_bc / max(passed, 1.0)
            for param, grad in zip(anchor_params, anchor_grads):
                if grad is not None:
                    param.grad = grad * scale if param.grad is None else param.grad + grad * scale
        self._step(self.actor_optimizer)
        if self.bc_sensor_optimizer is not None:
            self._step(self.bc_sensor_optimizer)
        if not self.alpha_frozen:
            self._step(self.alpha_optimizer)
            if self.alpha_max is not None:
                self.log_alpha.data.clamp_(max=math.log(self.alpha_max))
        actor_loss, alpha_loss = sums.tolist()
        metrics = {"actor_loss": actor_loss, "alpha_loss": alpha_loss, "alpha": self.log_alpha.detach().exp().item()}
        if demo_bc:
            metrics["demo_action_error"] = demo_error.item()
        if anchor is not None:
            bc_loss = weighted / max(passed, 1.0)
            metrics["actor_loss"] = actor_loss + anchor.lambda_bc * bc_loss
            metrics["actor/bc_loss"] = bc_loss
            metrics["actor/bc_steer_mae"] = steer_error / max(offline_count, 1.0)
            metrics["actor/q_filter_pass_rate"] = passed / max(offline_count, 1.0) if anchor.use_q_filter else 1.0
            metrics["actor/sac_to_bc_ratio"] = abs(sac_sum.item()) / (anchor.lambda_bc * bc_loss + 1e-8)
        return metrics

    def reset_actor_optimizer(self):
        """A new actor optimizer (its moments forgotten); the actor's weights stay."""
        self.actor_optimizer = torch.optim.AdamW(optimizer_groups(
            [self.policy.proprio_actor, self.policy.gru_actor, self.policy.head],
            option(self.cfg, "lr_actor", 3e-4), option(self.cfg, "weight_decay", 1e-4)))

    def update(self, sample_batch):
        """Run UTD critic steps on fresh batches and one actor/temperature update."""
        ratio = option(self.cfg, "utd_ratio", 2)
        if ratio < 1:
            raise ValueError("utd_ratio must be positive")
        for _ in range(ratio):
            batch = self.augment(sample_batch())
            offsets = self._offsets(batch)
            metrics = self.critic_step(batch, offsets)
        metrics.update(self.actor_alpha_step(batch, offsets))
        return metrics

    def save(self, path):
        _save(path, {"format": "rlpd_learner_v1", "architecture": self.policy.architecture,
                     "input_contract": self.policy.input_contract,
                     "model": self.state_dict(), "critic_optimizer": self.critic_optimizer.state_dict(),
                     "actor_optimizer": self.actor_optimizer.state_dict(), "alpha_optimizer": self.alpha_optimizer.state_dict(),
                     "total_utd_steps": self.total_utd_steps, "warmup_steps": self.warmup_steps,
                     "realign_eval_pending": self.realign_eval_pending})

    def load(self, path, optimizers=True, *, allow_lidar_upgrade=False):
        """Restore everything save() wrote, so that the same run can continue.

        optimizers=False takes the weights (all modules, the EMA targets, the temperature) and the step count,
        and leaves the three optimizers as new: the start of a stage with a changed reward.
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        if ckpt.get("format") != "rlpd_learner_v1":
            raise ValueError("expected an RLPD training checkpoint")
        old = {"pool_type": "avg", "pool_bins": 8, **ckpt["architecture"]}
        new = self.policy.architecture
        upgrading = (allow_lidar_upgrade and (old["pool_type"], old["pool_bins"]) == ("avg", 8)
                     and (new["pool_type"], new["pool_bins"]) == ("max", 16))
        expected = dict(old, pool_type=new["pool_type"], pool_bins=new["pool_bins"]) if upgrading else old
        if expected != new or ckpt["input_contract"] != self.policy.input_contract:
            raise ValueError("the checkpoint belongs to another architecture or sensor/action contract")
        weights = ckpt["model"]
        if upgrading:
            current = self.state_dict()
            proj = "policy.lidar_encoder.blocks.14."
            allowed = {proj + "weight", proj + "bias"}
            if weights.keys() != current.keys():
                raise RuntimeError("Missing or unexpected checkpoint keys before LiDAR migration")
            different = {k for k in current if current[k].shape != weights[k].shape}
            expected_old_shape = (new["lidar_dim"], 64 * 8)
            if different != {proj + "weight"} or tuple(weights[proj + "weight"].shape) != expected_old_shape:
                raise RuntimeError(f"Unexpected tensor shapes in LiDAR migration: {different}")
            missing, extra = self.load_state_dict({k:v for k,v in weights.items() if k not in allowed}, strict=False)
            if set(missing) != allowed or extra:
                raise RuntimeError(f"Unexpected partial load: {missing}, {extra}")
            projection = self.policy.lidar_encoder.blocks[14]
            nn.init.orthogonal_(projection.weight, gain=.5)
            nn.init.zeros_(projection.bias)
            self.critic_optimizer = self._new_critic_optimizer()
        else:
            self.load_state_dict(weights, strict=True)
        if optimizers:
            if not upgrading:
                self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
            self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
            self.alpha_optimizer.load_state_dict(ckpt["alpha_optimizer"])
        self.total_utd_steps = int(ckpt["total_utd_steps"])
        self.warmup_steps = int(ckpt.get("warmup_steps", 0)) if optimizers else 0
        self.realign_eval_pending = ckpt.get("realign_eval_pending", False)
        self._set_backbone_trainable()
        return upgrading

    def export(self, path):
        _save(path, {"format": "rlpd_actor_v1", "architecture": self.policy.architecture,
                     "input_contract": self.policy.input_contract, "actor": self.policy.state_dict()})


def export_deploy_ckpt(training_path, deploy_path):
    if Path(training_path).resolve() == Path(deploy_path).resolve():
        raise ValueError("The deployment artifact requires its own path")
    ckpt = torch.load(training_path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != "rlpd_learner_v1":
        raise ValueError("expected an RLPD training checkpoint")
    actor = {key.removeprefix("policy."): value for key, value in ckpt["model"].items()
             if key.startswith("policy.")}
    _save(deploy_path, {"format": "rlpd_actor_v1", "architecture": ckpt["architecture"],
                        "input_contract": ckpt["input_contract"], "actor": actor})
