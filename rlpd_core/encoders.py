"""Sensor encoders and RGB preprocessing shared by learning and deployment."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def shift_sequence(images, pad=4, offsets=None):
    """Replicate-pad and crop with one offset per sequence, including its burn-in."""
    if images.ndim != 5 or not 0 <= pad <= 7:
        raise ValueError("expected [B,T,C,H,W] and 0 <= drq_pad < 8")
    if not pad:
        return images
    b, time, channels, height, width = images.shape
    if offsets is None:
        offsets = torch.randint(2 * pad + 1, (b, 2))
    padded = F.pad(images.flatten(0, 1), (pad, pad, pad, pad), mode="replicate")
    padded = padded.reshape(b, time, channels, height + 2 * pad, width + 2 * pad)
    return torch.stack([
        sample[..., y:y + height, x:x + width]
        for sample, (y, x) in zip(padded, offsets.tolist(), strict=True)
    ])


class RGBPreprocessor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))

    def forward(self, pixels, pad=0, offsets=None):
        if pixels.dtype != torch.uint8 or pixels.ndim != 5 or pixels.shape[-3:] != (3, 180, 320):
            raise ValueError("expected raw RGB uint8 [B,T,3,180,320]")
        scaled = pixels.float().mul_(1 / 255)
        return shift_sequence(scaled, pad, offsets).sub_(self.mean).div_(self.std)


def replace_batch_norm(module):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            # Transfer the pretrained per-channel scale and bias.
            groups = min(32, child.num_features)
            while child.num_features % groups:
                groups -= 1
            norm = nn.GroupNorm(groups, child.num_features, eps=child.eps, affine=child.affine)
            if child.affine:
                with torch.no_grad():
                    norm.weight.copy_(child.weight)
                    norm.bias.copy_(child.bias)
            setattr(module, name, norm)
        else:
            replace_batch_norm(child)


class SpatialSoftmax(nn.Module):
    """Channel-wise expected x/y coordinates on the final feature map."""

    def __init__(self):
        super().__init__()
        y, x = torch.meshgrid(torch.linspace(-1, 1, 6), torch.linspace(-1, 1, 10), indexing="ij")
        self.register_buffer("coords", torch.stack((x.flatten(), y.flatten()), dim=1))

    def forward(self, feature_map):
        attention = feature_map.flatten(2).float().softmax(dim=-1)
        return (attention @ self.coords).flatten(1)


class FPVEncoder(nn.Module):
    def __init__(self, backbone, pretrained=True, replace_bn_with_gn=True,
                 use_grad_checkpointing=False, spatial_head="conv1x1"):
        super().__init__()
        import timm

        if backbone not in {"convnext_atto", "convnext_nano", "resnet18.a1_in1k"}:
            raise ValueError(f"unsupported FPV backbone: {backbone}")
        self.pad_convnext = backbone.startswith("convnext")
        self.grad_checkpointing = use_grad_checkpointing
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                          out_indices=(-1,))
        if not self.pad_convnext:
            if not replace_bn_with_gn:
                raise ValueError("ResNet requires replace_bn_with_gn=True")
            replace_batch_norm(self.backbone)
        channels = self.backbone.feature_info.channels()[-1]
        if spatial_head == "conv1x1":
            pool, features = nn.Flatten(), 16 * 6 * 10
        elif spatial_head == "spatial_softmax":
            pool, features = SpatialSoftmax(), 16 * 2
        else:
            raise ValueError(f"unsupported spatial_head: {spatial_head}")
        self.spatial_head = nn.Sequential(nn.Conv2d(channels, 16, 1), nn.GroupNorm(4, 16),
                                          nn.SiLU(), pool, nn.Linear(features, 256), nn.LayerNorm(256))

    def feature_map(self, fpv):
        # ConvNeXt floors the height at downsampling. Pad the bottom with mean color.
        if self.pad_convnext:
            fpv = F.pad(fpv, (0, 0, 0, 12))
        if self.grad_checkpointing and self.training and torch.is_grad_enabled():
            features = checkpoint(self.backbone, fpv, use_reentrant=False)[-1]
        else:
            features = self.backbone(fpv)[-1]
        return features

    def forward(self, fpv):
        return self.spatial_head(self.feature_map(fpv))


class LiDAREncoder(nn.Module):
    """Original circular, four-stage 360-bin scan encoder with GroupNorm."""

    def __init__(self, output_dim=128, pool_type="avg", pool_bins=8):
        super().__init__()
        if pool_type not in ("avg", "max") or type(pool_bins) is not int or pool_bins < 1:
            raise ValueError("Invalid LiDAR pooling configuration")
        layers = []
        channels = (1, 16, 32, 48, 64)
        for cin, cout in zip(channels, channels[1:]):
            layers.extend((nn.Conv1d(cin, cout, 3, stride=2, padding=1,
                                     padding_mode="circular", bias=False),
                           nn.GroupNorm(4, cout), nn.ReLU()))
        # The closing LayerNorm puts this embedding on the scale of the FPV and proprio embeddings (both end in one).
        pool = nn.AdaptiveMaxPool1d if pool_type == "max" else nn.AdaptiveAvgPool1d
        projection = nn.Linear(64 * pool_bins, output_dim)
        if (pool_type, pool_bins) == ("max", 16):
            nn.init.orthogonal_(projection.weight, gain=0.5)
            nn.init.zeros_(projection.bias)
        self.blocks = nn.Sequential(*layers, pool(pool_bins), nn.Flatten(), projection, nn.LayerNorm(output_dim))

    def forward(self, lidar):
        return self.blocks(lidar.reshape(-1, 1, 360))


class ProprioEncoder(nn.Module):
    """The car's own motion and last command, [speed, yaw rate, steering, speed command] on a common scale -> 32.

    The actor and the critic each have their own instance (224 parameters), so neither needs a detach.
    """

    def __init__(self, output_dim=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, output_dim), nn.LayerNorm(output_dim), nn.SiLU())

    def forward(self, proprio):
        return self.net(proprio)
