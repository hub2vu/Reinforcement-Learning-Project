"""Stage 1 teacher kept outside the policy and learner; used only at collection time."""
import numpy as np
import torch
from torch import nn
from PIL import Image

from .observations import rgb_image


class BEVEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Layer names/shapes match train.py BEVEncoder and its raw encoder state dict.
        layers = []
        widths = (3, 16, 32, 48, 64, 96)
        for cin, cout in zip(widths, widths[1:]):
            layers.extend((nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                           nn.BatchNorm2d(cout), nn.ReLU(inplace=True)))
        self.features = nn.Sequential(*layers)
        self.embedding = nn.Sequential(nn.Flatten(), nn.Linear(96 * 4 * 4, 128))

    def forward(self, pixels):
        return self.embedding(self.features(pixels))


class FrozenBEV(BEVEncoder):
    def __init__(self, checkpoint):
        super().__init__()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = state.get("model_state_dict", state)
        if any(k.startswith("encoder.") for k in state):
            state = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}
        self.load_state_dict(state)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.inference_mode()
    def encode(self, images):
        """Crop to front 65% at source resolution before resizing for the teacher."""
        tensors = []
        for image in images:
            rgb = rgb_image(image)
            top = rgb.crop((0, 0, rgb.width, max(1, int(rgb.height * .65))))
            arr = np.array(top.resize((128, 128), Image.Resampling.BILINEAR))
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        batch = torch.stack(tensors).to(self.embedding[1].weight.device, torch.float32) / 255.
        out = self(batch).to(device="cpu", dtype=torch.float16).numpy()
        if not np.isfinite(out).all():
            raise ValueError("BEV teacher produced non-finite cached embeddings")
        return out
