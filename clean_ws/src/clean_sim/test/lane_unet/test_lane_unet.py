"""lane_unet: the kept experiment (a lane network run as on the OAK). Tests as they were in the legacy package."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from clean_sim.lane_unet import lane_unet


def tiny_state_dict(rng):
    """Random weights with the checkpoint's layout but few channels (8/16/32)."""
    sd, chans = {}, {'enc1': (3, 8), 'enc2': (8, 16), 'bottleneck': (16, 32), 'dec2': (32, 16), 'dec1': (16, 8)}
    for name, (cin, cout) in chans.items():
        sd[f'{name}.depthwise.weight'] = rng.normal(0, 0.5, (cin, 1, 3, 3)).astype(np.float32)
        sd[f'{name}.depthwise.bias'] = rng.normal(0, 0.1, cin).astype(np.float32)
        sd[f'{name}.pointwise.weight'] = rng.normal(0, 0.5, (cout, cin, 1, 1)).astype(np.float32)
        sd[f'{name}.pointwise.bias'] = rng.normal(0, 0.1, cout).astype(np.float32)
        sd[f'{name}.bn.weight'] = rng.uniform(0.5, 1.5, cout).astype(np.float32)
        sd[f'{name}.bn.bias'] = rng.normal(0, 0.1, cout).astype(np.float32)
        sd[f'{name}.bn.running_mean'] = rng.normal(0, 0.1, cout).astype(np.float32)
        sd[f'{name}.bn.running_var'] = rng.uniform(0.5, 1.5, cout).astype(np.float32)
    sd['up2.weight'] = rng.normal(0, 0.3, (32, 16, 2, 2)).astype(np.float32)
    sd['up2.bias'] = rng.normal(0, 0.1, 16).astype(np.float32)
    sd['up1.weight'] = rng.normal(0, 0.3, (16, 8, 2, 2)).astype(np.float32)
    sd['up1.bias'] = rng.normal(0, 0.1, 8).astype(np.float32)
    sd['final_conv.weight'] = rng.normal(0, 0.3, (1, 8, 1, 1)).astype(np.float32)
    sd['final_conv.bias'] = np.zeros(1, np.float32)
    return sd


class LaneUNetTest(unittest.TestCase):
    def test_onnx_writer_matches_the_numpy_reference(self):
        import cv2
        rng = np.random.default_rng(1)
        sd = tiny_state_dict(rng)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'tiny.onnx'
            path.write_bytes(lane_unet.onnx_bytes(sd, 32, 16))
            net = cv2.dnn.readNetFromONNX(str(path))
            x = rng.random((3, 16, 32), dtype=np.float32)
            net.setInput(x[None])
            got = net.forward().reshape(16, 32)
        ref = lane_unet.UNetReference(sd).prob(x)
        self.assertGreater(float(ref.std()), 1e-3)                         # not saturated
        self.assertLess(float(np.abs(got - ref).max()), 1e-4)

    def test_restricted_loader_refuses_code(self):
        import pickle
        import zipfile

        class Evil:
            def __reduce__(self):
                return (print, ('executed',))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'evil.pt'
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr('evil/data.pkl', pickle.dumps({'model_state_dict': Evil()}))
            with self.assertRaises(pickle.UnpicklingError):
                lane_unet.read_state_dict(str(path))

    def test_shipped_model_marks_white_tape_as_lane(self):
        shipped = Path(lane_unet.__file__).with_name('lane_unet.onnx')
        if not shipped.exists():
            self.skipTest('models/lane_unet.onnx not built')
        import cv2
        img = np.full((720, 1280, 3), 70, np.uint8)                        # grey floor
        cv2.line(img, (200, 719), (600, 380), (255, 255, 255), 14)         # white tape
        mask = lane_unet.LaneUNet(str(shipped)).mask(img)
        self.assertEqual(mask.shape, (128, 224))
        tape = np.zeros((720, 1280), np.uint8)
        cv2.line(tape, (200, 719), (600, 380), 255, 60)
        near = cv2.resize(tape, (224, 128)) > 0
        lane = mask > 0
        self.assertGreater(np.count_nonzero(lane & near), 20)              # finds the tape
        self.assertLess(np.count_nonzero(lane & ~near), np.count_nonzero(lane & near))   # mostly there
