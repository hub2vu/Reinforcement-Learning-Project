#!/usr/bin/env python3
"""Training result -> the files drive_core runs: models/<name>/{spec.yaml, policy.onnx, guard.onnx, check.npz}.

PC only (needs PyTorch and the training code that was saved with the results; the car needs neither):

    cd ~/clean_ws
    ./run_clean.sh sim exec ~/model_test/venv/bin/python tools/model_export/export_model.py <candidate> [--out models/<candidate>]

<candidate> is a name of ~/model_test/candidates.py (`~/model_test/run.sh list`). What happens:

  1. the model is loaded exactly as the test drives loaded it (~/model_test/controllers.py: original training code, PyTorch)
  2. one step of it is written as policy.onnx: picture, LiDAR, speed, memory in -> steering, speed, memory out
     (the GRU is written out as plain matrix products, so no runtime needs a recurrent layer); the guard as guard.onnx
  3. spec.yaml gets every number the car needs to feed the model the way training did
  4. recorded teaching drives are run through both - the original code and drive_core's own code
     (clean_drive/drive_core/model.py with ONNX Runtime) - step by step with the memory carried along, and compared
  5. check.npz keeps a stretch of those inputs with the answers, for tools/drive_bench.py on the car

Nothing is written unless step 4 agrees.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile

# PyTorch's ONNX exporter needs the `onnx` package. It lives in this tool's own folder (README.md: one pip line),
# because the current onnx wants numpy 2, and the venv must keep numpy 1.x for the system's OpenCV and ROS.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pydeps'))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from clean_drive.drive_core import model as models  # noqa: E402

STEERING_TOLERANCE_RAD = 2e-4        # 0.01 degree
SPEED_TOLERANCE_MPS = 2e-4
PROBABILITY_TOLERANCE = 2e-4
NAMES_IN, NAMES_OUT = ['fpv', 'lidar', 'current_speed', 'h_prev'], ['steering', 'target_speed', 'h_next']


def gru_step(gru, fused, h_prev):
    """PyTorch's GRU recurrence (r, z, n) for one step, as plain products."""
    h = h_prev[0]
    ir, iz, inn = F.linear(fused, gru.weight_ih_l0, gru.bias_ih_l0).chunk(3, -1)
    hr, hz, hn = F.linear(h, gru.weight_hh_l0, gru.bias_hh_l0).chunk(3, -1)
    reset, update = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
    candidate = torch.tanh(inn + reset * hn)
    return candidate + update * (h - candidate)


class LegacyStep(nn.Module):
    """One step of the legacy DrivingPolicy (train.py). Its adaptive pools are written with fixed windows:
    the picture's last feature map is 6x10 (-> 3x5 = 2x2 average), the LiDAR's is 23 long (-> 8 bins with the
    start/end indices PyTorch's adaptive pooling uses)."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, fpv, lidar, current_speed, h_prev):
        p = self.policy
        features = p.fpv_encoder.features(fpv)
        conv, _, flatten, linear = p.fpv_encoder.spatial_branch
        spatial = linear(flatten(F.avg_pool2d(conv(features), 2, 2)))
        fpv_embedding = torch.cat((p.fpv_encoder.global_branch(features), spatial), dim=-1)
        blocks, linear = p.lidar_encoder.encoder[:12], p.lidar_encoder.encoder[14]
        x = blocks(lidar)
        pooled = torch.cat([x[..., i * 23 // 8:((i + 1) * 23 + 7) // 8].mean(-1, keepdim=True) for i in range(8)], dim=-1)
        fused = torch.cat((linear(pooled.flatten(1)), fpv_embedding, p.speed_encoder(current_speed)), dim=-1)
        h = gru_step(p.gru, fused, h_prev)
        return p.steering_head(h), p.speed_head(h), h.unsqueeze(0)


class High4090Step(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, fpv, lidar, current_speed, h_prev):
        return self.policy.export_step(fpv, lidar, current_speed, h_prev)      # model_policy.py: written for this


class GuardProbability(nn.Module):
    """TrafficLightClassifier -> probability. Its AdaptiveMaxPool2d((2, 4)) of the 4x10 map as two fixed pools
    (width bins [0:3] [2:5] [5:8] [7:10]), as the 4090 project's export_onnx.py does."""

    def __init__(self, classifier):
        super().__init__()
        self.features, self.head = classifier.features, classifier.head[1:]

    def forward(self, fpv_top):
        features = self.features(fpv_top)
        left = F.max_pool2d(features[..., :5], (2, 3), (2, 2))
        right = F.max_pool2d(features[..., 5:], (2, 3), (2, 2))
        return self.head(torch.cat((left, right), dim=-1)).squeeze(-1).sigmoid()


def write_onnx(module, inputs, names_in, names_out, path):
    with torch.inference_mode():
        torch.onnx.export(module.eval(), inputs, str(path), input_names=names_in, output_names=names_out,
                          opset_version=17, dynamo=False, do_constant_folding=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def reference_probability(controller, rgb):
    """The red-light probability of the original guard for one picture (it only says stop / go itself)."""
    from PIL import Image
    guard = controller.guard
    if hasattr(guard, 'session'):                                              # 4090: the guard exists as ONNX only
        top = guard.preprocess(rgb, guard.crop).unsqueeze(0).numpy()
        return float(guard.session.run(None, {'fpv_top': top})[0][0])
    with torch.inference_mode():
        pixels = controller.code.preprocess_fpv(Image.fromarray(rgb), guard.crop_ratio)
        return float(guard.model(pixels.unsqueeze(0)).sigmoid())


def episode(folder):
    with np.load(os.path.join(folder, 'samples.npz')) as s:
        scans, speeds, red = s['scan'], s['measured_speed'], s['red_light']
    return zipfile.ZipFile(os.path.join(folder, 'frames.zip')), scans, speeds, red


def compare(controller, model, controllers, folder, first=0, count=None):
    """Both ways through one recorded drive. Returns the inputs and both sets of answers."""
    frames, scans, speeds, _ = episode(folder)
    last = len(scans) if count is None else min(len(scans), first + count)
    controller.reset()
    model.reset()
    rows, pictures = [], []
    for i in range(first, last):
        rgb = controllers.pixels(frames.read(f'{i:06d}.jpg'))
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        probability = reference_probability(controller, rgb)
        c = controller.step(rgb, scans[i], float(speeds[i]))
        d = model.step(bgr, scans[i], float(speeds[i]))
        rows.append([c.steering_rad, c.policy_speed_mps, float(c.should_stop), probability,
                     d.steering_rad, d.speed_mps, float(d.stop), d.red_probability])
        pictures.append(bgr)
    rows = np.array(rows, dtype=np.float64)
    return {'frame_bgr': np.stack(pictures), 'ranges_m': scans[first:last].astype(np.float32),
            'speed_mps': speeds[first:last].astype(np.float32), 'rows': rows}


def differences(rows):
    return {'steering_rad': float(np.abs(rows[:, 0] - rows[:, 4]).max()), 'speed_mps': float(np.abs(rows[:, 1] - rows[:, 5]).max()),
            'stop_mismatches': int(np.sum(rows[:, 2] != rows[:, 6])), 'red_probability': float(np.abs(rows[:, 3] - rows[:, 7]).max()),
            'steps': int(len(rows)), 'stops': int(rows[:, 6].sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('candidate')
    parser.add_argument('--out', default='', help='default: <clean_ws>/models/<candidate>')
    parser.add_argument('--harness', default=os.path.expanduser('~/model_test'), help='folder with candidates.py and controllers.py')
    parser.add_argument('--data', default='/sim/DATA/train_sim', help='the teaching drives as training samples')
    parser.add_argument('--check-steps', type=int, default=48, help='length of the stretch kept in check.npz')
    args = parser.parse_args()
    root = os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws'))
    out = os.path.abspath(args.out or os.path.join(root, 'models', args.candidate))

    sys.path.insert(0, args.harness)
    import candidates
    import controllers
    cand = candidates.get(args.candidate)
    torch.set_num_threads(2)
    controller = controllers.load(cand, device='cpu', guard=True)
    policy, family = controller.policy, cand.family
    print(f'[export] {cand.name}: {controller.what}; {sum(p.numel() for p in policy.parameters()):,} parameters')

    os.makedirs(os.path.dirname(out), exist_ok=True)
    stage = tempfile.mkdtemp(prefix='.export-', dir=os.path.dirname(out))
    try:
        step = (LegacyStep if family == 'legacy' else High4090Step)(policy)
        example = (torch.zeros(1, 3, 180, 320), torch.zeros(1, 1, 360), torch.zeros(1, 1), torch.zeros(1, 1, 128))
        write_onnx(step, example, NAMES_IN, NAMES_OUT, os.path.join(stage, 'policy.onnx'))
        if family == 'legacy':
            code, guard = controller.code, controller.guard
            write_onnx(GuardProbability(guard.model), (torch.zeros(1, 3, 64, 160),), ['fpv_top'], ['stop_probability'],
                       os.path.join(stage, 'guard.onnx'))
            spec_picture = {'mean': [0.0, 0.0, 0.0], 'std': [1.0, 1.0, 1.0]}
            spec_lidar = {'bins': 360, 'max_range_m': float(policy.lidar_max_range_m.item()), 'rule': 'nearest'}
            scales = (float(code.SPEED_SCALE_MPS), float(code.STEERING_SCALE_RAD))
            guard_numbers = (float(guard.crop_ratio), float(guard.threshold), int(guard.stop_frames))
            backbone = 'small CNN (train.py FPVEncoder)'
        else:
            shutil.copyfile(cand.guard, os.path.join(stage, 'guard.onnx'))
            guard = controller.guard
            spec_picture = {'mean': [float(v) for v in controller.data.MEAN], 'std': [float(v) for v in controller.data.STD]}
            spec_lidar = {'bins': 360, 'max_range_m': float(controller.scale['lidar_max_range']), 'rule': 'every_nth'}
            scales = (float(controller.scale['speed_scale_mps']), float(controller.scale['steering_scale_rad']))
            guard_numbers = (float(guard.crop), float(guard.threshold), int(guard.stop_frames))
            backbone = cand.note
        spec = {
            'name': cand.name, 'family': family, 'backbone': backbone,
            'parameters': int(sum(p.numel() for p in policy.parameters())),
            'decisions_per_second': 10,
            'picture': {'width': 320, 'height': 180, **spec_picture, 'jpeg_quality': 90},     # 90: tools/teach/make_samples.py
            'lidar': spec_lidar,
            'speed_scale_mps': scales[0], 'steering_scale_rad': scales[1], 'memory': 128,
            'policy': 'policy.onnx',
            'guard': {'file': 'guard.onnx', 'crop_top_ratio': guard_numbers[0], 'width': 160, 'height': 64,
                      'threshold': guard_numbers[1], 'stop_frames': guard_numbers[2]},
            'trained_on': {'scan_rays': 2160, 'scan_rate_hz': 30, 'picture_from': '1280x720 camera JPEG, averaged to 320x180, JPEG quality 90',
                           'validation': cand.score},
            'exported': {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'torch': str(torch.__version__), 'opset': 17,
                         'from_policy': str(cand.policy), 'policy_pth_sha256': sha256(cand.policy),
                         'from_guard': str(cand.guard), 'guard_source_sha256': sha256(cand.guard)},
        }
        with open(os.path.join(stage, 'spec.yaml'), 'w', encoding='utf-8') as f:
            f.write(f'# {cand.name}: what drive_core needs to feed this model the way its training did.\n'
                    '# Written by tools/model_export/export_model.py - export again instead of editing.\n')
            yaml.safe_dump(spec, f, sort_keys=False, allow_unicode=True)

        model = models.load(stage, providers=['CPUExecutionProvider'], threads=1)
        # recorded drives: one whole lap, and the red-light drives with the longest stops
        lap = os.path.join(args.data, 'Data--FullLap_Empty', 'd000')
        signal_folders = sorted(os.path.join(args.data, 'Data--TrafficSignal', d) for d in os.listdir(os.path.join(args.data, 'Data--TrafficSignal'))
                                if d.startswith('d'))
        red = {f: int((np.load(os.path.join(f, 'samples.npz'))['red_light'] > 0.5).sum()) for f in signal_folders}
        signals = sorted(red, key=red.get, reverse=True)[:3]
        report, worst = {}, {'steering_rad': 0.0, 'speed_mps': 0.0, 'red_probability': 0.0, 'stop_mismatches': 0, 'steps': 0, 'stops': 0}
        for folder in [lap] + signals:
            result = differences(compare(controller, model, controllers, folder)['rows'])
            report[os.path.relpath(folder, args.data)] = result
            for key in ('steering_rad', 'speed_mps', 'red_probability'):
                worst[key] = max(worst[key], result[key])
            for key in ('stop_mismatches', 'steps', 'stops'):
                worst[key] += result[key]
            print(f'[export]   {os.path.relpath(folder, args.data):32s} {result["steps"]:4d} steps: steering differs by at most '
                  f'{np.degrees(result["steering_rad"]):.5f} deg, speed {result["speed_mps"]:.6f} m/s, red probability {result["red_probability"]:.6f}; '
                  f'guard stop in {result["stops"]} steps, {result["stop_mismatches"]} different')
        agrees = (worst['steering_rad'] <= STEERING_TOLERANCE_RAD and worst['speed_mps'] <= SPEED_TOLERANCE_MPS
                  and worst['red_probability'] <= PROBABILITY_TOLERANCE and worst['stop_mismatches'] == 0)
        if not agrees:
            sys.exit(f'[export] NOT written: drive_core does not give the answers of the original code ({worst})')

        # check.npz: a stretch that runs into a red light, memory empty at its start
        folder = signals[0]
        stops = np.flatnonzero(np.load(os.path.join(folder, 'samples.npz'))['red_light'] > 0.5)
        first = max(0, int(stops[0]) - args.check_steps // 2) if len(stops) else 0
        stretch = compare(controller, model, controllers, folder, first=first, count=args.check_steps)
        rows = stretch['rows']
        np.savez_compressed(os.path.join(stage, 'check.npz'), frame_bgr=stretch['frame_bgr'], ranges_m=stretch['ranges_m'],
                            speed_mps=stretch['speed_mps'], steering_rad=rows[:, 4].astype(np.float32), speed_out_mps=rows[:, 5].astype(np.float32),
                            stop=rows[:, 6] > 0.5, red_probability=rows[:, 7].astype(np.float32),
                            original_steering_rad=rows[:, 0].astype(np.float32), original_speed_out_mps=rows[:, 1].astype(np.float32),
                            original_stop=rows[:, 2] > 0.5)
        spec['exported']['agrees_with_original'] = {'drives': report, 'largest_difference': worst,
                                                    'check_npz': {'from': os.path.relpath(folder, args.data), 'first_sample': first,
                                                                  'steps': int(len(rows)), 'guard_stops': int(rows[:, 6].sum())}}
        with open(os.path.join(stage, 'spec.yaml'), 'a', encoding='utf-8') as f:
            f.write('# the comparison with the original code on recorded drives (step 4 of the export):\n')
            yaml.safe_dump({'comparison': spec['exported']['agrees_with_original']}, f, sort_keys=False)
        if os.path.isdir(out):
            shutil.rmtree(out)
        os.replace(stage, out)
        os.chmod(out, 0o755)
        sizes = {f: os.path.getsize(os.path.join(out, f)) for f in sorted(os.listdir(out))}
        print(f'[export] written {out}: ' + ', '.join(f'{f} {s / 1e6:.2f} MB' for f, s in sizes.items()))
        print(f'[export] {json.dumps(worst)}')
    finally:
        if os.path.isdir(stage):
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == '__main__':
    main()
