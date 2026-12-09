#!/usr/bin/env python3
"""A BC-JEPA policy (Model--BC-JEPA) -> the files drive_core runs: models/<name>/{spec.yaml, policy.onnx, guard.onnx, check.npz}.

PC only (needs PyTorch, timm and the Model--BC-JEPA code; the car needs none of them):

    cd ~/clean_ws
    ./run_clean.sh sim exec ~/model_test/venv/bin/python tools/model_export/export_bcjepa.py \\
        /sim/DATA/train_sim/Model--BC-JEPA/runs/<run>/<backbone>/jepa_last.pt --name <model name> [--out models/<group>/<folder>]

The checkpoint is a recurrent policy of bc_jepa/model.py: DrivingPolicy (camera + LiDAR + speed + yaw rate) or
CameraDrivingPolicy (no LiDAR); `jepa_last.pt` / `bc_last.pt` of a `*_selected_real` run are the ones trained on all
real drives. What happens here:

  1. policy.onnx: one decision, with the car's interface `action` (drive_core/model.py), so the car needs no new code:
       fpv uint8 [1,3,180,320], lidar [1,360] in 0..1, current_speed [1,1] m/s, yaw_rate [1,1] rad/s (left positive),
       prev_action [1,2] (not used by this policy), h_prev [1,1,128]  ->  action [1,2] in -1..1, h_next
     Inside: (pixel / 255 - ImageNet mean) / std, speed / 1.1 clipped to 0..1, the policy, steering (tanh, x 25 deg)
     and 2 x speed (sigmoid, x 1.1 m/s) - 1. A camera-only policy takes the lidar input and ignores it.
  2. spec.yaml: every number the car needs to feed it the way its training did. LiDAR: 360 bins of the nearest
     return, below 5 cm and within 60 deg of the rear = no return (what the real drives of the training had; the
     policy itself keeps only what is within 2.5 m ahead and 0.7 m to the side). The traffic-light guard comes from
     a model that has one and does not hold the policy (it was trained to slow down and stop by itself).
  3. recorded drives are run through both - the policy as the training called it (PyTorch) and drive_core's code
     (clean_drive/drive_core/model.py with ONNX Runtime) - step by step, each with its own memory, and compared
  4. check.npz keeps a stretch of the real drive's inputs with the answers, for tools/drive_bench.py on the car

Nothing is written unless step 3 agrees. No simulator is started: the drives are files.
"""
import argparse
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import time
import zipfile

import numpy as np
import yaml
from PIL import Image

from clean_drive.drive_core import model as models

sys.dont_write_bytecode = True              # nothing is written into the training project
STEERING_TOLERANCE_RAD = 2e-4               # 0.01 degree
SPEED_TOLERANCE_MPS = 2e-4
STEERING_RAD, SPEED_MPS = math.radians(25.0), 1.1
BLIND_DEG, SHORTEST_M, FARTHEST_M = 60.0, 0.05, 15.0     # selected_real_20261204/convert_hybrid.py raw_lidar
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def bins_as_trained(scan):
    """One scan (rays from -180 to 180 deg, raw 0 = the rear) -> 360 numbers in 0..1, the way the training data
    were made (bc_jepa/prepare_data.py raw_scan, with the real drives' blind sector)."""
    scan = np.array(scan, np.float32, copy=True)
    rays = scan.shape[-1]
    deg = np.linspace(-180.0, 180.0, rays)
    scan[(~np.isfinite(scan)) | (scan < SHORTEST_M) | (scan > 40.0)] = FARTHEST_M
    scan[np.abs(deg) < BLIND_DEG] = FARTHEST_M
    starts = np.arange(360) * rays // 360
    return np.minimum(FARTHEST_M, np.minimum.reduceat(scan, starts)) / np.float32(FARTHEST_M)


class Original:
    """The policy called the way bc_jepa/train.py calls it, one step at a time."""

    def __init__(self, policy, camera_only, torch):
        self.policy, self.camera_only, self.torch = policy, camera_only, torch
        self.mean = torch.tensor(MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(STD).view(1, 3, 1, 1)
        self.memory = None

    def reset(self):
        self.memory = None

    def step(self, rgb, scan, speed_mps, yaw_rate):
        torch = self.torch
        with torch.no_grad():
            fpv = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None].float().div_(255.0).sub_(self.mean).div_(self.std)
            speed = torch.tensor([[min(1.0, max(0.0, float(speed_mps) / SPEED_MPS))]], dtype=torch.float32)
            turning = torch.tensor([[float(yaw_rate)]], dtype=torch.float32)
            if self.camera_only:
                steer, target, self.memory = self.policy(fpv, speed, turning, self.memory)
            else:
                steer, target, self.memory = self.policy(fpv, torch.from_numpy(bins_as_trained(scan))[None], speed, turning, self.memory)
        return float(steer) * STEERING_RAD, float(target) * SPEED_MPS


def episode(folder):
    """scan, measured speed, yaw rate of a recorded drive: a teaching drive or a drive_core record of the car."""
    with np.load(os.path.join(folder, 'samples.npz')) as s:
        return s['scan'], s['measured_speed'], s['true_yaw_rate'] if 'true_yaw_rate' in s.files else s['yaw_rate']


def compare(original, model, folder, first=0, count=None):
    """Both ways through one recorded drive. Returns the inputs and both sets of answers."""
    scans, speeds, turning = episode(folder)
    last = len(scans) if count is None else min(len(scans), first + count)
    original.reset()
    model.reset()
    rows, pictures = [], []
    with zipfile.ZipFile(os.path.join(folder, 'frames.zip')) as frames:
        for i in range(first, last):
            with Image.open(io.BytesIO(frames.read(f'{i:06d}.jpg'))) as image:
                rgb = np.asarray(image.convert('RGB'))
            bgr = np.ascontiguousarray(rgb[..., ::-1])
            d = model.step(bgr, scans[i], float(speeds[i]), float(turning[i]))
            steering, speed = original.step(rgb, scans[i], float(speeds[i]), float(turning[i]))   # the guard does not hold this policy
            rows.append([steering, speed, d.steering_rad, d.speed_mps, float(d.stop), d.red_probability])
            pictures.append(bgr)
    return {'frame_bgr': np.stack(pictures), 'ranges_m': scans[first:last].astype(np.float32),
            'speed_mps': speeds[first:last].astype(np.float32), 'yaw_rate_radps': turning[first:last].astype(np.float32),
            'rows': np.array(rows, dtype=np.float64)}


def differences(rows):
    return {'steering_rad': float(np.abs(rows[:, 0] - rows[:, 2]).max()), 'speed_mps': float(np.abs(rows[:, 1] - rows[:, 3]).max()),
            'steps': int(len(rows)), 'stops': int(rows[:, 4].sum()),
            'steering_range_deg': [round(float(np.degrees(rows[:, 2].min())), 2), round(float(np.degrees(rows[:, 2].max())), 2)],
            'speed_range_mps': [round(float(rows[:, 3].min()), 3), round(float(rows[:, 3].max()), 3)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('checkpoint', help='jepa_last.pt / bc_last.pt of a Model--BC-JEPA run')
    parser.add_argument('--name', required=True, help='the model\'s name on the car: models/<name>')
    parser.add_argument('--out', default='', help='default: <clean_ws>/models/<name>')
    parser.add_argument('--project', default='', help='the Model--BC-JEPA folder (default: four levels above the checkpoint)')
    parser.add_argument('--guard-from', default='p_core_no_distill', help='a model under models/ whose traffic-light guard is used')
    parser.add_argument('--drives', nargs='*', default=['/sim/DATA/train_sim/Data--FullLap_Empty/d000', '/sim/DATA/train_sim/Data--TrafficSignal/d016',
                                                        os.path.expanduser('~/car_records/20261203_rlpd/drive_record_car_20261203_203643')],
                        help='recorded drives both ways are compared on (the last one gives check.npz)')
    parser.add_argument('--steps', type=int, default=300, help='steps compared of each drive (0 = all)')
    parser.add_argument('--check-first', type=int, default=120, help='first step of the stretch kept in check.npz')
    parser.add_argument('--check-steps', type=int, default=48, help='length of that stretch')
    args = parser.parse_args()
    root = os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws'))
    source = os.path.abspath(args.checkpoint)
    out = os.path.abspath(args.out or os.path.join(root, 'models', args.name))
    project = os.path.abspath(args.project or os.path.join(os.path.dirname(source), '..', '..', '..'))
    guard_folder = os.path.join(root, 'models', args.guard_from)
    guard_spec = models.read_spec(guard_folder)['guard']

    sys.path.insert(0, project)
    import torch
    from bc_jepa.model import HIDDEN_DIM, CameraDrivingPolicy, DrivingPolicy
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    saved = torch.load(source, map_location='cpu', weights_only=False)
    kinds = {'bc_gru_yaw_policy_v1': False, 'bc_gru_camera_yaw_policy_v1': True}
    if saved.get('format') not in kinds:
        sys.exit(f'[export] {source}: format {saved.get("format")!r}; this tool knows {", ".join(kinds)}')
    camera_only = kinds[saved['format']]
    policy = (CameraDrivingPolicy if camera_only else DrivingPolicy)(saved['backbone'], pretrained=False)
    policy.load_state_dict(saved['model_state_dict'])
    policy.eval()
    parameters = int(sum(p.numel() for p in policy.parameters()))
    print(f'[export] {args.name}: {saved["backbone"]}, {"camera only" if camera_only else "camera + LiDAR"}, {parameters:,} parameters, '
          f'stage {saved.get("stage")}, epoch {saved.get("epoch")} after parent epoch {saved.get("parent_epoch")}', flush=True)

    class Step(torch.nn.Module):
        """One decision with the inputs and outputs of drive_core's interface `action`."""

        def __init__(self):
            super().__init__()
            self.policy = policy
            self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
            self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))

        def forward(self, fpv, lidar, current_speed, yaw_rate, prev_action, h_prev):
            picture = (fpv.float() / 255.0 - self.mean) / self.std
            speed = (current_speed / SPEED_MPS).clamp(0.0, 1.0)
            if camera_only:
                steer, target, h_next = self.policy(picture, speed, yaw_rate, h_prev)
                unused = prev_action * 0.0 + lidar[:, :2] * 0.0          # the interface's inputs this policy does not read
            else:
                steer, target, h_next = self.policy(picture, lidar, speed, yaw_rate, h_prev)
                unused = prev_action * 0.0
            return torch.cat((steer, 2.0 * target - 1.0), -1) + unused, h_next

    experiment = {}                                      # how this run was trained, as its own note says (views, epochs)
    note = os.path.join(os.path.dirname(source), 'experiment.json')
    if os.path.isfile(note):
        with open(note, encoding='utf-8') as f:
            experiment = {key: value for key, value in json.load(f).items() if isinstance(value, (str, int, float, bool, list)) and len(str(value)) < 200}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    stage = tempfile.mkdtemp(prefix='.export-', dir=os.path.dirname(out))
    try:
        example = (torch.zeros(1, 3, 180, 320, dtype=torch.uint8), torch.ones(1, 360), torch.zeros(1, 1), torch.zeros(1, 1),
                   torch.zeros(1, 2), torch.zeros(1, 1, HIDDEN_DIM))
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pydeps'))        # the onnx package
        import warnings
        import bc_jepa.model as training_code
        whole_pool = training_code.F.adaptive_avg_pool2d

        def fixed_pool(x, size):
            """The 6x10 feature map to 3x5 is a 2x2 average: said with a fixed kernel, which ONNX can hold also where
            the picture was padded first (convnext). The comparison below would show any other change."""
            if not isinstance(size, int) and tuple(size) == (3, 5) and tuple(int(v) for v in x.shape[-2:]) == (6, 10):
                return training_code.F.avg_pool2d(x, 2)
            return whole_pool(x, size)
        training_code.F.adaptive_avg_pool2d = fixed_pool
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            torch.onnx.export(Step().eval(), example, os.path.join(stage, 'policy.onnx'), opset_version=17, dynamo=False,
                              input_names=['fpv', 'lidar', 'current_speed', 'yaw_rate', 'prev_action', 'h_prev'], output_names=['action', 'h_next'])
        training_code.F.adaptive_avg_pool2d = whole_pool
        shutil.copyfile(os.path.join(guard_folder, guard_spec['file']), os.path.join(stage, 'guard.onnx'))
        spec = {
            'name': args.name, 'family': 'bc_jepa', 'interface': 'action',
            'backbone': f'{saved["backbone"]} picture encoder, {"no LiDAR" if camera_only else "LiDAR 1D CNN over the 270 deg ahead"}, GRU {HIDDEN_DIM} '
                        f'(Model--BC-JEPA {"CameraDrivingPolicy" if camera_only else "DrivingPolicy"})',
            'parameters': parameters,
            'decisions_per_second': 10,
            'picture': {'width': 320, 'height': 180},        # uint8 into the model, which scales it itself; no JPEG round trip
            'lidar': {'bins': 360, 'max_range_m': FARTHEST_M, 'rule': 'nearest', 'min_range_m': SHORTEST_M, 'no_return_deg': [-BLIND_DEG, BLIND_DEG]},
            'action': {'steering_rad': [-STEERING_RAD, STEERING_RAD], 'speed_mps': [0.0, SPEED_MPS], 'previous_limit': 1.0},
            'memory': HIDDEN_DIM,
            'policy': 'policy.onnx',
            'guard': {'file': 'guard.onnx', 'crop_top_ratio': float(guard_spec['crop_top_ratio']), 'width': int(guard_spec['width']),
                      'height': int(guard_spec['height']), 'threshold': float(guard_spec['threshold']),
                      'stop_frames': int(guard_spec['stop_frames']), 'policy_waits': False},
            'trained_on': {
                'uses_lidar': not camera_only,
                'scan': 'one turn from -180 to 180 deg, raw 0 = the rear; nearest return per degree; below 5 cm and within 60 deg of the rear '
                        '(the real mount) = no return; the policy keeps what is within 2.5 m and 0.7 m to the side, the 270 deg ahead',
                'picture_from': 'simulator: 320x180 teaching samples; real drives: the 1280x720 camera picture made 320x180 (bilinear), no JPEG at that size',
                'speed': 'measured speed in m/s (divided by 1.1 and clipped to 0..1 inside policy.onnx)',
                'yaw_rate': 'rad/s, left turn positive, the body\'s own rate (divided by 3.5 inside the policy)',
                'red_light': 'the policy was taught to stop by itself; the guard only adds its own stop',
                'real_drives': 'five recorded sessions (10/30, 11/25 x2, 12/02, 12/03), 3,509 frames, each also mirrored',
                'checkpoint': {key: saved.get(key) for key in ('format', 'stage', 'epoch', 'parent_epoch', 'seq_len', 'validation')},
                'experiment': experiment},
            'exported': {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'torch': str(torch.__version__), 'opset': 17,
                         'from_checkpoint': source, 'checkpoint_sha256': sha256(source),
                         'policy_onnx_sha256': sha256(os.path.join(stage, 'policy.onnx')),
                         'guard_from': args.guard_from, 'guard_sha256': sha256(os.path.join(stage, 'guard.onnx'))},
        }
        with open(os.path.join(stage, 'spec.yaml'), 'w', encoding='utf-8') as f:
            f.write(f'# {args.name}: what drive_core needs to feed this model the way its training did.\n'
                    '# Written by tools/model_export/export_bcjepa.py - export again instead of editing.\n')
            yaml.safe_dump(spec, f, sort_keys=False, allow_unicode=True)

        model = models.load(stage, providers=['CPUExecutionProvider'], threads=max(1, min(8, os.cpu_count() or 1)))
        original = Original(policy, camera_only, torch)
        report, worst = {}, {'steering_rad': 0.0, 'speed_mps': 0.0, 'steps': 0, 'stops': 0}
        for folder in args.drives:
            result = differences(compare(original, model, folder, count=args.steps or None)['rows'])
            report[folder] = result
            for key in ('steering_rad', 'speed_mps'):
                worst[key] = max(worst[key], result[key])
            for key in ('steps', 'stops'):
                worst[key] += result[key]
            print(f'[export]   {folder[-58:]:58s} {result["steps"]:4d} steps: steering differs by at most {np.degrees(result["steering_rad"]):.5f} deg, '
                  f'speed {result["speed_mps"]:.6f} m/s; steering {result["steering_range_deg"][0]:+.1f} .. {result["steering_range_deg"][1]:+.1f} deg, '
                  f'speed {result["speed_range_mps"][0]:.2f} .. {result["speed_range_mps"][1]:.2f} m/s, guard stop in {result["stops"]} steps', flush=True)
        if not (worst['steering_rad'] <= STEERING_TOLERANCE_RAD and worst['speed_mps'] <= SPEED_TOLERANCE_MPS):
            sys.exit(f'[export] NOT written: drive_core does not give the answers of the original code ({worst})')

        folder = args.drives[-1]
        stretch = compare(original, model, folder, first=args.check_first, count=args.check_steps)
        rows = stretch['rows']
        np.savez_compressed(os.path.join(stage, 'check.npz'), frame_bgr=stretch['frame_bgr'], ranges_m=stretch['ranges_m'],
                            speed_mps=stretch['speed_mps'], yaw_rate_radps=stretch['yaw_rate_radps'],
                            steering_rad=rows[:, 2].astype(np.float32), speed_out_mps=rows[:, 3].astype(np.float32),
                            stop=rows[:, 4] > 0.5, red_probability=rows[:, 5].astype(np.float32),
                            original_steering_rad=rows[:, 0].astype(np.float32), original_speed_out_mps=rows[:, 1].astype(np.float32))
        comparison = {'drives': report, 'largest_difference': worst,
                      'check_npz': {'from': folder, 'first_sample': args.check_first, 'steps': int(len(rows)), 'guard_stops': int(rows[:, 4].sum())}}
        with open(os.path.join(stage, 'spec.yaml'), 'a', encoding='utf-8') as f:
            f.write('# the comparison with the original code on recorded drives (step 3 of the export):\n')
            yaml.safe_dump({'comparison': comparison}, f, sort_keys=False)
        if os.path.isdir(out):
            shutil.rmtree(out)
        os.replace(stage, out)
        os.chmod(out, 0o755)
        sizes = {f: os.path.getsize(os.path.join(out, f)) for f in sorted(os.listdir(out))}
        print(f'[export] written {out}: ' + ', '.join(f'{f} {s / 1e6:.2f} MB' for f, s in sizes.items()))
        print(f'[export] {json.dumps(worst)}', flush=True)
    finally:
        if os.path.isdir(stage):
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == '__main__':
    main()
