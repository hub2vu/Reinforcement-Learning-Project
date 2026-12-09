#!/usr/bin/env python3
"""An exported RLPD actor -> the files drive_core runs: models/<name>/{spec.yaml, policy.onnx, guard.onnx, check.npz}.

PC only (needs PyTorch and the Model--RLPD code for the comparison; the car needs neither):

    cd ~/clean_ws
    ./run_clean.sh sim exec ~/model_test/venv/bin/python tools/model_export/export_rlpd.py \\
        /sim/DATA/train_sim/Model--RLPD/exports/<export> --name <model name>

<export> is a folder written by Model--RLPD/scripts/export_actor_onnx.py: policy.onnx (one decision of the actor,
compared there with the PyTorch actor) and export.json (where it came from, its inputs and scales). What happens here:

  1. spec.yaml gets every number the car needs to feed the actor the way its training did (interface `action`:
     drive_core/model.py), policy.onnx is copied, the traffic-light guard is taken from a model that has one
  2. recorded teaching drives are run through both - the RLPD project's own PyTorch adapter
     (rlpd_core/inference.py DrivingController) and drive_core's code (clean_drive/drive_core/model.py with
     ONNX Runtime) - step by step, each with its own memory and its own previous action, and compared.
     At a red light both wait and begin again with empty memory, as the training did (guard: policy_waits)
  3. check.npz keeps a stretch of those inputs with the answers, for tools/drive_bench.py on the car

Nothing is written unless step 2 agrees.
"""
import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile

import numpy as np
import yaml
from PIL import Image

from clean_drive.drive_core import model as models

STEERING_TOLERANCE_RAD = 2e-4        # 0.01 degree
SPEED_TOLERANCE_MPS = 2e-4
# what the training counted as "no return" (Model--RLPD rlpd_core/unity_env.py _scan): behind the car and below 5 cm
HIDDEN_DEG, SHORTEST_M = [-45.5, 45.5], 0.05
PREVIOUS_LIMIT = 0.999               # rlpd_core/observations.py ActionScale.normalize


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def here(path):
    """A path written on Windows (D:\\SIMULATION\\...) as this computer has it (/sim/...)."""
    path = str(path).replace('\\', '/')
    return re.sub(r'^[A-Za-z]:/SIMULATION/', '/sim/', path)


def episode(folder):
    with np.load(os.path.join(folder, 'samples.npz')) as s:
        return s['scan'], s['measured_speed'], s['true_yaw_rate'], s['red_light']


def compare(controller, model, folder, first=0, count=None):
    """Both ways through one recorded drive. Returns the inputs and both sets of answers."""
    scans, speeds, turning, _ = episode(folder)
    last = len(scans) if count is None else min(len(scans), first + count)
    controller.reset()
    model.reset()
    waited, rows, pictures = False, [], []
    with zipfile.ZipFile(os.path.join(folder, 'frames.zip')) as frames:
        for i in range(first, last):
            with Image.open(io.BytesIO(frames.read(f'{i:06d}.jpg'))) as image:
                rgb = np.asarray(image.convert('RGB'))
            bgr = np.ascontiguousarray(rgb[..., ::-1])
            d = model.step(bgr, scans[i], float(speeds[i]), float(turning[i]))
            if d.stop:                                   # the guard holds the car: the original is not asked either
                original, waited = (0.0, 0.0), True
            else:
                if waited:
                    controller.reset()
                    waited = False
                original = controller.step(rgb, scans[i], float(speeds[i]), float(turning[i]))
            rows.append([float(original[0]), float(original[1]), d.steering_rad, d.speed_mps, float(d.stop), d.red_probability])
            pictures.append(bgr)
    return {'frame_bgr': np.stack(pictures), 'ranges_m': scans[first:last].astype(np.float32),
            'speed_mps': speeds[first:last].astype(np.float32), 'yaw_rate_radps': turning[first:last].astype(np.float32),
            'rows': np.array(rows, dtype=np.float64)}


def differences(rows):
    return {'steering_rad': float(np.abs(rows[:, 0] - rows[:, 2]).max()), 'speed_mps': float(np.abs(rows[:, 1] - rows[:, 3]).max()),
            'steps': int(len(rows)), 'stops': int(rows[:, 4].sum()),
            'steering_range_deg': [round(float(np.degrees(rows[:, 2].min())), 2), round(float(np.degrees(rows[:, 2].max())), 2)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('export', help='folder of Model--RLPD/scripts/export_actor_onnx.py (policy.onnx, export.json)')
    parser.add_argument('--name', required=True, help='the model\'s name on the car: models/<name>')
    parser.add_argument('--out', default='', help='default: <clean_ws>/models/<name>')
    parser.add_argument('--actor', default='', help='the PyTorch actor the export was made from (default: the path in export.json)')
    parser.add_argument('--rlpd', default='', help='the Model--RLPD folder (default: two levels above the export)')
    parser.add_argument('--guard-from', default='p_core_no_distill', help='a model under models/ whose traffic-light guard is used')
    parser.add_argument('--data', default='/sim/DATA/train_sim', help='the teaching drives as training samples')
    parser.add_argument('--more', nargs='*', default=['Data--ConeZigzag1203Curve_WideEntry/d000'],
                        help='drives compared besides the lap and the red-light drives')
    parser.add_argument('--check-steps', type=int, default=48, help='length of the stretch kept in check.npz')
    parser.add_argument('--keep-m', type=float, default=0.0, help='the actor was trained with LiDAR bins beyond this range counted as no return')
    parser.add_argument('--side-m', type=float, default=0.0, help='... and bins farther to the side than this (0 = off): spec.yaml lidar keep_m / side_m')
    args = parser.parse_args()
    root = os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws'))
    source = os.path.abspath(args.export)
    out = os.path.abspath(args.out or os.path.join(root, 'models', args.name))
    with open(os.path.join(source, 'export.json'), encoding='utf-8') as f:
        made = json.load(f)
    onnx_file = os.path.join(source, made['file']['name'])
    if sha256(onnx_file) != made['file']['sha256']:
        sys.exit(f'[export] {onnx_file} is not the file its export.json describes')
    actor_file = here(args.actor or made['source']['actor'])
    if sha256(actor_file) != made['source']['sha256']:
        sys.exit(f'[export] {actor_file} is not the actor the export was made from')
    contract, scale, architecture = made['input_contract'], made['action_scale'], made['architecture']
    if contract['version'] != 3 or contract['control_hz'] != 10:
        sys.exit(f'[export] input contract {contract["version"]} at {contract["control_hz"]} Hz: this tool knows version 3 at 10 Hz')
    guard_folder = os.path.join(root, 'models', args.guard_from)
    guard_spec = models.read_spec(guard_folder)['guard']

    sys.path.insert(0, os.path.abspath(args.rlpd or os.path.join(source, '..', '..')))
    import torch
    from rlpd_core import inference
    from rlpd_core.inference import DrivingController
    if args.keep_m > 0 or args.side_m > 0:
        # the corridor the training cut its 360 bins to (Model--RLPD/runs/lidar_corridor_bc_*/fit_masked.py), on the original's side
        import numpy
        whole, sideways = inference.normalize_lidar, numpy.abs(numpy.sin(numpy.radians(-180.0 + numpy.arange(360) + 0.5)))

        def corridor(scan):
            bins = whole(scan)
            metres = bins * 15.0
            hide = numpy.zeros(bins.shape, bool)
            if args.keep_m > 0:
                hide |= metres > args.keep_m
            if args.side_m > 0:
                hide |= metres * sideways > args.side_m
            return numpy.where(hide, numpy.float32(1.0), bins).astype(numpy.float32)
        inference.normalize_lidar = corridor
    torch.set_num_threads(2)
    controller = DrivingController(actor_file, device='cpu')
    parameters = int(sum(p.numel() for p in controller.actor.parameters()))
    print(f'[export] {args.name}: {os.path.basename(source)}, {parameters:,} parameters, memory {architecture["hidden_dim"]}')

    os.makedirs(os.path.dirname(out), exist_ok=True)
    stage = tempfile.mkdtemp(prefix='.export-', dir=os.path.dirname(out))
    try:
        shutil.copyfile(onnx_file, os.path.join(stage, 'policy.onnx'))
        shutil.copyfile(os.path.join(guard_folder, guard_spec['file']), os.path.join(stage, 'guard.onnx'))
        spec = {
            'name': args.name, 'family': 'rlpd', 'interface': 'action',
            'backbone': f'{architecture["fpv_backbone"]} picture encoder, LiDAR 1D CNN ({architecture["pool_type"]} pool '
                        f'{architecture["pool_bins"]}), GRU {architecture["hidden_dim"]} (Model--RLPD DeployActor)',
            'parameters': parameters,
            'decisions_per_second': int(contract['control_hz']),
            'picture': {'width': 320, 'height': 180, 'jpeg_quality': 90},        # uint8 into the model, which scales it itself
            'lidar': {'bins': 360, 'max_range_m': 15.0, 'rule': 'nearest', 'min_range_m': SHORTEST_M, 'no_return_deg': HIDDEN_DEG,
                      **({'keep_m': float(args.keep_m)} if args.keep_m > 0 else {}), **({'side_m': float(args.side_m)} if args.side_m > 0 else {})},
            'action': {'steering_rad': [float(scale['steer_min']), float(scale['steer_max'])],
                       'speed_mps': [float(scale['speed_min']), float(scale['speed_max'])], 'previous_limit': PREVIOUS_LIMIT},
            'memory': int(architecture['hidden_dim']),
            'policy': 'policy.onnx',
            'guard': {'file': 'guard.onnx', 'crop_top_ratio': float(guard_spec['crop_top_ratio']), 'width': int(guard_spec['width']),
                      'height': int(guard_spec['height']), 'threshold': float(guard_spec['threshold']),
                      'stop_frames': int(guard_spec['stop_frames']), 'policy_waits': True},
            'trained_on': {
                'scan_rays': 2160,
                'scan': 'one turn from -180 to 180 deg, raw 0 = the rear; within 45.5 deg of the rear and below 5 cm: no return',
                'picture_from': 'teaching samples: 320x180 JPEG quality 90; Unity while learning: JPEG quality 75, to 320x180',
                'speed': 'measured speed in m/s (the model divides by v_max and clips)',
                'yaw_rate': 'rad/s, left turn positive, the body\'s own rate; noise 0.03-0.05 and an offset up to 0.02 rad/s in training',
                'red_light': 'another controller held the car at red; the actor began again with empty memory afterwards',
                'input_contract': int(contract['version']), 'v_max': float(architecture['v_max']),
                'yaw_rate_max': float(architecture['yaw_rate_max'])},
            'exported': {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'torch': str(torch.__version__),
                         'opset': int(made['file']['opset']), 'from_export': source, 'policy_onnx_sha256': made['file']['sha256'],
                         'from_actor': actor_file, 'actor_sha256': made['source']['sha256'],
                         'guard_from': args.guard_from, 'guard_sha256': sha256(os.path.join(stage, 'guard.onnx')),
                         'onnx_against_pytorch_at_export': made['checks'].get('recorded steps', made['checks'].get('random inputs'))},
        }
        with open(os.path.join(stage, 'spec.yaml'), 'w', encoding='utf-8') as f:
            f.write(f'# {args.name}: what drive_core needs to feed this model the way its training did.\n'
                    '# Written by tools/model_export/export_rlpd.py - export again instead of editing.\n')
            yaml.safe_dump(spec, f, sort_keys=False, allow_unicode=True)

        model = models.load(stage, providers=['CPUExecutionProvider'], threads=1)
        # recorded drives: one whole lap, the red-light drives with the longest stops, and the cones of the present layout
        lap = os.path.join(args.data, 'Data--FullLap_Empty', 'd000')
        signal_folders = sorted(os.path.join(args.data, 'Data--TrafficSignal', d) for d in os.listdir(os.path.join(args.data, 'Data--TrafficSignal'))
                                if d.startswith('d'))
        red = {f: int((np.load(os.path.join(f, 'samples.npz'))['red_light'] > 0.5).sum()) for f in signal_folders}
        signals = sorted(red, key=red.get, reverse=True)[:3]
        report, worst = {}, {'steering_rad': 0.0, 'speed_mps': 0.0, 'steps': 0, 'stops': 0}
        for folder in [lap] + signals + [os.path.join(args.data, more) for more in args.more]:
            result = differences(compare(controller, model, folder)['rows'])
            report[os.path.relpath(folder, args.data)] = result
            for key in ('steering_rad', 'speed_mps'):
                worst[key] = max(worst[key], result[key])
            for key in ('steps', 'stops'):
                worst[key] += result[key]
            print(f'[export]   {os.path.relpath(folder, args.data):44s} {result["steps"]:4d} steps: steering differs by at most '
                  f'{np.degrees(result["steering_rad"]):.5f} deg, speed {result["speed_mps"]:.6f} m/s; steering '
                  f'{result["steering_range_deg"][0]:+.1f} .. {result["steering_range_deg"][1]:+.1f} deg, guard stop in {result["stops"]} steps')
        if not (worst['steering_rad'] <= STEERING_TOLERANCE_RAD and worst['speed_mps'] <= SPEED_TOLERANCE_MPS):
            sys.exit(f'[export] NOT written: drive_core does not give the answers of the original code ({worst})')
        if worst['stops'] == 0:
            sys.exit('[export] NOT written: the guard never stopped in the red-light drives, so waiting at red was not compared')

        # check.npz: a stretch that runs into a red light, memory empty at its start
        folder = signals[0]
        stops = np.flatnonzero(np.load(os.path.join(folder, 'samples.npz'))['red_light'] > 0.5)
        first = max(0, int(stops[0]) - args.check_steps // 2) if len(stops) else 0
        stretch = compare(controller, model, folder, first=first, count=args.check_steps)
        rows = stretch['rows']
        np.savez_compressed(os.path.join(stage, 'check.npz'), frame_bgr=stretch['frame_bgr'], ranges_m=stretch['ranges_m'],
                            speed_mps=stretch['speed_mps'], yaw_rate_radps=stretch['yaw_rate_radps'],
                            steering_rad=rows[:, 2].astype(np.float32), speed_out_mps=rows[:, 3].astype(np.float32),
                            stop=rows[:, 4] > 0.5, red_probability=rows[:, 5].astype(np.float32),
                            original_steering_rad=rows[:, 0].astype(np.float32), original_speed_out_mps=rows[:, 1].astype(np.float32))
        comparison = {'drives': report, 'largest_difference': worst,
                      'check_npz': {'from': os.path.relpath(folder, args.data), 'first_sample': first,
                                    'steps': int(len(rows)), 'guard_stops': int(rows[:, 4].sum())}}
        with open(os.path.join(stage, 'spec.yaml'), 'a', encoding='utf-8') as f:
            f.write('# the comparison with the original code on recorded drives (step 2 of the export):\n')
            yaml.safe_dump({'comparison': comparison}, f, sort_keys=False)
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
