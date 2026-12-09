#!/usr/bin/env python3
"""Turn one teaching drive into training samples, one per decision of the teacher (10 per second).

    ./run_clean.sh sim exec python3 tools/teach/make_samples.py <drive folder> <out folder> [--map <sim_map.json>]

For every decision (a /sim/teacher/decision message) the sample is what a model would have had at that moment:

  the newest camera picture received before it   -> frames.zip: 000000.jpg ...   (320 x 180)
  the newest LiDAR scan received before it       -> samples.npz: scan       (2160 ranges [m] as the real LiDAR at 30 Hz, inf = no return)
  the decision itself = the answer to learn      -> samples.npz: steering [rad, left +], speed [m/s]
  the newest view from above received before it  -> bev.zip: 000000.jpg ...      (as Unity sent it; ground truth, see below)

The samples of a drive follow each other without gaps, so a recurrent model can be trained on the sequence.
On a practice lane (a line that is no loop) the samples end where the teacher begins to brake for the end of its
line (route.brakes_for_end()): it slows down and stands there for nothing the car sees. meta.json `left_out_at_line_end`
counts the decisions left out.
samples.npz also holds what must NOT be fed to the model but helps to pick and judge samples: the true pose,
which stretch of the course (zone), red light, other car, measured speed, the age of picture and scan, and
`sent_steering`: what was really sent to the car. It differs from `steering` only while the teacher sent the
car beside the line on purpose (a push); the answer to learn is always `steering`.

bev.zip is ground truth as well: the picture of a camera above the car that looks straight down (/sim/bev/compressed,
Unity's SimBevCamera.cs). A real car has no such picture, so it can be something to learn (a second answer) or to
look at, never an input on the car. meta.json `bev` says how many metres it shows and which way it is turned
(Unity's Logs/sim_bev.json). A drive recorded without these pictures gets no bev.zip.

The pictures of a drive go into one zip file (stored, not compressed again): the SSD's file system gives every
file at least 1 MB, so 20 000 loose pictures of 10 kB took 20 GB. Read one with
    zipfile.ZipFile('frames.zip').read('000123.jpg')  ->  cv2.imdecode(np.frombuffer(..., np.uint8), cv2.IMREAD_COLOR)
"""
import argparse
import json
import os
import sys
import zipfile

import cv2
import numpy as np
from ackermann_msgs.msg import AckermannDriveStamped
from sensor_msgs.msg import CompressedImage, LaserScan
from vesc_msgs.msg import VescStateStamped

from clean_msgs.msg import SimTruth
from clean_sim.teacher import route as R

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset'))
from bag_reader import read_messages, topic_counts  # noqa: E402

DECISION, SENT, BEV = '/sim/teacher/decision', '/ackermann_cmd', '/sim/bev/compressed'
TOPICS = {DECISION: AckermannDriveStamped, SENT: AckermannDriveStamped, '/oak/rgb/image_raw/compressed': CompressedImage,
          '/scan': LaserScan, '/sim/truth': SimTruth, '/sensors/core': VescStateStamped, BEV: CompressedImage}


def tick(msg):
    """The teacher puts the same stamp on the decision and on the command it sends in the same tick."""
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('drive')
    parser.add_argument('out')
    parser.add_argument('--map', default=os.environ.get('UNITY_MAP') or (os.environ.get('CLEAN_UNITY_PROJECT') or '/sim/AutoDRIVE') + '/Logs/sim_map.json')
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=180)
    parser.add_argument('--jpeg-quality', type=int, default=90)
    parser.add_argument('--erpm-per-mps', type=float, default=4614.0)
    args = parser.parse_args()
    route = R.build(R.load_map(args.map))
    os.makedirs(args.out, exist_ok=True)
    frames = zipfile.ZipFile(os.path.join(args.out, 'frames.zip'), 'w', zipfile.ZIP_STORED)
    bag = os.path.join(args.drive, 'bag')
    answers = DECISION if topic_counts(bag).get(DECISION, ('', 0))[1] else SENT    # drives recorded before the pushes have only /ackermann_cmd
    with_bev = bool(topic_counts(bag).get(BEV, ('', 0))[1])
    views = zipfile.ZipFile(os.path.join(args.out, 'bev.zip'), 'w', zipfile.ZIP_STORED) if with_bev else None

    image = scan = truth = view = None
    image_t = scan_t = view_t = 0
    view_ages = []
    measured = 0.0
    rows, scans = [], []
    scan_info, s_prev, first = None, None, None
    sent, ticks = {}, []
    line_end, left_out = route.brakes_for_end(), 0
    for topic, stamp, msg in read_messages(bag, TOPICS):
        if topic == '/oak/rgb/image_raw/compressed':
            image, image_t = msg, stamp
        elif topic == '/scan':
            scan, scan_t = msg, stamp
            scan_info = scan_info or {'angle_min': float(msg.angle_min), 'angle_increment': float(msg.angle_increment),
                                      'range_min': float(msg.range_min), 'range_max': float(msg.range_max)}
        elif topic == '/sim/truth':
            truth = msg
        elif topic == '/sensors/core':
            measured = float(msg.state.speed) / args.erpm_per_mps
        elif topic == BEV:
            view, view_t = msg, stamp
        elif topic != answers:
            sent[tick(msg)] = float(msg.drive.steering_angle)
        elif image is not None and scan is not None and truth is not None and (view is not None or not with_bev):   # a decision, and everything has been seen once
            s_prev, offset = route.nearest(truth.x, truth.y, around=s_prev)
            if s_prev >= line_end:                                 # the car does not come back from there: the samples before it stay without gaps
                left_out += 1
                continue
            first = first or stamp
            ticks.append(tick(msg))
            picture = cv2.imdecode(np.frombuffer(bytes(image.data), np.uint8), cv2.IMREAD_COLOR)
            small = cv2.resize(picture, (args.width, args.height), interpolation=cv2.INTER_AREA)
            frames.writestr(f'{len(rows):06d}.jpg', cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])[1].tobytes())
            if with_bev:
                views.writestr(f'{len(rows):06d}.jpg', bytes(view.data))          # the JPG as Unity made it
                view_ages.append((stamp - view_t) * 1e-6)
            scans.append(np.asarray(scan.ranges, dtype=np.float32))
            car =min(zip(truth.car_x, truth.car_y), key=lambda c: (c[0] - truth.x) ** 2 + (c[1] - truth.y) ** 2, default=(np.nan, np.nan))
            rows.append([(stamp - first) * 1e-9, msg.drive.steering_angle, msg.drive.speed, (stamp - image_t) * 1e-6, (stamp - scan_t) * 1e-6,
                         measured, truth.x, truth.y, truth.yaw, truth.speed, truth.yaw_rate, float(truth.red_light), car[0], car[1],
                         s_prev, offset, float(route.zone[route.index(s_prev)])])
    frames.close()
    if with_bev:
        views.close()
    if not rows:
        sys.exit('no decision with picture, scan and ground truth in the bag')
    a = np.array(rows, dtype=np.float64)
    sent_steering = np.array([sent.get(k, row[1]) for k, row in zip(ticks, rows)], dtype=np.float32)
    pushed = np.abs(sent_steering - a[:, 1]) > 1e-4
    names = ['t', 'steering', 'speed', 'frame_age_ms', 'scan_age_ms', 'measured_speed', 'true_x', 'true_y', 'true_yaw', 'true_speed',
             'true_yaw_rate', 'red_light', 'other_car_x', 'other_car_y', 'route_s', 'route_offset', 'zone']
    np.savez_compressed(os.path.join(args.out, 'samples.npz'), scan=np.stack(scans), sent_steering=sent_steering,
                        **({'bev_age_ms': np.array(view_ages, dtype=np.float32)} if with_bev else {}),
                        **{n: a[:, i].astype(np.float32) for i, n in enumerate(names)},
                        **{'scan_' + k: np.float32(v) for k, v in scan_info.items()})
    gaps = np.diff(a[:, 0])
    check, variation = {}, {}
    if os.path.exists(os.path.join(args.drive, 'check.json')):
        with open(os.path.join(args.drive, 'check.json')) as f:
            check = json.load(f)
    if os.path.exists(os.path.join(args.drive, 'variation.json')):      # written by teach_many.sh: what was different in this drive
        with open(os.path.join(args.drive, 'variation.json')) as f:
            variation = json.load(f)
    meta = {'samples': len(rows), 'seconds': round(float(a[-1, 0]), 1), 'decisions_per_s': round(float(1 / np.median(gaps)), 2),
            'largest_gap_ms': round(float(gaps.max()) * 1000), 'picture': [args.width, args.height], 'scan_samples': int(scans[0].shape[0]),
            'scan': scan_info, 'frame_age_ms_median': round(float(np.median(a[:, 3])), 1), 'scan_age_ms_median': round(float(np.median(a[:, 4])), 1),
            'zones': {R.ZONE_NAMES[int(z)]: int(np.sum(a[:, 16] == z)) for z in np.unique(a[:, 16])},
            'samples_red_light': int(np.sum(a[:, 11] > 0.5)), 'samples_standing': int(np.sum(np.abs(a[:, 2]) < 0.01)),
            'samples_with_other_car': int(np.sum(np.isfinite(a[:, 12]))), 'samples_pushed': int(np.sum(pushed)),
            'route_offset_max_cm': round(float(np.abs(a[:, 15]).max()) * 100, 1), 'left_out_at_line_end': left_out,
            'source': os.path.abspath(args.drive), 'variation': variation, 'check': check,
            'columns': {'steering': 'answer: wheel angle [rad], left positive', 'speed': 'answer: speed [m/s]',
                        'scan': 'input: ranges [m], sample i at angle scan_angle_min + i * scan_angle_increment, inf = no return',
                        'frames.zip: NNNNNN.jpg': 'input: camera picture of sample N',
                        'sent_steering': 'what was sent to the car (= steering, except during a push); not an answer, not an input',
                        'other columns': 'ground truth and bookkeeping, not model input'}}
    if with_bev:
        meta['bev'] = {'age_ms_median': round(float(np.median(view_ages)), 1)}
        info_file = os.path.join(os.path.dirname(args.map), 'sim_bev.json')      # written by Unity next to the map
        if os.path.exists(info_file):
            with open(info_file) as f:
                meta['bev'].update(json.load(f))
        meta['columns']['bev.zip: NNNNNN.jpg'] = 'ground truth: the view from above at sample N (see `bev`); never an input on the real car'
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print(f'{meta["samples"]} samples ({meta["decisions_per_s"]:.1f} per s, largest gap {meta["largest_gap_ms"]} ms) -> {args.out}')
    print(f'   picture {args.width}x{args.height}, {meta["frame_age_ms_median"]:.0f} ms old at the decision; scan {meta["scan_samples"]} ranges, {meta["scan_age_ms_median"]:.0f} ms old')
    print(f'   by stretch: {meta["zones"]}; red light {meta["samples_red_light"]}, standing {meta["samples_standing"]}, other car in sight {meta["samples_with_other_car"]}')
    print(f'   during a push {meta["samples_pushed"]} samples, furthest off the line {meta["route_offset_max_cm"]} cm')
    if with_bev:
        print(f'   view from above: {meta["bev"].get("width", "?")}x{meta["bev"].get("height", "?")}, {meta["bev"]["age_ms_median"]:.0f} ms old at the decision -> bev.zip')


if __name__ == '__main__':
    main()
