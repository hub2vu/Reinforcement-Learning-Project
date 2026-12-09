#!/usr/bin/env python3
"""Convert one legacy "--record" session (camera.mjpeg + frames.jsonl + rosbag/) into plain, time-aligned files.

    ./run_clean.sh sim exec python3 tools/dataset/convert_recording.py <.../recording> <output session folder>

The input folder is only read. Output (see README.md in this folder for the column meanings):
    meta.json, duty.csv, servo.csv, vesc.csv, joy.csv, imu.csv, scan.npz,
    camera/camera.mjpeg (the original JPEG bytes, hard link or copy), camera/frames.csv, synced.csv
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bag_reader import topic_counts  # noqa: E402
from export_streams import SPEED_TO_ERPM_GAIN, export  # noqa: E402
import sync_table  # noqa: E402


def cell(value):
    if isinstance(value, float):
        return '' if math.isnan(value) else f'{value:.9g}'
    return str(int(value)) if isinstance(value, (int, np.integer)) else str(value)


def write_csv(path, columns, rows):
    with open(path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([cell(v) for v in row])


def timing(t_ns):
    t = np.asarray(t_ns, dtype=np.int64)
    if len(t) < 2:
        return dict(count=int(len(t)))
    dt = np.diff(t) / 1e6
    span = (t[-1] - t[0]) / 1e9
    return dict(count=int(len(t)), rate_hz=round((len(t) - 1) / span, 2) if span > 0 else None,
                dt_median_ms=round(float(np.median(dt)), 2), dt_p95_ms=round(float(np.percentile(dt, 95)), 2),
                dt_max_ms=round(float(dt.max()), 1), out_of_order=int((dt < 0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('recording', help='folder with camera.mjpeg, frames.jsonl and rosbag/')
    parser.add_argument('output', help='session folder to create')
    parser.add_argument('--source', default='', help='where the recording came from (written to meta.json)')
    args = parser.parse_args()
    rec, out = os.path.abspath(args.recording), os.path.abspath(args.output)
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f'{out} already exists and is not empty')
    os.makedirs(os.path.join(out, 'camera'), exist_ok=True)

    load = lambda name: json.load(open(os.path.join(rec, name)))  # noqa: E731
    recording, video = load('recording.json'), load('video_status.json')
    frames = [json.loads(line) for line in open(os.path.join(rec, 'frames.jsonl')) if line.strip()]
    print(f'{os.path.basename(os.path.dirname(rec))}: {len(frames)} frames, reading rosbag ...', flush=True)
    bag = os.path.join(rec, 'rosbag')
    streams = export(bag)

    firsts = [frames[0]['capture_ros_ns']] + [s['rows'][0][0] for n, s in streams.items() if n != 'scan' and s['rows']]
    if 'scan' in streams:
        firsts.append(int(streams['scan']['t_ns'][0]))
    t0 = min(firsts)
    rel = lambda t_ns: (int(t_ns) - t0) / 1e9  # noqa: E731

    stats = {}
    for name in ('duty', 'servo', 'vesc', 'joy', 'imu'):
        stream = streams[name]
        write_csv(os.path.join(out, name + '.csv'), ['t'] + stream['columns'],
                  ([round(rel(row[0]), 6)] + list(row) for row in stream['rows']))
        stats[name] = timing([row[0] for row in stream['rows']])
    if 'scan' in streams:
        scan = streams['scan']
        np.savez_compressed(os.path.join(out, 'scan.npz'), t=(scan['t_ns'] - t0) / 1e9, t_ns=scan['t_ns'],
                            t_recv_ns=scan['t_recv_ns'], ranges=scan['ranges'], counts=scan['counts'],
                            **{k: v for k, v in scan['meta'].items() if k != 'frame_id'})
        stats['scan'] = dict(timing(scan['t_ns']), samples_min=int(scan['counts'].min()),
                             samples_max=int(scan['counts'].max()), **scan['meta'])

    # camera: the original MJPEG bytes, plus one row per frame
    source_video, target_video = os.path.join(rec, 'camera.mjpeg'), os.path.join(out, 'camera', 'camera.mjpeg')
    try:
        os.link(source_video, target_video)
    except OSError:
        shutil.copy2(source_video, target_video)
    frame_t = [f['capture_ros_ns'] for f in frames]
    write_csv(os.path.join(out, 'camera', 'frames.csv'),
              ['frame', 't', 't_ns', 'sequence', 'offset', 'size', 'capture_monotonic_ns', 'received_monotonic_ns'],
              ([f['frame'], round(rel(f['capture_ros_ns']), 6), f['capture_ros_ns'], f['sequence'], f['offset'], f['size'],
                f['capture_monotonic_ns'], f['received_monotonic_ns']] for f in frames))
    stats['camera'] = dict(timing(frame_t), width=video['width'], height=video['height'],
                           sequence_gaps=int(sum(b['sequence'] - a['sequence'] - 1 for a, b in zip(frames, frames[1:]))))

    columns, table = sync_table.build(frame_t, streams)
    integer = {'deadman', 'scan_index'}
    write_csv(os.path.join(out, 'synced.csv'), ['frame', 't', 't_ns'] + columns,
              ([f['frame'], round(rel(f['capture_ros_ns']), 6), f['capture_ros_ns']] +
               [int(v) if c in integer and not math.isnan(v) else float(v) for c, v in zip(columns, row)]
               for f, row in zip(frames, table)))

    # checks
    size = os.path.getsize(target_video)
    checks = {'video_bytes_match_index': size == frames[-1]['offset'] + frames[-1]['size'],
              'frame_count_matches_recorder': len(frames) == video['frames']}
    with open(target_video, 'rb') as handle:
        shapes = []
        for f in (frames[0], frames[len(frames) // 2], frames[-1]):
            handle.seek(f['offset'])
            image = cv2.imdecode(np.frombuffer(handle.read(f['size']), np.uint8), cv2.IMREAD_COLOR)
            shapes.append(None if image is None else list(image.shape))
    checks['decoded_frames_first_mid_last'] = shapes
    bag_topics = topic_counts(bag)
    last = max([frame_t[-1]] + [s['rows'][-1][0] for n, s in streams.items() if n != 'scan' and s['rows']])
    meta = dict(
        session=os.path.basename(out), source=args.source, mode=recording.get('mode'),
        legacy_config_id=recording.get('config'), start_unix_ns=t0, duration_s=round((last - t0) / 1e9, 2),
        time_axis='t = seconds since start_unix_ns; t_ns = ROS/unix clock in ns (header stamp, else receive time)',
        speed_to_erpm_gain=SPEED_TO_ERPM_GAIN, streams=stats, checks=checks,
        topics_not_exported=sorted(t for t in bag_topics if t.startswith(('/hybrid_drive/', '/f1_', '/oak/traffic'))),
        files_left_in_source=['lane_analysis.jsonl', 'lane_masks.zlib', 'drive_confirmed.yaml', 'MANIFEST.json'])
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'), indent=2, ensure_ascii=False)
    print(json.dumps(dict(duration_s=meta['duration_s'], checks=checks,
                          rates={k: v.get('rate_hz') for k, v in stats.items()},
                          max_gap_ms={k: v.get('dt_max_ms') for k, v in stats.items()}), indent=1))


if __name__ == '__main__':
    main()
