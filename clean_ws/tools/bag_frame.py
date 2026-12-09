#!/usr/bin/env python3
"""Save one camera frame of a team rosbag2 (sqlite3) as a 640x360 PNG - the bag is opened read-only.

    ./run_clean.sh <car|sim> shell
    python3 tools/bag_frame.py ~/project/record/sensor_bags/drive30s_20260826_193809 [--index 100]

The .db3 is opened with the SQLite URI flags mode=ro&immutable=1 (no lock, no journal, nothing written).
The JPEG is decoded with IMREAD_REDUCED_COLOR_2 exactly like RosCompressedSource, so the PNG can be put next
to camera_node's `snapshot:=true` PNG from the car to check the on-device orientation (ARCHITECTURE.md 9).
"""
import argparse
import glob
import os
import sqlite3
import sys
import urllib.parse

import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('bag', help='rosbag2 directory (sqlite3 storage)')
    parser.add_argument('--topic', default='/oak/rgb/image_raw/compressed')
    parser.add_argument('--index', type=int, default=100, help='n-th message of the topic')
    parser.add_argument('--out', default='', help='default: $CLEAN_WS/log/bag_<bag name>_<index>.png')
    args = parser.parse_args()
    bag = os.path.abspath(os.path.expanduser(args.bag))
    dbs = sorted(glob.glob(os.path.join(bag, '*.db3')))
    if not dbs:
        sys.exit(f'no .db3 in {bag} (mcap bags: use `ros2 bag play` instead)')
    remaining = args.index
    for db in dbs:
        uri = 'file:' + urllib.parse.quote(db) + '?mode=ro&immutable=1'
        con = sqlite3.connect(uri, uri=True)
        try:
            row = con.execute('SELECT id, type FROM topics WHERE name = ?', (args.topic,)).fetchone()
            if row is None:
                sys.exit(f'{args.topic} is not in {db}')
            count = con.execute('SELECT COUNT(*) FROM messages WHERE topic_id = ?', (row[0],)).fetchone()[0]
            if remaining >= count:
                remaining -= count
                continue
            stamp, data = con.execute('SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp '
                                      'LIMIT 1 OFFSET ?', (row[0], remaining)).fetchone()
        finally:
            con.close()
        msg = deserialize_message(bytes(data), CompressedImage)
        buf = np.frombuffer(msg.data, np.uint8)
        full = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        small = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_2)
        root = os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws'))
        out = args.out or os.path.join(root, 'log', f'bag_{os.path.basename(bag)}_{args.index}.png')
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imwrite(out, small)
        print(f'{args.topic} #{args.index} (stamp {stamp}): JPEG {full.shape[1]}x{full.shape[0]} '
              f'-> {small.shape[1]}x{small.shape[0]} PNG {out}')
        return 0
    sys.exit(f'{args.topic} has fewer than {args.index + 1} messages')


if __name__ == '__main__':
    sys.exit(main())
