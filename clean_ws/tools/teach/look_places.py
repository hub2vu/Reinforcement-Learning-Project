#!/usr/bin/env python3
"""What the simulated camera shows at several places of the track, for several looks of the scene (real_car.json).

    cd ~/clean_ws
    ./run_clean.sh sim exec python3 tools/teach/look_places.py [--places start,tunnel] [--save DIR] [--lap SET/dNNN] <look> [<look> ...]

    --lap /sim/DATA/train_sim/Data--FullLap_Boxes/d003    take the places from where that recorded lap was, not from the map

    a look = values of real_car.json joined by commas, e.g.
        road_grey=-1                         the scene as it is
        road_grey=130                        only the floor of the lane lifted to grey 130
        road_grey=130,exposure_fixed_ev=7    ... and the exposure fixed
        'road_color="140 132 124"'           a floor that is not neutral grey (text values need their quotes)
    Keys that a look does not name are put to "as the scene has it" for that look.

Why places: the scene's exposure is automatic, so the same floor comes out differently where the scene is darker
(2026-12-01: +3 EV made the lane 118-140 at the start but the tunnel's floor 208, brighter than the lane outside).
look_measure.py measures at one place only.

Places (rear axle on the teacher's line, looking along it): start = where the car stands at Play; the middle of the
plain lane's longest stretch, of the staggered cones, of the corridor of cones, of the sharp turn; and 20 / 50 / 80 % of
the way through the tunnel. Before: Unity playing with Connect pressed, the simulation started (tools/sim_start.sh), no
drive running. Measured in the picture the models get (320x180), as look_measure.py does:
road = floor straight in front of the car, lines = brightest of the ground, beside = ground far left, above = above the horizon.
With --save the pictures are written as one sheet (rows = looks, columns = places) and the numbers as look_places.json.
At the end the car is back at the start and real_car.json as it was.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import look_measure  # noqa: E402
import teach_many  # noqa: E402
import unity_setting  # noqa: E402
from clean_sim.teacher import route as R  # noqa: E402

SCENE = {'road_grey': '-1', 'road_color': '""', 'exposure_ev': '0.0', 'exposure_fixed_ev': '-100', 'exposure_limit_min_ev': '1', 'exposure_limit_max_ev': '0'}
MOVE_S = 3.0              # until the car stands at a new place (Unity reads the file once per second)
SETTLE_S = 3.5            # until a new look is read and the automatic exposure has settled
PICTURES = 5


def stretches(zone, value):
    """(first index, last index) of every run of route points in that zone, the loop's seam joined."""
    on = zone == value
    if not on.any():
        return []
    if on.all():
        return [(0, len(on) - 1)]
    start = int(np.flatnonzero(~on)[0])                      # begin outside the zone, so no run is cut by the seam
    rolled = np.roll(on, -start)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], rolled.astype(int), [0]))))
    return [((a + start) % len(on), (b - 1 + start) % len(on)) for a, b in zip(edges[::2], edges[1::2])]


def places_of(m, route):
    n = len(route.xy)

    def at(run, share):
        a, b = run
        length = (b - a) % n
        return ((a + int(share * length)) % n) * R.DS

    out = {'start': None}
    for name, value, shares in (('lane', R.LANE, (0.5,)), ('cones', R.CONES, (0.4,)), ('corridor', R.CORRIDOR, (0.4,)),
                                ('sharp turn', R.SHARP_TURN, (0.4,)), ('tunnel', R.TUNNEL, (0.2, 0.5, 0.8))):
        runs = stretches(route.zone, value)
        if not runs:
            continue
        run = max(runs, key=lambda r: (r[1] - r[0]) % n)
        for share in shares:
            label = name if len(shares) == 1 else f'{name} {int(share * 100)}%'
            out[label] = teach_many.start_pose(m, route, at(run, share), 0.0, 0.0)
    return out


def places_from_drive(m, samples_file):
    """The same places taken from a recorded lap (where the car really was in each zone): for when the map has no tiles
    and no line can be made from it."""
    s = np.load(samples_file)
    zone, x, y, yaw = s['zone'], s['true_x'], s['true_y'], s['true_yaw']
    ahead = float(np.hypot(m['car_x'] - m['rear_axle_x'], m['car_z'] - m['rear_axle_z']))
    out = {'start': None}
    for name, value, shares in (('lane', R.LANE, (0.5,)), ('cones', R.CONES, (0.4,)), ('corridor', R.CORRIDOR, (0.4,)),
                                ('sharp turn', R.SHARP_TURN, (0.4,)), ('tunnel', R.TUNNEL, (0.2, 0.5, 0.8))):
        ids = np.flatnonzero(zone == value)
        if len(ids) < 5:
            continue
        runs = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
        run = max(runs, key=len)
        for share in shares:
            i = int(run[int(share * (len(run) - 1))])
            label = name if len(shares) == 1 else f'{name} {int(share * 100)}%'
            out[label] = ' '.join(f'{v:.4f}' for v in (x[i] + ahead * np.cos(yaw[i]), y[i] + ahead * np.sin(yaw[i]), np.cos(yaw[i]), np.sin(yaw[i])))
    return out


def main():
    arguments = sys.argv[1:]
    save = None
    only = None
    lap = None
    if '--lap' in arguments:
        i = arguments.index('--lap'); lap = arguments[i + 1]; del arguments[i:i + 2]
    if '--save' in arguments:
        i = arguments.index('--save'); save = arguments[i + 1]; del arguments[i:i + 2]
    if '--places' in arguments:
        i = arguments.index('--places'); only = [p.strip() for p in arguments[i + 1].split(',')]; del arguments[i:i + 2]
    if not arguments or any('=' not in a for a in arguments):
        sys.exit(__doc__)
    looks = []
    for argument in arguments:
        values = dict(SCENE)
        for pair in argument.split(','):
            key, value = pair.split('=', 1)
            if key not in SCENE:
                sys.exit(f'{key} is not a value of the look ({", ".join(SCENE)})')
            values[key] = value
        looks.append((argument, values))
    with open(unity_setting.PATH, encoding='utf-8') as f:
        before = json.load(f)
    missing = [k for k in SCENE if k not in before]
    if missing:
        sys.exit(f'{unity_setting.PATH} has no {", ".join(missing)}: Unity\'s Assets/Scripts/RealCar/RealCarLook.cs is older than 2026-12-01 (afternoon)')

    unity_setting.change({'car_restart_pose': '""'})
    unity_setting.fresh_map()
    m = R.load_map(unity_setting.MAP)
    if lap:
        places = places_from_drive(m, os.path.join(lap, 'samples.npz') if os.path.isdir(lap) else lap)
    else:
        places = places_of(m, R.build(m))
    if only:
        places = {k: v for k, v in places.items() if any(k == o or k.startswith(o + ' ') for o in only)}
    if not places:
        sys.exit('none of these places is on this track')

    rclpy.init()
    node = Node('look_places')
    latest = [None, 0]

    def on_picture(msg):
        latest[0] = msg
        latest[1] += 1

    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
    node.create_subscription(CompressedImage, look_measure.TOPIC, on_picture, qos)

    def wait(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)

    def take():
        rows, small, seen, end = [], None, latest[1], time.monotonic() + 10.0
        while len(rows) < PICTURES and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.2)
            if latest[1] == seen:
                continue
            seen = latest[1]
            bgr = cv2.imdecode(np.frombuffer(latest[0].data, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            row, small = look_measure.measure(bgr)
            row['mean'] = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
            rows.append(row)
        if not rows:
            sys.exit(f'no picture on {look_measure.TOPIC}: Unity playing with Connect pressed, and tools/sim_start.sh running?')
        return {k: float(np.median([r[k] for r in rows])) for k in rows[0]}, small

    results = {label: {} for label, _ in looks}
    tiles = {label: {} for label, _ in looks}
    number = int(time.time()) % 900000
    try:
        for place, pose in places.items():
            number += 1
            unity_setting.change({'car_restart_pose': f'"{pose}"' if pose else '""', 'car_restart': number})
            wait(MOVE_S)
            for label, values in looks:
                unity_setting.change(values)
                wait(SETTLE_S)
                row, small = take()
                results[label][place] = row
                tiles[label][place] = small
                print(f'{place:12s} {label:44s} road {row["road"]:4.0f}  lines {row["lines"]:4.0f}  beside {row["beside"]:4.0f}  above {row["above"]:4.0f}  whole picture {row["mean"]:4.0f}', flush=True)
    finally:
        unity_setting.change({**{k: json.dumps(before[k]) for k in SCENE}, 'car_restart_pose': json.dumps(before.get('car_restart_pose', '')), 'car_restart': number + 1})
        node.destroy_node()
        rclpy.shutdown()

    names = list(places)
    print('\nroad / lines in the picture (real track 2026-11-30: road 113-156, lines 252)')
    print(f'{"look":44s} ' + ' '.join(f'{n[:11]:>11s}' for n in names))
    for label, _ in looks:
        print(f'{label:44s} ' + ' '.join(f'{results[label][n]["road"]:5.0f}/{results[label][n]["lines"]:<5.0f}' for n in names))
    if save:
        os.makedirs(save, exist_ok=True)
        rows = []
        for label, _ in looks:
            row = []
            for n in names:
                p = tiles[label][n].copy()
                cv2.rectangle(p, (0, 0), (320, 16), (0, 0, 0), -1)
                cv2.putText(p, f'{n}: road {results[label][n]["road"]:.0f} lines {results[label][n]["lines"]:.0f}', (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
                row.append(p)
            strip = np.hstack(row)
            cv2.rectangle(strip, (0, 164), (min(strip.shape[1], 9 * len(label) + 8), 180), (0, 0, 0), -1)
            cv2.putText(strip, label, (3, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
            rows.append(strip)
        cv2.imwrite(os.path.join(save, 'look_places.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
        with open(os.path.join(save, 'look_places.json'), 'w') as f:
            json.dump(results, f, indent=1)
        print(f'saved {save}/look_places.jpg and look_places.json')


if __name__ == '__main__':
    main()
