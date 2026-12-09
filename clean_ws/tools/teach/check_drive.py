#!/usr/bin/env python3
"""Check one teaching drive against the map: did the teacher do all seven tasks cleanly?

    ./run_clean.sh sim exec python3 tools/teach/check_drive.py <drive folder> [--map <sim_map.json>]

Reads /sim/truth and /ackermann_cmd from <drive folder>/bag and writes check.json and check.png next to it.
A drive is kept for training only if `passed` is true:

  nothing solid touched, body never nearer than 3 cm to the square a cone stands on, body inside the lane lines
  (except in the cone corridor),
  whenever the light was red on the approach: did not cross the stop line while it was red, and if it had
  to stand, stood with the front bumper 0-30 cm before the line (a short red may end before the car has stopped),
  never closer than 5 cm to another car,
  the recording holds the view from above (/sim/bev/compressed), this computer's clock was not set back meanwhile
  and the simulator never stood still for more than half a second.
"""
import argparse
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ackermann_msgs.msg import AckermannDriveStamped

from clean_msgs.msg import SimTruth
from clean_sim.teacher import route as R
from clean_sim.teacher.driving import body_gap, footprint
from clean_sim.teacher.driving import cone_gap as gap_to_cones

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset'))
from bag_reader import read_messages, topic_counts  # noqa: E402

OTHER_HALF_LENGTH, OTHER_HALF_WIDTH = 0.22, 0.14
CONE_HALF = 0.075        # [m] half the side of the square a cone stands on (the size Unity draws)
CONE_KEEP = 0.03         # [m] the body has to stay at least this far from every cone's square
LANE_EDGE = 0.35         # [m] the body's corners have to stay this near to the lane middle (the lane line), unless --lane-edge says otherwise
STALL_S = 0.5            # [s] Unity may stand still this long in one go (a short hitch: the same picture for a few decisions)
ENDS_EARLY_S = 6.0       # [s] the truth in the bag may end this much before the asked time (the teacher needs 2.2-3.5 s to come up)
BEV_PER_S = 10.0        # the recording has to hold at least this many pictures from above per second (one per decision)


def load(bag_dir):
    truth, cmd = [], []
    for topic, stamp, msg in read_messages(bag_dir, {'/sim/truth': SimTruth, '/ackermann_cmd': AckermannDriveStamped}):
        if topic == '/sim/truth':
            cars = [v for pair in zip(msg.car_x, msg.car_y) for v in pair][:4]
            truth.append([stamp * 1e-9, msg.x, msg.y, msg.yaw, msg.speed, msg.collisions, float(msg.red_light)] + cars + [np.nan] * (4 - len(cars))
                         + [msg.sim_time])
        else:
            cmd.append([stamp * 1e-9, msg.drive.steering_angle, msg.drive.speed])
    return np.array(truth), np.array(cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('drive')
    parser.add_argument('--map', default=os.environ.get('UNITY_MAP') or (os.environ.get('CLEAN_UNITY_PROJECT') or '/sim/AutoDRIVE') + '/Logs/sim_map.json')
    parser.add_argument('--asked', type=float, default=0.0, help='how long the drive was to be recorded [s]: far less in the bag is a problem')
    parser.add_argument('--lane-edge', type=float, default=LANE_EDGE,
                        help=f'[m] the body\'s corners may be this far from the lane middle (default {LANE_EDGE}: the lane line). '
                             'teach_drive.sh passes $TEACH_LANE_EDGE_M (teach_many.py --cone-entry)')
    args = parser.parse_args()
    sim_map = R.load_map(args.map)
    car = R.CarShape()
    route = R.build(sim_map, R.RouteSettings(), car)
    T, C = load(os.path.join(args.drive, 'bag'))
    if len(T) < 50 or len(C) < 10:
        sys.exit(f'too little in the bag: {len(T)} truth samples, {len(C)} decisions')
    t, x, y, yaw, v = T[:, 0] - T[0, 0], T[:, 1], T[:, 2], T[:, 3], T[:, 4]
    dt = float(np.median(np.diff(t)))
    s_prev, S, OFF = None, [], []
    for a, b in zip(x, y):
        s_prev, off = route.nearest(a, b, around=s_prev)
        S.append(s_prev); OFF.append(off)
    S, OFF = np.array(S), np.array(OFF)
    zones = np.array([route.zone[route.index(q)] for q in S])
    distance = float(np.sum(np.abs(v[1:]) * np.diff(t)))
    cone_gap = np.array([gap_to_cones(a, b, c, car, route.cones, CONE_HALF) for a, b, c in zip(x, y, yaw)])
    edge = np.array([max(float(np.min(np.hypot(route.lane_xy[:, 0] - cx, route.lane_xy[:, 1] - cy))) for cx, cy in footprint(a, b, c, car))
                     for a, b, c in zip(x, y, yaw)])
    result = {'seconds': round(float(t[-1]), 1), 'distance_m': round(distance, 2), 'laps': round(distance / route.length, 2),
              'decisions_per_s': round(float(1 / np.median(np.diff(C[:, 0]))), 2), 'collisions': int(T[-1, 5] - T[0, 5]),
              'cone_gap_min_cm': round(float(cone_gap.min()) * 100, 1), 'stretches': {}, 'red_light': [], 'other_car': {}}
    print(f'{result["seconds"]:.0f} s, {distance:.1f} m ({result["laps"]:.2f} laps), {result["decisions_per_s"]:.1f} decisions per s, mean speed {np.abs(v).mean():.2f} m/s')
    print('stretch           time    off the line   body corner from lane middle   nearest cone   speed')
    for z, name in R.ZONE_NAMES.items():
        k = zones == z
        if not k.any():
            continue
        row = {'seconds': round(float(np.sum(k) * dt), 1), 'off_line_max_cm': round(float(np.abs(OFF[k]).max()) * 100, 1),
               'body_from_lane_middle_max_cm': round(float(edge[k].max()) * 100, 1), 'cone_gap_min_cm': round(float(cone_gap[k].min()) * 100, 1),
               'speed_min': round(float(np.abs(v[k]).min()), 2), 'speed_max': round(float(np.abs(v[k]).max()), 2)}
        result['stretches'][name] = row
        lane = f'{row["body_from_lane_middle_max_cm"]:5.1f} cm (line at 35)' if z != R.CORRIDOR else 'follows the cones   '
        print(f'  {name:14s} {row["seconds"]:5.1f} s   {row["off_line_max_cm"]:5.1f} cm       {lane}        {row["cone_gap_min_cm"]:7.1f} cm    {row["speed_min"]:.2f}-{row["speed_max"]:.2f} m/s')

    # red light: every red phase that began while the car was still before the stop point
    stop_tile = [tl for tl in sim_map['tiles'] if tl['name'].lower().startswith('stop')]
    line_x = stop_tile[0]['x'] + R.RouteSettings().stop_line_offset if stop_tile else None
    red = T[:, 6] > 0.5
    starts = np.flatnonzero(np.diff(np.concatenate([[0], red.astype(int)])) == 1)
    for i0 in starts:
        i1 = i0 + int(np.argmax(~red[i0:])) if (~red[i0:]).any() else len(red) - 1
        ahead = route.gap(S[i0], route.stop_s)
        if ahead > 6.0 or t[i1] - t[i0] < 0.5:          # far from the stop line, or only a flash (light_red_s 0 = "stays green")
            continue
        stood = np.flatnonzero(np.abs(v[i0:i1]) < 0.02)
        bumper = x[i0:i1 + 1] + car.front * np.cos(yaw[i0:i1 + 1])
        entry = {'red_seconds': round(float(t[i1] - t[i0]), 1), 'stood': bool(len(stood)),
                 'crossed_line_while_red': bool(bumper[0] < line_x and bumper.max() > line_x), 'recording_ended_while_red': bool(red[-1] and i1 >= len(red) - 2)}
        if len(stood):
            j = i0 + stood[0]
            entry['bumper_before_line_cm'] = round(float(line_x - (x[j] + car.front * math.cos(yaw[j]))) * 100, 1)
            entry['waited_s'] = round(float(len(stood) * dt), 1)
            after = np.flatnonzero((np.arange(len(v)) > i1) & (np.abs(v) > 0.1))
            entry['moved_on_after_green_s'] = round(float(t[after[0]] - t[i1]), 2) if len(after) else None
        else:
            entry['slowest_mps'] = round(float(np.abs(v[i0:i1 + 1]).min()), 2)
        result['red_light'].append(entry)
        print('  red light: ' + ', '.join(f'{k} {val}' for k, val in entry.items()))
    if not result['red_light']:
        print('  red light: none while approaching the stop line')

    seen = np.isfinite(T[:, 7])
    if seen.any():
        gaps = np.array([float(body_gap(a, b, c, car, np.array([p]), np.array([q]))[0]) - math.hypot(OTHER_HALF_LENGTH, OTHER_HALF_WIDTH)
                         for a, b, c, p, q in zip(x[seen], y[seen], yaw[seen], T[seen, 7], T[seen, 8])])
        moving = np.hypot(np.gradient(T[seen, 7]), np.gradient(T[seen, 8])) / dt > 0.05
        result['other_car'] = {'gap_min_cm': round(float(gaps.min()) * 100, 1), 'moving_seconds': round(float(np.sum(moving) * dt), 1)}
        print(f'  other car: never closer than {result["other_car"]["gap_min_cm"]:.0f} cm (it moved for {result["other_car"]["moving_seconds"]:.1f} s)')

    outside = zones != R.CORRIDOR          # none at all in a drive that begins and ends between the two rows of cones
    # this computer's clock against Unity's clock, from one sample to the next
    #   behind Unity's by a jump: the computer's clock was set back (nothing else makes arrival times go backwards)
    #   ahead of Unity's by a jump: Unity stood still for a moment (its own clock does not count a long frame in full)
    in_order = np.argsort(T[:, 11], kind='stable')
    slip = np.diff(T[in_order, 0]) - np.diff(T[in_order, 11])
    result['clock_set_s'] = [round(float(s), 2) for s in slip[slip < -0.15]]
    result['stalls_s'] = [round(float(s), 2) for s in slip[slip > 0.15]]
    if result['stalls_s']:
        print(f'  the simulator stood still {len(result["stalls_s"])} times: {result["stalls_s"]} s')

    # the view from above (ground truth picture) has to be in the recording as well
    result['bev_per_s'] = round(topic_counts(os.path.join(args.drive, 'bag')).get('/sim/bev/compressed', ('', 0))[1] / max(float(t[-1]), 1.0), 1)
    print(f'  view from above: {result["bev_per_s"]:.1f} pictures per s')

    problems = []
    if result['bev_per_s'] < BEV_PER_S:
        problems.append(f'the view from above is missing ({result["bev_per_s"]:.1f} pictures per s, wanted {BEV_PER_S:.0f} or more): '
                        'Unity real_car.json bev_port 4569, and the camera that looks down switched on')
    if result['clock_set_s']:
        problems.append(f'the clock of this computer was set back {len(result["clock_set_s"])} times during the drive (by {result["clock_set_s"][0]:+.2f} s): '
                        'commands paused and the times in the recording do not fit together')
    if result['stalls_s'] and max(result['stalls_s']) > STALL_S:
        problems.append(f'the simulator stood still for {max(result["stalls_s"]):.2f} s (allowed: {STALL_S} s)')
    if args.asked - t[-1] > ENDS_EARLY_S:
        problems.append(f'the recording ends {args.asked - t[-1]:.1f} s early ({t[-1]:.1f} of {args.asked:.0f} s): Unity stood still at the end')
    if distance < 1.0:
        problems.append(f'the car did not drive ({distance:.1f} m): does Unity take the commands (Connect, autonomous)?')
    if result['collisions']:
        problems.append(f'{result["collisions"]} collisions')
    if cone_gap.min() < CONE_KEEP:
        problems.append(f'too close to a cone ({cone_gap.min() * 100:.1f} cm from its square, wanted {CONE_KEEP * 100:.0f} or more)')
    result['lane_edge_allowed_cm'] = round(args.lane_edge * 100, 1)
    if outside.any() and edge[outside].max() > args.lane_edge:
        problems.append(f'body over the lane line ({edge[outside].max() * 100:.1f} cm from the lane middle'
                        + (f', allowed here {args.lane_edge * 100:.0f}' if args.lane_edge != LANE_EDGE else '') + ')')
    for entry in result['red_light']:
        if entry['crossed_line_while_red']:
            problems.append('red light: crossed the stop line while it was red')
        elif entry['stood'] and not 0.0 <= entry['bumper_before_line_cm'] <= 30.0:
            problems.append(f'red light: stood {entry["bumper_before_line_cm"]} cm before the line (wanted 0-30)')
    if result['other_car'] and result['other_car']['gap_min_cm'] < 5.0:
        problems.append('too close to the other car')
    result['passed'], result['problems'] = not problems, problems
    print('PASSED' if not problems else 'FAILED: ' + '; '.join(problems))
    with open(os.path.join(args.drive, 'check.json'), 'w') as f:
        json.dump(result, f, indent=1)

    fig, axes = plt.subplots(2, 1, figsize=(22, 11), gridspec_kw={'height_ratios': [2, 1]})
    ax = axes[0]
    ax.plot(route.lane_xy[:, 0], route.lane_xy[:, 1], '.', ms=1, color='silver')
    ax.plot(route.xy[:, 0], route.xy[:, 1], 'b-', lw=0.6, label='route')
    sc = ax.scatter(x[::5], y[::5], c=np.abs(v[::5]), s=4, cmap='viridis', label='rear axle (colour = speed)')
    ax.plot(route.cones[:, 0], route.cones[:, 1], '^', color='orangered', ms=4)
    if seen.any():
        ax.plot(T[seen, 7], T[seen, 8], 'm.', ms=2, label='other car')
    if red.any():
        ax.plot(x[red], y[red], 'r.', ms=2, label='while the light was red')
    plt.colorbar(sc, ax=ax, fraction=0.015)
    ax.set_aspect('equal'); ax.legend(loc='center'); ax.grid(alpha=0.3)
    ax.set_title(f'{os.path.basename(os.path.normpath(args.drive))}: ' + ('PASSED' if not problems else 'FAILED: ' + '; '.join(problems)))
    ax = axes[1]
    ax.plot(t, np.abs(v), label='speed [m/s]')
    ax.plot(C[:, 0] - T[0, 0], C[:, 2], lw=0.8, label='speed decision')
    ax.plot(C[:, 0] - T[0, 0], np.degrees(C[:, 1]) / 30, lw=0.8, label='steering decision / 30 deg')
    ax.plot(t, OFF * 10, lw=0.8, label='off the line x10 [m]')
    ax.fill_between(t, 0, 1, where=red, color='r', alpha=0.15, label='red light')
    ax.legend(ncol=5); ax.grid(alpha=0.3); ax.set_xlabel('time [s]')
    fig.tight_layout(); fig.savefig(os.path.join(args.drive, 'check.png'), dpi=100)
    return 0 if not problems else 3


if __name__ == '__main__':
    sys.exit(main())
