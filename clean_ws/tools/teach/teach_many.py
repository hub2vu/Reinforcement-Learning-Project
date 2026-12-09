#!/usr/bin/env python3
"""Many teaching drives in a row, each one a little different, to make a training set.

    tools/teach/teach_many.py <how many> <set name> [--stops | --cones | --cone-entry | --cone-entry-corridor | --corridor] [--floor] [--first N] [--note "what is special about this set"]

A set is named after what it holds, not after the day it was made: Data--<what>, e.g. Data--TrafficSignal, Data--FullLap_Boxes.

Before: Unity playing with Connect pressed and autonomous on (as for teach_drive.sh).
Every drive is one lap from the start (teach_drive.sh), with these things drawn anew:

  other car      40 %: as in the scene (2 m/s, it drives away)      60 %: 0.30-0.70 m/s (the teacher has to follow it)
  traffic light  25 %: stays green (drive through)                  75 %: red for 3-8 s (stop before the line)
  pushes         25 %: none (clean lap)                             75 %: sent up to 12 cm beside the line and back, now and then
  lane speed     0.9, 1.0 or 1.1 m/s on the plain lane, one of them per drive (corners, cones and tunnel keep their speeds)
  start          up to 0.4 m before / behind the usual spot, 13 cm right .. 11 cm left of the lane middle, turned up to 6 degrees

With --stops every drive is a short one for the red light only (13-22 s instead of a lap): the car starts on the lane
with its bumper 2.3-5.5 m before the stop line, the light turns red when the bumper is 1.8 m before the line
(75 %: red for 5.5-9 s, the car stops before the line and waits; 25 %: stays green, it drives through), it goes
on through the corner behind the line and the drive ends there. Pushes, lane speed, sideways place and turn at the start are drawn as for a lap;
the other car does not appear.

With --cones every drive is a short one through the staggered cones only and ends 0.8 m behind them. One of three
drives starts on the straight before the corner that leads to the cones (1-3 m before the first cone's stretch; pushes,
sideways place and turn as for a lap, but no push between the cones), the others start standing between the cones:
anywhere along them, up to 8 cm beside the line and turned up to 3 degrees. No traffic light, no other car.

With --cone-entry every drive is a clean one into and through the staggered cones of the track, ending 0.8 m behind
them: no pushes, never a start between the cones. The car starts standing in the last part of the corner before the
cones (rear axle 0.25-1.25 m before the cones' stretch), up to 5 cm beside the line and turned up to 3 degrees. For a
learner that drives the lap but does not get through the cones (2026-12-02, the RLPD model's offline data).

With --cone-entry-corridor the same drives go on through the corridor of cones that follows the staggered cones on
the track and end 0.8 m behind it (2026-12-03: the same learner then stood still or crashed at the corridor's entrance).

With --corridor the same for the corridor of cones (two rows that lead out of the lane and back) instead of the staggered
cones; the starts inside it are up to 12 cm beside the line and turned up to 5 degrees, with cones still ahead.

With --floor (any kind of drive) the floor of the lane is one of a few colours, another one per drive (FLOOR_CASES below:
the scene's own black asphalt and several greys around the real mats). Only the lane tiles change (real_car.json
road_color: their dark surface in that colour, the lines stay white); everything else of the scene, the tunnel too,
stays as it is. The camera's exposure stays the scene's automatic one, but may not go darker than the scene's own
exposure on the open lane (FLOOR_EXPOSURE_MAX_EV): so a brighter floor does not darken the rest of the picture, and in
the tunnel the exposure opens up exactly as it does in the scene (measured 2026-12-01: with that cap the scene's own
floor looks the same at every place; a fixed exposure instead made the tunnel's entrance black, lines 20 of 255).
Why: models taught on the black road lost their steering on the real grey mats (2026-11-30, docs/JETSON_PORTING.md
section 15). The first try (2026-12-01, --look: road grey + the whole picture 2-4 EV brighter) is gone: with the scene's
automatic exposure it washed out the dark places (the tunnel's floor came out at 208 of 255, the lines gone).
The teacher drives by ground truth, so its answers are the same whatever the floor looks like.

Before the first drive, and again before every drive (teach_drive.sh), Unity writes its map anew, so the line is made
from the scene as it is now, also when cones were moved while Unity plays.

Drive number N of a set always gets the same draw, so a set can be continued (--first) or made again.
The draw comes from the set's name; a set that was renamed keeps drawing from its first name ('made_as' in summary.json).
Raw recordings: ~/teach_runs/<set>/dNNN      samples of the drives that passed the check: /sim/DATA/train_sim/<set>/dNNN
At the end Unity's values are put back and <set>/summary.json is written.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np

import lane_clear
import unity_setting
import wsl_clock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src', 'clean_sim'))
from clean_sim.teacher import route as R  # noqa: E402  the line the teacher drives along (no ROS in that file)
from clean_sim.teacher.driving import cone_gap, footprint  # noqa: E402  where the car body is (no ROS either)

MAP = unity_setting.MAP
LAP_SECONDS = 66.0           # one lap with the scene's own values (other car drives away, red for 5 s)
NPC_STRETCH_M = 5.4          # how far the other car drives along the lane
USUAL_SPEED = 0.70           # [m/s] the teacher's own speed on that stretch
CRUISE = (0.9, 1.0, 1.1)     # [m/s] speed on the plain lane: one of these per drive (the car's top speed is 1.11: duty limit 0.09)
LAP_CRUISE = 0.80            # [m/s] the lane speed LAP_SECONDS was measured with = sim.yaml; drives without a drawn speed used it
LANE_AT_CRUISE_M = 8.0       # [m] of a lap that are driven at that speed (the plain lane is 12.7 m, less speeding up and braking)


# short drives for the red light (--stops)
STOP_BEFORE_M = (2.3, 5.5)   # [m] front bumper to the stop line at the start
STOP_RED_S = (5.5, 9.0)      # [s] red long enough that the car comes to a stand (from red to standing took 4.2-4.9 s on 2026-11-29)
RED_BEGINS_M = 1.8           # [m] bumper to the line when the light turns red (where the scene's trigger zone begins; measured 1.76-1.82)
STOP_START_S = 3.0           # [s] until the teacher is up and the car has got going
STOP_GO_ON_S = 6.0           # [s] from green until the car is through the corner behind the line and 0.8 m further
STOP_THROUGH_S = 7.5         # [s] the same without a stop, counted from where the light would have turned red (9.0 ended in the next corner)

# short drives through the staggered cones (--cones)
CONE_BEFORE_M = (1.0, 3.0)   # [m] rear axle to the cones' stretch at the start: where the line is straight within this range
CONE_GO_ON_M = 0.8           # [m] how far behind the cones' stretch the drive goes on (a practice lane: at most to where the
                             # teacher brakes for the end of its line, route.brakes_for_end(); make_samples.py makes no sample after it)
CONE_SLOWER = 1.05           # the car needs this many times the time the route's speeds give (laps of 2026-11-28: 1.01)
# Between the cones the drives are all alike (0.4 cm apart on 2026-11-29: no pushes there, the gap is 4-5 cm), so
# two of three start standing between the cones instead, somewhere along them, beside the line and turned: the way back to the line.
CONE_INSIDE_SHARE = 0.67
# such a start, per kind of stretch: up to [m] beside the line (less where a cone or the lane line is nearer), turned up to
# [deg], and at least [m] of the stretch still ahead.
#   staggered cones: 4-5 cm to the cones on the line; with 4.5 degrees one of four such starts came within 1 cm of a cone
#   corridor: 8.6 cm to the cones on the line (2026-11-29); its stretch goes on 1.8 m behind its last cone, so 2.3 m
#             ahead = half a metre of cones ahead
CONE_INSIDE = {R.CONES: (0.08, 3.0, 1.0), R.CORRIDOR: (0.12, 5.0, 2.3)}
CONE_START_S = 2.0           # [s] until the teacher is up and the car has got going (with 3.0 the drives ended 1.2-2.0 m behind the cones)
CONE_START_GAP_M = 0.07      # [m] at such a start the body is this far from every cone's square, at least
LANE_START_EDGE_M = 0.33     # [m] ... and its corners are no further from the lane middle (the lane line is at 0.35)

# clean drives into the staggered cones (--cone-entry, 2026-12-02): demonstrations for a learner that drives the lap
# but does not get through the cones. No pushes, and never a start between the cones.
ENTRY_BEFORE_M = (0.25, 1.25)  # [m] rear axle to the cones' stretch at the start, standing: in the last part of the corner before the cones
                               # (where the RLPD training puts the car: Model--RLPD config/spawn_zigzag.yaml, 0.34-0.74 m before the stretch)
ENTRY_BESIDE = (0.05, 3.0)     # at the start: up to [m] beside the line, turned up to [deg]
ENTRY_LANE_EDGE_M = 0.38       # [m] in these drives the body's corners may be this far from the lane middle (check_drive.py --lane-edge;
                               # the lane line is at 0.35, the edge of the asphalt at 0.54). 2026-12-02: with the cones 0.9-1.1 m apart
                               # the line swings up to 19 cm to each side (it keeps 15 cm from the cones where the car can), and the
                               # first such drive had a corner 35.6 cm from the lane middle, 10 cm from the nearest cone

# the floor of the lane (--floor): (name, colour of the tiles' dark surface "r g b" or None = as the scene has it, share).
# What each comes out as in the camera picture is measured with tools/teach/look_places.py (docs/SIM_REAL_CALIBRATION.md
# "바닥 색상 경우"): on the open lane about its own number (grey 130 -> 124, grey 180 -> 180), lines 218.
# The real mats of 2026-11-30: 113-156 in the picture, a little warm (R - G +3, B - G -1).
FLOOR_CASES = (
    ('asphalt', None, 1),                  # the scene's own floor (44, black in the picture)
    ('grey 80', '82 80 79', 1),
    ('grey 105', '108 105 103', 2),
    ('grey 130', '133 130 128', 2),
    ('grey 155', '158 155 153', 2),
    ('grey 180', '183 180 178', 1),
    ('cool grey 130', '124 130 138', 1),
    ('warm grey 130', '140 130 118', 1),
)
FLOOR_EXPOSURE_MAX_EV = 9.0  # real_car.json exposure_limit_max_ev of every drive made with --floor: the automatic exposure may not go
                             # darker than this. 9 = what the scene's automatic exposure settles at on the open lane with its own
                             # black floor (measured 2026-12-01: fixed EV 9 and automatic give the same picture at the start, road 13, lines 214)
FLOOR_EXPOSURE_MIN_EV = -10.0  # ... and may open up as far as it wants (the tunnel)
LOOK_SETTLE_S = 3.0          # [s] until Unity has read the file and the picture has settled


def draw_floor(set_name, number):
    """The floor of the lane in drive `number` of this set. Its own draw: the other things of a drive stay as they were."""
    rng = random.Random(f'{set_name}/{number}/floor')
    name, colour, _ = rng.choices(FLOOR_CASES, weights=[c[2] for c in FLOOR_CASES])[0]
    return {'floor': name, 'road_color': colour or '', 'exposure_max_ev': FLOOR_EXPOSURE_MAX_EV}


def start_pose(m, route, s, left, turn):
    """Text for Unity's car_restart_pose ("x z fx fz"): rear axle at arc position s of the route, `left` metres to
    the left of it, turned by `turn`. Unity places the body's own origin, which lies ahead of the rear axle."""
    i = route.index(s)
    (x, z), h = route.xy[i], float(route.heading[i])
    ahead = math.hypot(m['car_x'] - m['rear_axle_x'], m['car_z'] - m['rear_axle_z'])
    pose = (x + ahead * math.cos(h + turn) - left * math.sin(h), z + ahead * math.sin(h + turn) + left * math.cos(h),
            math.cos(h + turn), math.sin(h + turn))
    return ' '.join(f'{v:.4f}' for v in pose)


def draw_lap(set_name, number, m, route):
    """What is different in drive `number` of this set (one lap). m = Unity's map, route = the teacher's line."""
    rng = random.Random(f'{set_name}/{number}')
    npc = -1.0 if rng.random() < 0.40 else round(rng.uniform(0.30, 0.70), 2)
    red = 0.0 if rng.random() < 0.25 else round(rng.uniform(3.0, 8.0), 1)
    push = 0.0 if rng.random() < 0.25 else 12.0
    along, left, turn = rng.uniform(-0.4, 0.4), rng.uniform(-0.13, 0.11), math.radians(rng.uniform(-6.0, 6.0))
    usual, _ = route.nearest(m['rear_axle_x'], m['rear_axle_z'])             # where the car stands when Play begins
    seconds = LAP_SECONDS + 2.0 - along / USUAL_SPEED
    if npc > 0:
        seconds += max(0.0, NPC_STRETCH_M / npc - NPC_STRETCH_M / USUAL_SPEED)
    seconds += red - 5.0 if red > 0 else -4.0
    cruise = random.Random(f'{set_name}/{number}/cruise').choice(CRUISE)     # its own draw: the others stay as they were
    seconds -= LANE_AT_CRUISE_M * (1.0 / LAP_CRUISE - 1.0 / cruise)
    return {'number': number, 'kind': 'lap', 'npc_speed_mps': npc, 'light_red_s': red, 'push_cm': push, 'push_seed': number, 'cruise_mps': cruise,
            'start_pose': start_pose(m, route, usual + along, left, turn), 'start_along_m': round(along, 2), 'start_left_m': round(left, 2),
            'start_turn_deg': round(math.degrees(turn), 1), 'seconds': int(round(seconds))}


def draw_stop(set_name, number, m, route):
    """What is different in drive `number` of this set (a short drive for the red light, see the top of the file)."""
    rng = random.Random(f'{set_name}/{number}')
    red = 0.0 if rng.random() < 0.25 else round(rng.uniform(*STOP_RED_S), 1)
    push = 0.0 if rng.random() < 0.25 else 12.0
    before, left, turn = rng.uniform(*STOP_BEFORE_M), rng.uniform(-0.13, 0.11), math.radians(rng.uniform(-6.0, 6.0))
    cruise = rng.choice(CRUISE)
    at = route.stop_s + R.RouteSettings().stop_gap - before                  # stop_s: the rear axle when the bumper is stop_gap before the line
    seconds = STOP_START_S + max(0.0, before - RED_BEGINS_M) / cruise + (red + STOP_GO_ON_S if red > 0 else STOP_THROUGH_S)
    return {'number': number, 'kind': 'stop', 'npc_speed_mps': -1.0, 'light_red_s': red, 'push_cm': push, 'push_seed': number, 'cruise_mps': cruise,
            'start_pose': start_pose(m, route, at, left, turn), 'start_before_line_m': round(before, 2), 'start_left_m': round(left, 2),
            'start_turn_deg': round(math.degrees(turn), 1), 'seconds': int(math.ceil(seconds))}


def draw_cones(set_name, number, m, route, zone=R.CONES):
    """What is different in drive `number` of this set (a short drive through the staggered cones, or with
    zone = R.CORRIDOR through the corridor of cones; see the top of the file)."""
    rng = random.Random(f'{set_name}/{number}')
    cones = np.flatnonzero(route.zone == zone) * R.DS                        # arc positions of the cones' stretch
    if not len(cones):
        raise SystemExit(f'the line has no stretch "{R.ZONE_NAMES[zone]}"')
    if rng.random() < CONE_INSIDE_SHARE:                                     # standing between the cones
        push, car = 0.0, R.CarShape()
        beside, turned, ahead = CONE_INSIDE[zone]
        while True:                                                          # a place where the body is clear of the cones and inside the lane
            at = rng.uniform(cones[0], cones[-1] - ahead)
            left, turn = rng.uniform(-beside, beside), math.radians(rng.uniform(-turned, turned))
            (x, y), h = route.xy[route.index(at)], float(route.heading[route.index(at)])
            x, y = x - left * math.sin(h), y + left * math.cos(h)
            edge = max(float(np.min(np.hypot(route.lane_xy[:, 0] - cx, route.lane_xy[:, 1] - cy))) for cx, cy in footprint(x, y, h + turn, car))
            in_lane = zone == R.CORRIDOR or edge <= LANE_START_EDGE_M         # a corridor leads out of the lane
            if cone_gap(x, y, h + turn, car, route.cones, R.RouteSettings().cone_radius) >= CONE_START_GAP_M and in_lane:
                break
    else:                                                                    # on the straight before the corner that leads to the cones
        push = 0.0 if rng.random() < 0.25 else 12.0
        left, turn = rng.uniform(-0.13, 0.11), math.radians(rng.uniform(-6.0, 6.0))
        begins = 0.0 if route.loop else R.LANE_BEHIND - 0.1                   # a practice lane may begin right behind the car's place at Play
        straight = [b for b in np.arange(*CONE_BEFORE_M, R.DS) if cones[0] - b >= begins and abs(route.curvature[route.index(cones[0] - b)]) < 0.05]
        if not straight:
            raise SystemExit(f'no straight piece of the line {CONE_BEFORE_M[0]:g}-{CONE_BEFORE_M[1]:g} m before the cones to start from')
        at = cones[0] - float(rng.choice(straight))
    end = min(cones[-1] + CONE_GO_ON_M, route.brakes_for_end())
    way = np.arange(at, end, R.DS)
    seconds = CONE_START_S + CONE_SLOWER * sum(R.DS / max(float(route.speed[route.index(s)]), 0.2) for s in way)
    return {'number': number, 'kind': 'corridor' if zone == R.CORRIDOR else 'cones', 'npc_speed_mps': -1.0, 'light_red_s': -1.0, 'push_cm': push,
            'push_seed': number, 'cruise_mps': LAP_CRUISE, 'start_pose': start_pose(m, route, at, left, turn), 'start_before_cones_m': round(float(cones[0] - at), 2), 'start_left_m': round(left, 2),
            'start_turn_deg': round(math.degrees(turn), 1), 'seconds': int(math.ceil(seconds))}


def draw_cone_entry(set_name, number, m, route, through_corridor=False):
    """What is different in drive `number` of this set (--cone-entry: a clean drive into and through the staggered
    cones, see the top of the file; through_corridor: and on through the corridor of cones behind them).
    Its own draw: the draws of --cones stay as they were."""
    rng = random.Random(f'{set_name}/{number}/entry')
    cones = np.flatnonzero(route.zone == R.CONES) * R.DS                     # arc positions of the cones' stretch
    if not len(cones):
        raise SystemExit(f'the line has no stretch "{R.ZONE_NAMES[R.CONES]}"')
    if not route.loop:
        raise SystemExit('--cone-entry is for the cones of the track (a practice lane has no corner before its cones): use --cones there')
    beside, turned = ENTRY_BESIDE
    before = rng.uniform(*ENTRY_BEFORE_M)
    left, turn = rng.uniform(-beside, beside), math.radians(rng.uniform(-turned, turned))
    at = cones[0] - before
    end = cones[-1] + CONE_GO_ON_M
    if through_corridor:
        corridor = np.flatnonzero(route.zone == R.CORRIDOR) * R.DS
        corridor = corridor[corridor > cones[-1]]                            # the corridor behind the staggered cones
        if not len(corridor):
            raise SystemExit(f'the line has no stretch "{R.ZONE_NAMES[R.CORRIDOR]}" behind the staggered cones')
        end = corridor[-1] + CONE_GO_ON_M
    way = np.arange(at, end, R.DS)
    seconds = CONE_START_S + CONE_SLOWER * sum(R.DS / max(float(route.speed[route.index(s)]), 0.2) for s in way)
    return {'number': number, 'kind': 'cones + corridor' if through_corridor else 'cones', 'start': 'entry', 'npc_speed_mps': -1.0, 'light_red_s': -1.0,
            'push_cm': 0.0, 'push_seed': number, 'cruise_mps': LAP_CRUISE,
            'start_pose': start_pose(m, route, at, left, turn), 'start_before_cones_m': round(before, 2), 'start_left_m': round(left, 2),
            'start_turn_deg': round(math.degrees(turn), 1), 'seconds': int(math.ceil(seconds))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('count', type=int)
    parser.add_argument('set_name', help='what the set holds, e.g. Data--TrafficSignal')
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument('--stops', action='store_true', help='short drives for the red light instead of laps')
    kind.add_argument('--cones', action='store_true', help='short drives through the staggered cones instead of laps')
    kind.add_argument('--cone-entry', action='store_true', help='clean short drives into and through the staggered cones of the track: '
                      'no pushes, every start right before the cones')
    kind.add_argument('--cone-entry-corridor', action='store_true', help='the drives of --cone-entry, going on through the corridor '
                      'of cones behind the staggered cones')
    kind.add_argument('--corridor', action='store_true', help='short drives through the corridor of cones instead of laps')
    parser.add_argument('--floor', action='store_true', help='another colour of the lane floor per drive (FLOOR_CASES), the automatic exposure kept from going darker for it; nothing else of the scene changes')
    parser.add_argument('--first', type=int, default=0, help='number of the first drive (to continue a set)')
    parser.add_argument('--note', default='', help='what is special about this set, e.g. the look of the scene (kept in summary.json)')
    args = parser.parse_args()
    runs = os.path.join(os.path.expanduser(os.environ.get('TEACH_RUNS', '~/teach_runs')), args.set_name)
    out = os.path.join(os.environ.get('TEACH_OUT', '/sim/DATA/train_sim'), args.set_name)
    drawn_as = summary_so_far(out).get('made_as', args.set_name)
    if args.count > 0:
        if wsl_clock.problem():
            sys.exit(wsl_clock.problem())
        try:
            unity_setting.fresh_map()                        # the scene as it is now (teach_drive.sh asks again before every drive)
        except (KeyError, TimeoutError) as error:
            sys.exit(error.args[0])
    m = R.load_map(MAP)
    route = R.build(m)
    if args.count > 0 and lane_clear.report(m, route, show=0):
        sys.exit('boxes stand in the lane or right beside it (above): the teacher would drive into them. Move them in Unity, then start again '
                 '(tools/teach/lane_clear.py --fresh shows the scene as it is then)')
    entry = args.cone_entry or args.cone_entry_corridor       # clean drives that start right before the staggered cones
    short = args.cones or args.corridor or entry              # one stretch with cones only
    if args.count > 0 and not route.loop and not short:
        sys.exit('the car stands on a practice lane away from the track (no lap, no stop line there): only --cones or --corridor can be made from here')
    env = dict(os.environ, TEACH_RUNS=runs, TEACH_OUT=out)
    if entry:
        env['TEACH_LANE_EDGE_M'] = str(ENTRY_LANE_EDGE_M)
    failed_in_a_row = 0
    try:
        for number in range(args.first, args.first + args.count):
            name = f'd{number:03d}'
            v = (draw_cone_entry(drawn_as, number, m, route, args.cone_entry_corridor) if entry
                 else draw_cones(drawn_as, number, m, route, R.CORRIDOR if args.corridor else R.CONES) if short
                 else (draw_stop if args.stops else draw_lap)(drawn_as, number, m, route))
            look = draw_floor(drawn_as, number) if args.floor else {}
            v.update(look)
            os.makedirs(os.path.join(runs, name), exist_ok=True)
            with open(os.path.join(runs, name, 'variation.json'), 'w') as f:
                json.dump(v, f, indent=1)
            in_unity = {'road_color': f'"{look["road_color"]}"', 'road_grey': -1, 'exposure_ev': 0.0, 'exposure_fixed_ev': -100,
                        'exposure_limit_min_ev': FLOOR_EXPOSURE_MIN_EV, 'exposure_limit_max_ev': look['exposure_max_ev']} if look else {}
            unity_setting.change({'npc_speed_mps': v['npc_speed_mps'], 'light_red_s': v['light_red_s'], 'car_restart_pose': f'"{v["start_pose"]}"', **in_unity})
            time.sleep(LOOK_SETTLE_S if look else 1.5)        # Unity looks at the file once per second
            start = (f'{v["start_before_line_m"]:.2f} m before the stop line' if args.stops
                     else f'{v["start_before_cones_m"]:.2f} m before the cones' + (' (between them)' if v["start_before_cones_m"] < 0 else '') if short
                     else f'{v["start_along_m"]:+.2f} m along, other car {v["npc_speed_mps"]:g} m/s')
            print(f'[{name}] lane {v["cruise_mps"]:g} m/s, red {v["light_red_s"]:g} s, pushes {v["push_cm"]:g} cm, '
                  f'start {start} / {v["start_left_m"]:+.2f} m left / {v["start_turn_deg"]:+.1f} deg, {v["seconds"]} s'
                  + (f', floor {look["floor"]}' if look else ''), flush=True)
            done = subprocess.run([os.path.join(HERE, 'teach_drive.sh'), str(v['seconds']), name,
                                   f'push_cm:={v["push_cm"]}', f'push_seed:={v["push_seed"]}', f'cruise:={v["cruise_mps"]}'],
                                  env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            with open(os.path.join(runs, name, 'teach_drive.log'), 'w') as f:
                f.write(done.stdout)
            lines = [line for line in done.stdout.splitlines() if line.startswith(('PASSED', 'FAILED', '[teach] Unity', 'too little')) or ' samples (' in line]
            print('   ' + ' | '.join(lines or ['no result, see teach_drive.log']), flush=True)
            failed_in_a_row = 0 if done.returncode == 0 else failed_in_a_row + 1
            if failed_in_a_row >= 3:
                print('three drives in a row failed: stopping (is Unity still playing and connected?)')
                break
    finally:
        unity_setting.change({'npc_speed_mps': -1, 'light_red_s': -1, 'car_restart_pose': '""',
                              **({'road_color': '""', 'road_grey': -1, 'exposure_ev': 0.0, 'exposure_fixed_ev': -100,
                                  'exposure_limit_min_ev': 1, 'exposure_limit_max_ev': 0} if args.floor else {})})   # min above max = no limits
    summarize(runs, out, args.note)


def summary_so_far(out):
    """What summary.json of the set says so far ({} for a new set)."""
    summary_file = os.path.join(out, 'summary.json')
    if not os.path.exists(summary_file):
        return {}
    with open(summary_file) as f:
        return json.load(f)


def summarize(runs, out, note=''):
    """Count what the set holds now (all drives of the set, not only the ones made in this call)."""
    summary_file = os.path.join(out, 'summary.json')
    before = summary_so_far(out)
    kept = {'note': note or before.get('note', '')}           # keep the note of an earlier call
    if 'made_as' in before:                                   # and the first name of a set that was renamed
        kept['made_as'] = before['made_as']
    total = {**kept, 'drives_passed': 0, 'drives_failed': 0, 'samples': 0, 'seconds': 0.0, 'zones': {}, 'samples_red_light': 0, 'samples_standing': 0,
             'samples_with_other_car': 0, 'samples_pushed': 0, 'drives_green_light': 0, 'drives_following': 0, 'drives_pushed': 0,
             'stood_at_red': 0, 'lane_speed_mps': [], 'floor': {}, 'exposure_max_ev': [], 'road_grey': [], 'exposure_ev': [], 'failed': {}}
    for name in sorted(os.listdir(runs)):
        if not os.path.isdir(os.path.join(runs, name)):       # other files may lie beside the drives (a copy of the map, notes)
            continue
        meta_file, check_file = os.path.join(out, name, 'meta.json'), os.path.join(runs, name, 'check.json')
        if os.path.exists(meta_file):
            with open(meta_file) as f:
                meta = json.load(f)
            total['drives_passed'] += 1
            total['seconds'] = round(total['seconds'] + meta['seconds'], 1)
            for key in ('samples', 'samples_red_light', 'samples_standing', 'samples_with_other_car', 'samples_pushed'):
                total[key] += meta[key]
            for zone, n in meta['zones'].items():
                total['zones'][zone] = total['zones'].get(zone, 0) + n
            v = meta.get('variation', {})
            total['drives_green_light'] += v.get('light_red_s') == 0
            total['drives_following'] += v.get('npc_speed_mps', -1) > 0
            total['drives_pushed'] += v.get('push_cm', 0) > 0
            total['stood_at_red'] += sum(bool(red.get('stood')) for red in meta.get('check', {}).get('red_light', []))
            total['lane_speed_mps'].append(v.get('cruise_mps', LAP_CRUISE))     # drives made before the speed was drawn
            if 'floor' in v:                                                    # drives made with --floor
                total['floor'][v['floor']] = total['floor'].get(v['floor'], 0) + 1
                if v.get('exposure_max_ev') is not None and v['exposure_max_ev'] not in total['exposure_max_ev']:
                    total['exposure_max_ev'].append(v['exposure_max_ev'])
            if 'road_grey' in v:                                                # drives made with --look (2026-12-01, dropped)
                total['road_grey'].append(v['road_grey'])
                total['exposure_ev'].append(v['exposure_ev'])
        else:
            total['drives_failed'] += 1
            problems = ['no check (nothing recorded?)']
            if os.path.exists(check_file):
                with open(check_file) as f:
                    problems = json.load(f).get('problems', problems)
            total['failed'][name] = problems
    if total['drives_passed']:
        os.makedirs(out, exist_ok=True)
        with open(summary_file, 'w') as f:
            json.dump(total, f, indent=1, ensure_ascii=False)
    print(f'set: {total["drives_passed"]} drives passed, {total["drives_failed"]} failed; {total["samples"]} samples = {total["seconds"] / 60:.1f} min -> {out}')
    print(f'   by stretch: {total["zones"]}')
    print(f'   red light {total["samples_red_light"]}, standing {total["samples_standing"]}, other car in sight {total["samples_with_other_car"]}, pushed {total["samples_pushed"]}')
    print(f'   drives: {total["drives_green_light"]} with green light, {total["drives_following"]} following the other car, {total["drives_pushed"]} with pushes; '
          f'stood at the red light {total["stood_at_red"]} times')
    if total['lane_speed_mps']:
        speeds = total['lane_speed_mps']
        print(f'   lane speed {min(speeds):.2f}-{max(speeds):.2f} m/s; {sum(s < 0.9 for s in speeds)} drives below 0.90, {sum(s >= 0.9 for s in speeds)} at 0.90 or more')
    if total['floor']:
        print(f'   floor of the lane: ' + ', '.join(f'{name} {n}' for name, n in sorted(total['floor'].items(), key=lambda item: -item[1]))
              + f'; automatic exposure, not darker than EV {", ".join(f"{e:g}" for e in total["exposure_max_ev"])}')
    if total['road_grey']:
        print(f'   look drawn in {len(total["road_grey"])} drives: road grey {min(total["road_grey"])}-{max(total["road_grey"])}, '
              f'brightness {min(total["exposure_ev"]):+g}..{max(total["exposure_ev"]):+g} EV')
    for name, problems in total['failed'].items():
        print(f'   failed {name}: ' + '; '.join(problems))


if __name__ == '__main__':
    sys.exit(main())
