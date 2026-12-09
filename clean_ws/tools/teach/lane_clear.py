#!/usr/bin/env python3
"""Is the teacher's line clear? The solid boxes of Unity's map that stand in the lane or right beside it.

    tools/teach/lane_clear.py            the map as Unity wrote it last (Logs/sim_map.json)
    tools/teach/lane_clear.py --fresh    have Unity write the map again first (Unity playing)

The car body is 28 cm wide and a teaching drive may send it 12 cm beside the line; the check of a drive lets its corners
go up to the lane line, 35 cm from the lane middle. A box whose edge is nearer than 40 cm to the line can be hit:
it is listed as IN THE WAY, and teach_many.py does not start a set then (2026-12-01: three boxes had been moved onto
the lane, and the first lap ended against one of them). Flat things (tiles), trigger zones, cones (they have their own
rule in check_drive.py) and the car itself are left out; so are boxes that hang above the car (bottom above 25 cm).
Exit code 1 when something is in the way.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src', 'clean_sim'))
from clean_sim.teacher import route as R  # noqa: E402

import unity_setting  # noqa: E402

NEAR_M = 0.40                # [m] edge of a box to the line: nearer is in the way
ABOVE_M = 0.25               # [m] a box that begins higher than this hangs above the car


def boxes_near_line(m, route):
    """[(distance of the box's edge to the line [m], collider, arc position of the nearest point [m], in the way?)], nearest first."""
    line = np.asarray(route.xy)
    rows = []
    for c in m['colliders']:
        if c.get('trigger') or not c.get('box') or c['size_y'] < 0.05 or '/Traffic Cone/' in c['path'] or c['path'].startswith('F1TENTH'):
            continue
        forward = np.array([c['fx'], c['fz']])
        forward = forward / (np.linalg.norm(forward) or 1.0)                  # the box's own z axis (size_z lies along it)
        sideways = np.array([forward[1], -forward[0]])                        # its x axis (size_x)
        d = line - np.array([c['x'], c['z']])
        out = np.hypot(np.maximum(np.abs(d @ forward) - c['size_z'] / 2, 0), np.maximum(np.abs(d @ sideways) - c['size_x'] / 2, 0))
        i = int(np.argmin(out))
        bottom = c['y'] - c['size_y'] / 2
        rows.append((float(out[i]), c, float(i * R.DS), float(out[i]) < NEAR_M and bottom < ABOVE_M))
    return sorted(rows, key=lambda row: row[0])


def report(m, route, show=8):
    """Prints the nearest boxes; returns the ones in the way."""
    rows = boxes_near_line(m, route)
    blocked = [row for row in rows if row[3]]
    print(f'{len(rows)} solid boxes in the map; nearest to the line (lane lines are 35 cm from it):')
    for out, c, s, in_the_way in rows[:max(show, len(blocked))]:
        zone = R.ZONE_NAMES.get(int(route.zone[route.index(s)]), '?')
        print(f'  {out * 100:6.1f} cm  {c["path"]:34s} at x {c["x"]:6.2f}, z {c["z"]:6.2f}, {c["size_x"]:.2f} x {c["size_z"]:.2f} m; where the line has gone {s:5.1f} m ({zone})'
              + ('   IN THE WAY' if in_the_way else ''))
    return blocked


def main():
    if '--fresh' in sys.argv:
        try:
            unity_setting.fresh_map()
        except (KeyError, TimeoutError) as error:
            sys.exit(error.args[0])
    m = R.load_map(unity_setting.MAP)
    blocked = report(m, R.build(m))
    if blocked:
        print(f'{len(blocked)} box(es) in the way: move them at least {NEAR_M * 100 - 35:.0f} cm outside the lane line (edge {NEAR_M * 100:.0f} cm or more from the lane middle)')
        sys.exit(1)
    print('the line is clear')


if __name__ == '__main__':
    main()
