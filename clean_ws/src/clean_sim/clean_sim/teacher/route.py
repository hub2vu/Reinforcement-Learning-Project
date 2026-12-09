"""The line the teacher drives along, built from the simulator's map file (no ROS in this file).

Map frame as in SimTruth.msg: X = Unity x, Y = Unity z [m]. The track is a rectangle of lane tiles driven
counter-clockwise: bottom row in +X, right column in +Y, top row in -X, left column in -Y.

  1. rounded rectangle through the tile centres; the corners are arcs of `turn_radius` (the lane's own arc, radius
     half a tile, is tighter than the car can turn, so the car uses the width of the lane)
  2. on the top row the line is moved sideways for the cones:
       staggered cones standing on one lane line  -> a gentle left-right swing between them
       two rows of cones (a corridor)             -> the middle of the corridor, also where it leaves the lane
  3. per point: curvature, speed limit, and which task of the course it belongs to

A practice lane: when the car stands away from the track at Play (2026-11-29: a straight lane 31 m beside the track,
first with two groups of staggered cones, then with a corridor of cones that bends out of the lane and back), the
line is not the loop but a straight one from where the car stands, along the way it looks, moved sideways for the
cones ahead of it as on the top row. It ends 3 m behind the last cone, and the speed limit goes to zero there.

The reference point of the car is the middle of its rear axle.
"""
import json
import math
from dataclasses import dataclass

import numpy as np

DS = 0.02            # spacing of the route points [m]

# which task a route point belongs to (bookkeeping for the data set; the driving does not depend on it)
LANE, CONES, CORRIDOR, TUNNEL, SHARP_TURN = 1, 2, 3, 4, 5
ZONE_NAMES = {LANE: 'lane', CONES: 'cones', CORRIDOR: 'cone corridor', TUNNEL: 'tunnel', SHARP_TURN: 'sharp turn'}

CONE_MAX_SIDE = 0.30     # [m] the map lists everything drawn below an object named "...cone..." as a cone (also lane tiles
                         # that were put there); a cone stands on a square of 0.15 m
OFF_TRACK = 2.0          # [m] a car that stands further than this outside the track's rectangle at Play is on a practice lane
LANE_BEHIND = 1.0        # [m] the practice lane's line begins this far behind the car's place at Play
LANE_AFTER = 3.0         # [m] ... and ends this far behind the last cone; the last metre has speed limit 0
LANE_REACH = 1.5         # [m] cones up to this far beside the practice lane's middle belong to it (a corridor leaves the lane)
SPEED_AHEAD = 0.1        # [m] the teacher takes the lower of the speed limits where the car is and this far ahead


@dataclass
class CarShape:
    wheelbase: float = 0.33
    front: float = 0.38          # rear axle -> front bumper
    rear: float = 0.05           # rear axle -> rear bumper
    half_width: float = 0.14


@dataclass
class RouteSettings:
    turn_radius: float = 0.80    # [m] corner arcs of the reference line (the car's tightest circle is 0.65 m)
    lane_width: float = 0.70
    cone_radius: float = 0.075   # [m] half the side of the square a cone stands on
    # The staggered cones stand 63-69 cm apart and leave no straight way through (22 cm between the last two pairs,
    # the body is 28 cm wide): the car cannot swing as far as the line asks (its tightest circle is 0.65 m), it
    # swings as far as it can. These two values gave the largest distance to the cones with a model of the car
    # while the body stays inside the lane lines (clean_sim/teacher/README.md, cone arrangement of 2026-11-28).
    slalom_keep: float = 0.15    # [m] the line passes each staggered cone with the side of the body this far from the cone's square
    slalom_lead: float = 0.08    # [m] the rear axle is furthest from a cone this far before the cone (the body is ahead of the axle)
    # On the practice lane of 2026-11-29 the cones stand 19-24 cm from the lane middle, every 62-70 cm. Driven in Unity:
    # 0.13 left 4.4 cm to the cones (body 31 cm from the lane middle), 0.15 only 2.3-2.9 cm (33.5 cm). On the track
    # itself 0.13 would be worse than 0.15 (model: 3.0 against 4.7 cm), so the lane has its own value.
    lane_slalom_keep: float = 0.13   # [m] slalom_keep on a practice lane
    blend: float = 0.90          # [m] distance over which the line leaves / rejoins the lane centre
    corridor_smooth: float = 0.90    # [m] rounding of the corridor's kinks (0.70 left 1 cm less to the cones: the nose swings out after the far bend)
    cruise: float = 0.80         # [m/s] on the plain lane
    turn_speed: float = 0.50     # [m/s] in the corner arcs
    cone_speed: float = 0.50     # [m/s] between cones
    tunnel_speed: float = 0.60
    lateral_accel: float = 0.45  # [m/s^2] speed limit from curvature
    brake: float = 0.40          # [m/s^2] how early the speed comes down before a slower stretch
    stop_gap: float = 0.10       # [m] front bumper to the stop line when waiting at red
    stop_line_offset: float = -0.016 # [m] painted line relative to the middle of the StopLine tile, along the lane (measured in the camera picture)


@dataclass
class Route:
    xy: np.ndarray               # (N, 2) points, DS apart: a closed loop, or one straight way (practice lane, loop = False)
    heading: np.ndarray          # (N,) direction of travel [rad]
    curvature: np.ndarray        # (N,) left positive [1/m]
    speed: np.ndarray            # (N,) speed limit [m/s]
    zone: np.ndarray             # (N,) LANE, CONES, ...
    length: float
    stop_s: float                # where the rear axle stands when the car waits at the red light
    lane_xy: np.ndarray          # (M, 2) middle of the painted lane, for checking a drive
    cones: np.ndarray            # (K, 2) cones standing on the floor
    loop: bool = True            # False: a practice lane; arc positions still wrap, so a drive has to end before the line does

    def index(self, s):
        return int(round((s % self.length) / DS)) % len(self.xy)

    def nearest(self, x, y, around=None, window=3.0):
        """(arc position, signed distance to the left of the line) of the route point nearest to (x, y).
        `around` = last known arc position: only +-window metres around it are searched."""
        n = len(self.xy)
        if around is None:
            ids = np.arange(n)
        else:
            c = self.index(around)
            k = int(window / DS)
            ids = np.arange(c - k, c + k + 1) % n
        d = self.xy[ids] - (x, y)
        i = ids[int(np.argmin(d[:, 0] ** 2 + d[:, 1] ** 2))]
        dx, dy = x - self.xy[i, 0], y - self.xy[i, 1]
        h = self.heading[i]
        return i * DS, -math.sin(h) * dx + math.cos(h) * dy

    def ahead(self, s, distance):
        """Route point `distance` metres after arc position s."""
        return self.xy[self.index(s + distance)]

    def gap(self, s_from, s_to):
        """Distance along the loop from s_from forward to s_to."""
        return (s_to - s_from) % self.length

    def brakes_for_end(self):
        """Arc position from which the teacher slows down only because a practice lane's line ends (a loop: never, inf).
        Nothing the car sees tells of that end, so a drive for the data ends before it and no sample is made after it."""
        if self.loop:
            return math.inf
        i = len(self.speed) - 1
        while i > 0 and (self.speed[i] <= 0.0 or self.speed[i - 1] > self.speed[i]):
            i -= 1
        return i * DS - SPEED_AHEAD


def _smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _through_knots(u, knots):
    """Smooth curve through (u, value) knots, flat at each knot; u and the knots ascend."""
    ku = np.array([k[0] for k in knots])
    kv = np.array([k[1] for k in knots])
    out = np.zeros_like(u)
    for a in range(len(knots) - 1):
        inside = (u >= ku[a]) & (u <= ku[a + 1])
        part = (u[inside] - ku[a]) / max(ku[a + 1] - ku[a], 1e-9)
        out[inside] = kv[a] + (kv[a + 1] - kv[a]) * _smoothstep(part)
    return out


def _stations(along, left):
    """Cones standing side by side (same place along the lane) belong together: [(place along, [places to the left])],
    in the order the car meets them. Staggered cones are the stations whose cones all stand on one side."""
    groups = {}
    for a, b in zip(along, left):
        groups.setdefault(round(float(a), 1), []).append((float(a), float(b)))
    return sorted((float(np.mean([p[0] for p in g])), [p[1] for p in g]) for g in groups.values())


def _between_staggered(u, stations, keep, st, car):
    """Where the line runs between staggered cones: (metres to the left of the lane middle at each place u along the
    lane, which of the places belong to the cones' stretch). u ascends in the direction of travel; stations as from
    _stations(). Every cone is passed on its open side, the side of the body `keep` away from its square."""
    beside = st.cone_radius + car.half_width + keep
    lead = st.slalom_lead                                 # the rear axle is furthest from a cone this far before it
    knots = [(stations[0][0] - lead - st.blend, 0.0)]
    knots += [(a - lead, min(lefts) - beside if np.mean(lefts) > 0.0 else max(lefts) + beside) for a, lefts in stations]
    knots += [(stations[-1][0] - lead + st.blend, 0.0)]
    return _through_knots(u, knots), (u >= knots[0][0]) & (u <= knots[-1][0])


def _box(values, width_m, step):
    n = max(1, int(round(width_m / step)) | 1)
    pad = np.pad(values, n // 2, mode='edge')
    return np.convolve(pad, np.ones(n) / n, 'valid')


def _through_corridor(u, rows, st):
    """Where the line runs through a corridor of cones: (metres to the left of the lane middle at each place u along
    the lane, which of the places belong to the corridor's stretch). u ascends in the direction of travel; rows = the
    stations of _stations() with cones on both sides. The line is the middle between the two sides, its kinks rounded."""
    knots = [(rows[0][0] - st.blend, 0.0)] + [(a, 0.5 * (max(lefts) + min(lefts))) for a, lefts in rows] + [(rows[-1][0] + st.blend, 0.0)]
    ku, kv = np.array([k[0] for k in knots]), np.array([k[1] for k in knots])
    middle = _box(_box(np.interp(u, ku, kv), st.corridor_smooth, DS), st.corridor_smooth, DS)
    return middle, (u >= ku[0] - st.corridor_smooth) & (u <= ku[-1] + st.corridor_smooth)


def load_map(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _cones(sim_map):
    """(K, 2) cones standing on the floor. The map lists as cones what is drawn below an object named "...cone...";
    cones put elsewhere in the scene (2026-11-29: a corridor of 38 below "Obstacle1 (1)") are only among its colliders:
    small ones that are no boxes and stop nothing (in the maps until then these were exactly the listed cones)."""
    small = lambda c: c['y'] > -1.0 and max(c.get('size_x', 0.0), c.get('size_z', 0.0)) < CONE_MAX_SIDE   # copies below the floor are ignored
    cones = [(c['x'], c['z']) for c in sim_map['cones'] if small(c)]
    for c in sim_map.get('colliders', []):
        if small(c) and c.get('trigger') and not c.get('box') and all(math.hypot(c['x'] - x, c['z'] - z) > 0.05 for x, z in cones):
            cones.append((c['x'], c['z']))
    return np.array(cones).reshape(-1, 2)


def build(sim_map, settings=None, car=None):
    st, car = settings or RouteSettings(), car or CarShape()
    curves = np.array([(t['x'], t['z']) for t in sim_map['tiles'] if t['name'].lower().startswith('curve')])
    if len(curves) != 4:
        raise ValueError(f'expected 4 curve tiles, the map has {len(curves)}')
    xl, xr, yb, yt = curves[:, 0].min(), curves[:, 0].max(), curves[:, 1].min(), curves[:, 1].max()
    tile = float(np.median([t['size_x'] for t in sim_map['tiles']]))
    cones = _cones(sim_map)
    if 'rear_axle_x' in sim_map:
        sx, sy = sim_map['rear_axle_x'], sim_map['rear_axle_z']
        if math.hypot(max(xl - sx, 0.0, sx - xr), max(yb - sy, 0.0, sy - yt)) > OFF_TRACK:
            return _practice_lane(sim_map, cones, st, car)

    # ---- sideways offset of the line on the top row, as a function of X (travel is in -X)
    xs = np.arange(xr - st.turn_radius, xl + st.turn_radius, -DS)
    swing, corridor = np.zeros_like(xs), np.zeros_like(xs)
    cone_zone, corridor_zone = np.zeros(len(xs), bool), np.zeros(len(xs), bool)
    on_top = cones[np.abs(cones[:, 1] - yt) < 2.0 * tile] if len(cones) else cones
    # along the top row: travel is in -X and "left" is -Y
    stations = _stations(-on_top[:, 0], -(on_top[:, 1] - yt)) if len(on_top) else []
    slalom = [(a, lefts) for a, lefts in stations if max(lefts) - min(lefts) < 0.5]
    rows = [(a, lefts) for a, lefts in stations if max(lefts) - min(lefts) >= 0.5]
    if slalom:
        left, cone_zone = _between_staggered(-xs, slalom, st.slalom_keep, st, car)
        swing = -left
    if rows:
        left, corridor_zone = _through_corridor(-xs, rows, st)
        corridor = -left
    top_row = np.column_stack([xs, yt + swing + corridor])

    # ---- the loop: straights and corner arcs
    r = st.turn_radius

    def arc(cx, cy, a0, a1):
        a = np.arange(a0, a1, DS / r)
        return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])

    def line(p, q):
        n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / DS))
        return np.column_stack([np.linspace(p[0], q[0], n, endpoint=False), np.linspace(p[1], q[1], n, endpoint=False)])

    half = math.pi / 2
    pieces = [(line((xl + r, yb), (xr - r, yb)), LANE), (arc(xr - r, yb + r, -half, 0.0), SHARP_TURN),
              (line((xr, yb + r), (xr, yt - r)), SHARP_TURN), (arc(xr - r, yt - r, 0.0, half), SHARP_TURN),
              (top_row, LANE), (arc(xl + r, yt - r, half, math.pi), TUNNEL),
              (line((xl, yt - r), (xl, yb + r)), TUNNEL), (arc(xl + r, yb + r, math.pi, 3 * half), TUNNEL)]
    raw = np.vstack([p for p, _ in pieces])
    raw_zone = np.concatenate([np.full(len(p), z) for p, z in pieces])
    start = sum(len(p) for p, _ in pieces[:4])
    raw_zone[start:start + len(xs)][cone_zone] = CONES
    raw_zone[start:start + len(xs)][corridor_zone] = CORRIDOR
    raw_zone[start:start + len(xs)][xs < xl + 1.5 * tile] = TUNNEL
    raw_zone[:len(pieces[0][0])][pieces[0][0][:, 0] < xl + 1.5 * tile] = TUNNEL

    xy, heading, curvature, speed, zone = _evenly(raw, raw_zone, True, st)

    # ---- the painted lane (for checks) and where to wait at red
    r0 = tile / 2
    lane_pieces = [line((xl + r0, yb), (xr - r0, yb)), np.column_stack([xr - r0 + r0 * np.cos(np.arange(-half, 0, 0.02)), yb + r0 + r0 * np.sin(np.arange(-half, 0, 0.02))]),
                   line((xr, yb + r0), (xr, yt - r0)), np.column_stack([xr - r0 + r0 * np.cos(np.arange(0, half, 0.02)), yt - r0 + r0 * np.sin(np.arange(0, half, 0.02))]),
                   line((xr - r0, yt), (xl + r0, yt)), np.column_stack([xl + r0 + r0 * np.cos(np.arange(half, math.pi, 0.02)), yt - r0 + r0 * np.sin(np.arange(half, math.pi, 0.02))]),
                   line((xl, yt - r0), (xl, yb + r0)), np.column_stack([xl + r0 + r0 * np.cos(np.arange(math.pi, 3 * half, 0.02)), yb + r0 + r0 * np.sin(np.arange(math.pi, 3 * half, 0.02))])]
    stop_tiles = [t for t in sim_map['tiles'] if t['name'].lower().startswith('stop')]
    route = Route(xy=xy, heading=heading, curvature=curvature, speed=speed, zone=zone, length=len(xy) * DS, stop_s=-1.0,
                  lane_xy=np.vstack(lane_pieces), cones=cones)
    if stop_tiles:
        line_x = stop_tiles[0]['x'] + st.stop_line_offset
        route.stop_s, _ = route.nearest(line_x - st.stop_gap - car.front, stop_tiles[0]['z'])
    return route


def _evenly(raw, raw_zone, loop, st):
    """The line with the same spacing everywhere, and per point: heading, curvature, speed limit, zone."""
    closed = np.vstack([raw, raw[:1]]) if loop else raw
    seg = np.hypot(*np.diff(closed, axis=0).T)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    n = int(float(along[-1]) / DS)
    s = np.arange(n) * DS
    xy = np.column_stack([np.interp(s, along, closed[:, 0]), np.interp(s, along, closed[:, 1])])
    zone = raw_zone[np.clip(np.searchsorted(along, s, side='right') - 1, 0, len(raw_zone) - 1)]
    k = np.arange(n)                                     # three points ahead and behind; a line that is no loop ends straight
    ahead, behind = ((k + 3) % n, (k - 3) % n) if loop else (np.minimum(k + 3, n - 1), np.maximum(k - 3, 0))
    step = xy[ahead] - xy[behind]
    heading = np.arctan2(step[:, 1], step[:, 0])
    turn = np.angle(np.exp(1j * (heading[ahead] - heading[behind])))
    curvature = _box(np.concatenate([turn[-10:], turn, turn[:10]]) / (6 * DS), 0.2, DS)[10:-10]

    speed = np.minimum(st.cruise, np.sqrt(st.lateral_accel / np.maximum(np.abs(curvature), 1e-3)))
    speed[zone == SHARP_TURN] = np.minimum(speed[zone == SHARP_TURN], st.turn_speed)
    speed[(zone == CONES) | (zone == CORRIDOR)] = np.minimum(speed[(zone == CONES) | (zone == CORRIDOR)], st.cone_speed)
    speed[zone == TUNNEL] = np.minimum(speed[zone == TUNNEL], st.tunnel_speed)
    if not loop:
        speed[-int(1.0 / DS):] = 0.0                     # the line ends here: stand still on its last metre
    for _ in range(2):                                   # come down early enough before a slower stretch (a loop is closed)
        for i in range(n - 1, -1, -1):
            speed[i] = min(speed[i], math.sqrt(speed[(i + 1) % n] ** 2 + 2 * st.brake * DS))
    return xy, heading, curvature, speed, zone


def _practice_lane(sim_map, cones, st, car):
    """The line of a practice lane (see the top of the file): straight from where the car stands at Play, between the
    staggered cones and through the corridors of cones ahead of it."""
    start = np.array([sim_map['rear_axle_x'], sim_map['rear_axle_z']])
    h = math.atan2(sim_map['car_fz'], sim_map['car_fx'])
    forward, to_left = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
    along, left = (cones - start) @ forward, (cones - start) @ to_left
    ahead = (along > 0.0) & (np.abs(left) < LANE_REACH)
    stations = _stations(along[ahead], left[ahead])
    slalom = [(a, lefts) for a, lefts in stations if max(lefts) - min(lefts) < 0.5 and max(np.abs(lefts)) < st.lane_width]
    rows = [(a, lefts) for a, lefts in stations if max(lefts) - min(lefts) >= 0.5]
    if not slalom and not rows:
        raise ValueError('the car stands away from the track and there are no cones on the lane ahead of it')
    u = np.arange(-LANE_BEHIND, max(a for a, _ in slalom + rows) + LANE_AFTER, DS)
    swing, raw_zone = np.zeros_like(u), np.full(len(u), LANE)
    if slalom:
        left, where = _between_staggered(u, slalom, st.lane_slalom_keep, st, car)
        swing, raw_zone[where] = swing + left, CONES
    if rows:
        left, where = _through_corridor(u, rows, st)
        swing, raw_zone[where] = swing + left, CORRIDOR
    middle = start + np.outer(u, forward)
    xy, heading, curvature, speed, zone = _evenly(middle + np.outer(swing, to_left), raw_zone, False, st)
    return Route(xy=xy, heading=heading, curvature=curvature, speed=speed, zone=zone, length=len(xy) * DS, stop_s=-1.0,
                 lane_xy=middle, cones=cones, loop=False)
