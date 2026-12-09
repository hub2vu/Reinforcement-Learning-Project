"""Left and right exchanged (2026-12-03): the map as a whole, and the zigzag's cones alone.

Two things, each for a share of the drives, drawn separately for every new drive (so four kinds of drive):

  map     The drive is driven in the simulator as it is, but the learner gets it mirrored: the camera picture and
          the picture from above flipped left-right, the LiDAR's directions in the opposite order, the yaw rate
          and the steering with the opposite sign. To the policy that is a track that turns the other way with
          everything on it on the other side; nothing of the scene changes. The reward is the same either way: it
          is made of the distance from the line squared, the size of the heading error, the speed along the line
          and the size of the steering change.
          The offline data gets the same: that share of the sequences drawn from it is mirrored when it is drawn
          (replay.mixed_batch). Everything of a row can be mirrored from the row itself except the BEV embedding
          (the embedding of the flipped picture from above); that one is computed once for every row by
          scripts/add_mirror_embeddings.py and kept beside the buffer's columns (EMBEDDINGS).
  cones   The staggered cones of the scene on the other side of the lane (rlpd_core/cones.py, RealCarCones.cs of
          the Unity project): right, left, right, left instead of left, right, left, right. The line through them
          is another one, so such a drive is judged by the centerline and the zones of that layout.

File (train_rlpd.py --mirror FILE):

    mirror:
      map: 0.5              # share of the new drives, and of the offline sequences, that are mirrored (0: none)
      cones:                # leave out for none
        probability: 0.5    # share of the new drives with the cones mirrored
        settings: D:/SIMULATION/AutoDRIVE/Assets/StreamingAssets/real_car.json
        centerline: config/tracks/<the scene with the cones mirrored>.csv       # its .zones.csv beside it
        cones_map: config/tracks/<...>.map.json     # optional: Unity's map of that layout (the checks' room to the cones)

Evaluations and checks go through the kinds of drive in turn (Worlds.setup), so each kind is looked at.
"""
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import yaml

EMBEDDINGS = "bev_emb_mirror.npy"
PRIV_SIGNS = np.array([-1.0, -1.0, 1.0], np.float32)
NAMES = {(False, False): "as it is", (False, True): "cones mirrored",
         (True, False): "map mirrored", (True, True): "map and cones mirrored"}


def mirror_sensors(obs):
    """What the car senses at one moment, left and right exchanged: fpv_img and bev_img [3, height, width], lidar,
    yaw_rate and priv_state. prev_action is not touched: mirror_steering is for actions."""
    out = dict(obs)
    for key in ("fpv_img", "bev_img", "lidar"):
        if key in obs:
            out[key] = np.ascontiguousarray(obs[key][..., ::-1])
    out["yaw_rate"] = -obs["yaw_rate"]
    if "priv_state" in obs and obs["priv_state"].shape[-1]:
        out["priv_state"] = obs["priv_state"] * PRIV_SIGNS[:obs["priv_state"].shape[-1]]
    return out


def mirror_steering(action):
    """[..., steering, speed] with the steering to the other side (normalised or in radians: the bounds are
    the same to both sides, UnityEnv checks that)."""
    out = np.array(action, copy=True)
    out[..., 0] = -out[..., 0]
    return out


def mirror_rows(rows, which, embeddings):
    """Stored sequences ({column: array [sequence, step, ...]}) with those marked in `which` mirrored, in place.
    embeddings: the mirrored bev_emb of exactly those sequences, [marked sequences, step, 128]."""
    which = np.asarray(which, np.bool_)
    if not which.any():
        return rows
    for key in ("fpv_img", "lidar"):
        rows[key][which] = rows[key][which][..., ::-1]
    rows["yaw_rate"][which] = -rows["yaw_rate"][which]
    for key in ("prev_action", "action"):
        rows[key][which, ..., 0] = -rows[key][which, ..., 0]
    if rows["priv_state"].shape[-1]:
        rows["priv_state"][which] = rows["priv_state"][which] * PRIV_SIGNS[:rows["priv_state"].shape[-1]]
    if embeddings.shape != rows["bev_emb"][which].shape:
        raise ValueError("the mirrored BEV embeddings do not fit the sequences they are for")
    rows["bev_emb"][which] = embeddings
    return rows


def open_embeddings(offline_dir, rows):
    """The mirrored BEV embeddings of an offline buffer (read only), checked against its number of rows."""
    path = Path(offline_dir) / EMBEDDINGS
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: the offline rows cannot be mirrored. Make it with "
                                "scripts/add_mirror_embeddings.py")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.ndim != 2 or array.shape[1] != 128 or len(array) < rows or array.dtype != np.float16:
        raise ValueError(f"{path}: expected {rows} rows of 128 float16 values, found {array.shape} {array.dtype}")
    return array


@dataclass(frozen=True)
class MirrorPlan:
    map: float = 0.0
    cones: dict | None = None


def _share(value, where, zero=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not (
            (0 <= value if zero else 0 < value) and value <= 1):
        raise ValueError(f"{where} must be a number in {'[' if zero else '('}0, 1]")
    return float(value)


def load_mirror(path):
    values = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("mirror")
    if not isinstance(values, dict) or set(values) - {"map", "cones"}:
        raise ValueError(f"{path}: the mirror section holds map and / or cones")
    share = _share(values.get("map", 0.0), f"{path}: map")
    cones = values.get("cones")
    if cones is not None:
        if not isinstance(cones, dict) or not {"probability", "settings", "centerline"} <= set(cones) or set(cones) - {
                "probability", "settings", "centerline", "cones_map"}:
            raise ValueError(f"{path}: cones needs probability, settings and centerline (and may have cones_map)")
        cones = dict(cones, probability=_share(cones["probability"], f"{path}: cones.probability", zero=False))
        for key in ("settings", "centerline", "cones_map"):
            if key in cones and not (isinstance(cones[key], str) and cones[key]):
                raise ValueError(f"{path}: cones.{key} must be a path")
    if not share and cones is None:
        raise ValueError(f"{path}: nothing is mirrored (map 0 and no cones)")
    return MirrorPlan(share, cones)


class Worlds:
    """Which world a drive is driven in: the map mirrored for the learner or not, the cones mirrored or not.

    env: the UnityEnv. tracks: {False: (centerline, speed targets), True: the same for the mirrored cones}; the
    entry True and `layouts` (cones.ConeLayouts) only when the plan mirrors cones.
    draw() says what the next training drive gets, use() puts it in place (it waits until the simulator shows
    the cone layout) and returns the options for env.reset(). `current` is what the last use() put in place.
    """

    def __init__(self, plan, env, tracks, layouts, seed):
        if (plan.cones is None) != (layouts is None) or (plan.cones is not None and True not in tracks):
            raise ValueError("mirrored cones need their layouts and their track, and only they")
        self.plan, self.env, self.tracks, self.layouts = plan, env, tracks, layouts
        self.rng = np.random.default_rng(seed)
        self.current = dict(mirror=False, cones=False)

    def draw(self):
        mirror = bool(self.plan.map) and bool(self.rng.random() < self.plan.map)
        cones = self.plan.cones is not None and bool(self.rng.random() < self.plan.cones["probability"])
        return dict(mirror=mirror, cones=cones)

    def use(self, mirror=False, cones=False):
        mirror, cones = bool(mirror), bool(cones)
        if cones and self.layouts is None:
            raise ValueError("this plan has no mirrored cones")
        if mirror and not self.plan.map:
            raise ValueError("this plan has no mirrored map")
        if self.layouts is not None:
            self.layouts.use(cones)
            self.env.use_track(*self.tracks[cones])
        self.current = dict(mirror=mirror, cones=cones)
        options=dict(mirror=mirror)
        if getattr(self.env,"layout_tracks",None):
            options["physical_cone_mirror"]=cones
        return options

    def combinations(self):
        """The kinds of drive of this plan, the scene as it is first."""
        return [dict(mirror=m, cones=c) for m in ((False, True) if self.plan.map else (False,))
                for c in ((False, True) if self.plan.cones is not None else (False,))]

    def setup(self, index):
        """For drive number `index` of an evaluation or a check: the kinds in turn. Puts it in place and returns
        dict(name, world, options for env.reset())."""
        kinds = self.combinations()
        world = kinds[index % len(kinds)]
        return dict(name=NAMES[world["mirror"], world["cones"]], world=world, options=self.use(**world))
