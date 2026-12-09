"""Demo focus: for a while, lean on the demonstrations of one section of the track.

For a section the policy does not get through by itself (2026-12-02: the cone zigzag), drives of the teacher through
that section are added to the offline buffer (scripts/add_offline_drives.py). While the focus is on,

  * a fixed share of the offline half of every batch is drawn from those drives (they are a few per cent of the
    buffer otherwise), and
  * the actor gets an imitation term on those rows only: bc_coef * mean((mean action - teacher's action)^2).
    Everywhere else the actor learns from the critic alone, as before. The critic is not changed.
  * every check_every steps the policy is driven without exploration from the spawn before the section
    (check_drives times, spread over the spawn's jitter). A drive passes when it reaches the spawn's pass_route_s.
    When stop_when_passed of them pass, the run saves and ends: the section is driven, the focus has done its work.

It is a way of running, not a part of the experiment's configuration: train_rlpd.py --demo-focus FILE turns it on
for that call (with --resume), leaving it out turns it off. File (YAML):

    demo_focus:
      source: Data--ConeZigzag_WideEntry   # the set that was added to the offline buffer (its added.json),
                                           # or a list of names when several sets were added in one call
      share: 0.25                          # of the offline half of a batch
      bc_coef: 2.0                         # weight of the imitation term
      check_every: 1000                    # env steps between the checks from the spawn (0: no checks)
      check_drives: 5
      stop_when_passed: 5                  # end the run when this many of a check pass (0: never)
      stop_after_checks: 1                 # ... in this many checks in a row (2026-12-02: one check was too early,
                                           #     1,000 steps after the focus was turned off none of five passed)
      stop_when_passed_below: 0            # end the run when fewer than this many pass (0: never)
      cones_map: <Unity project>/Logs/sim_map.json   # optional: the cones' places, for the room to them (below)

Getting through is not all: a drive can pass the cones by cutting nearly straight between them, which only works
while they stand far apart (user, 2026-12-03). So where the stage has zones (rlpd_core/zones.py) every check drive
is also measured in the zone "cones": how far the car was from the line (mean and largest), and with cones_map how
near its body came to a cone (the teacher: 2-4 cm from the line, 10 cm from the cones).

share 0 with bc_coef 0 leaves the learning as it is without the focus and only makes the checks: to see whether
the section is still driven after the focus was turned off (stop_when_passed_below ends the run when it is not).

look_tests (optional): every `every` steps, after the check, the same drives are made with other looks of the
simulator (rlpd_core/look.py: the colour of the road, the camera's exposure limits), e.g. a floor as bright as the
real mats. The policy is only looked at: nothing is learned from these drives, they do not count for the stop, and
the look the run is trained with is put back before training goes on.

      look_tests:
        settings: D:/SIMULATION/AutoDRIVE/Assets/StreamingAssets/real_car.json
        every: 2000
        drives: 3
        looks:
          - {name: grey 130, road_color: "133 130 128", road_grey: -1, exposure_limit_min_ev: -10, exposure_limit_max_ev: 9}
"""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from . import look as looking
from .spawn import pose_at

ADDED = "added.json"
KEYS = ("fpv_img", "lidar", "current_speed", "yaw_rate", "prev_action")


@dataclass(frozen=True)
class DemoFocus:
    source: str | list
    share: float
    bc_coef: float
    check_every: int = 1000
    check_drives: int = 5
    stop_when_passed: int = 5
    stop_when_passed_below: int = 0
    stop_after_checks: int = 1
    look_tests: dict | None = None
    cones_map: str | None = None


def load_focus(path):
    values = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("demo_focus")
    if not isinstance(values, dict):
        raise ValueError(f"{path}: no demo_focus section")
    try:
        focus = DemoFocus(**values)
    except TypeError as error:
        raise ValueError(f"{path}: {error}") from None
    numbers = (focus.share, focus.bc_coef, focus.check_every, focus.check_drives, focus.stop_when_passed,
               focus.stop_when_passed_below, focus.stop_after_checks)
    names = [focus.source] if isinstance(focus.source, str) else focus.source
    if not (isinstance(names, list) and names and all(isinstance(n, str) and n for n in names)) or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in numbers):
        raise ValueError(f"{path}: source must be a name or a list of names, and the other values finite numbers")
    if not (0 <= focus.share < 1 and focus.bc_coef >= 0 and focus.check_every >= 0 and focus.check_drives >= 1
            and 0 <= focus.stop_when_passed <= focus.check_drives
            and 0 <= focus.stop_when_passed_below <= focus.check_drives):
        raise ValueError(f"{path}: share must be in [0, 1), bc_coef and check_every 0 or more, "
                         "check_drives 1 or more and the stop numbers at most check_drives")
    if focus.stop_after_checks < 1:
        raise ValueError(f"{path}: stop_after_checks must be 1 or more")
    if focus.cones_map is not None and not isinstance(focus.cones_map, str):
        raise ValueError(f"{path}: cones_map must be the path of Unity's sim_map.json")
    if focus.look_tests is not None:
        if not focus.check_every:
            raise ValueError(f"{path}: look_tests are made at the checks: check_every must be above 0")
        looking.check_tests(focus.look_tests, f"{path}: look_tests")
    if focus.share == 0 and focus.bc_coef > 0:
        raise ValueError(f"{path}: the imitation term needs demonstration rows in the batch: share above 0")
    if focus.stop_when_passed and focus.stop_when_passed_below > focus.stop_when_passed:
        raise ValueError(f"{path}: stop_when_passed_below is above stop_when_passed")
    return focus


def added_centerlines(added):
    """{data set: its centerline CSV} for the sets an added.json names. A buffer that got sets in several calls
    (one layout of the scene per call) has "centerlines"; one from a single call has "centerline" for all of them."""
    if not added:
        return {}
    if "centerlines" in added:
        return dict(added["centerlines"])
    return {name: added["centerline"] for name in added.get("sources") or []}


def demo_rows(offline_dir, source):
    """(first row, row after the last) of the drives that were added to an offline buffer by add_offline_drives.py.
    `source` (a name or a list of names) must be exactly the sets that were added: the focus is on all of them."""
    path = Path(offline_dir) / ADDED
    if not path.is_file():
        raise ValueError(f"{offline_dir} has no {ADDED}: no drives were added to this buffer")
    added = json.loads(path.read_text(encoding="utf-8"))
    wanted = [source] if isinstance(source, str) else list(source)
    if sorted(added.get("sources") or []) != sorted(wanted):
        raise ValueError(f"{offline_dir}: the drives added to it are {added.get('sources')}, not {wanted}")
    return int(added["base_rows"]), int(added["base_rows"]) + int(added["added_rows"])


def sequences(focus, offline_half):
    """How many of the offline half's sequences come from the demonstrations: at least one, never all."""
    return int(min(max(round(focus.share * offline_half), 1), offline_half - 1))


def check_poses(spawn, centerline, count):
    """`count` start poses spread evenly over the spawn's place (route_s - jitter .. route_s + jitter)."""
    places = [spawn.route_s] if count == 1 or not spawn.jitter_m else np.linspace(
        spawn.route_s - spawn.jitter_m, spawn.route_s + spawn.jitter_m, count)
    poses = []
    for route_s in places:
        x, y, yaw = pose_at(centerline, float(route_s))
        poses.append(dict(name=spawn.name, route_s=float(route_s), x=x, y=y, yaw=yaw, pass_route_s=spawn.pass_route_s))
    return poses


CAR = dict(front=0.38, rear=0.05, half_width=0.14)
CONE_RADIUS = 0.075


def load_cones(path, largest=0.30):
    """Centres (x, Unity z) of the cones of Unity's map file (Logs/sim_map.json): its "cones" that are no larger
    than a cone (the list also holds lane pieces that stand among them)."""
    listed = json.loads(Path(path).read_text(encoding="utf-8"))["cones"]
    cones = np.array([[c["x"], c["z"]] for c in listed if max(c.get("size_x", 0.0), c.get("size_z", 0.0)) <= largest], np.float64)
    if not len(cones):
        raise ValueError(f"{path}: no cones")
    return cones


def pose_on_track(centerline, route_s, d_lat, heading_error):
    """(x, y, yaw) of the rear axle from what the environment reports about it: the place along the centerline,
    the distance to its left and the heading error."""
    i = min(int(np.searchsorted(centerline.distances, route_s, side="right")) - 1, len(centerline.starts) - 1)
    tx, ty = centerline.tangents[i]
    x, y = centerline.starts[i] + (route_s - centerline.distances[i]) * centerline.tangents[i] + d_lat * np.array((-ty, tx))
    return float(x), float(y), math.atan2(ty, tx) + heading_error


def room_to_cones(x, y, yaw, cones):
    """Metres between the car's body (a rectangle) and the nearest cone (a disc of CONE_RADIUS); below 0: they overlap."""
    dx, dy = cones[:, 0] - x, cones[:, 1] - y
    ahead = dx * math.cos(yaw) + dy * math.sin(yaw)
    left = -dx * math.sin(yaw) + dy * math.cos(yaw)
    beyond = np.hypot(np.maximum(np.maximum(-CAR["rear"] - ahead, ahead - CAR["front"]), 0.0),
                      np.maximum(np.abs(left) - CAR["half_width"], 0.0))
    return float(beyond.min() - CONE_RADIUS)


def spawn_check(policy, env, scale, poses, device, seed, watch=None, setup=None):
    """Deterministic drives (the mean action) from the given spawn poses: does the car get through the section?

    A drive ends when it reaches pass_route_s of its pose (passed), with a crash or a stall, or at the step limit.
    Nothing is written to a replay. The caller starts a new drive afterwards (the car is left where it ended).
    watch (optional): dict(zones=TrackZones, zone="cones", cones=array or None): the drive is also measured while
    it is in that zone (see the top of the file); the results get "in_zone" per drive and three numbers over all.
    setup(index) -> dict(name, options[, watch]): called before drive `index`; it puts that drive's kind of world in
    place (rlpd_core/mirror.py: the map mirrored or not, the cones mirrored or not) and gives the options for
    env.reset() and, where the cones stand differently, the watch of that layout. Each result then has its "kind"
    and the summary "by_kind".
    """
    results = []
    watch_all = watch
    for index, pose in enumerate(poses):
        goal = pose["pass_route_s"]
        if goal is None:
            raise ValueError("the spawn has no pass_route_s: nothing says where the section ends")
        made = setup(index) if setup is not None else None
        if made:
            watch = made.get("watch", watch_all)
        obs, _ = env.reset(seed=seed + index, options=dict(made["options"] if made else {}, spawn=pose))
        hidden, steps, speeds, far = None, 0, [], pose["route_s"]
        off_line, room, zone_speed = [], [], []
        while True:
            inputs = [torch.as_tensor(obs[k], device=device).unsqueeze(0) for k in KEYS]
            with torch.inference_mode():
                action, hidden = policy(*inputs, hidden=hidden, deterministic=True)
            after, _, terminated, truncated, info = env.step(scale.physical(action[0].clamp(-0.999, 0.999).cpu().numpy()))
            steps += 1
            speeds.append(float(after["current_speed"][0]))
            if watch is not None and watch["zones"].name_at(info["route_s"]) == watch["zone"]:
                off_line.append(abs(info["d_lat"]))
                zone_speed.append(info["v_progress"])
                if watch.get("cones") is not None:
                    room.append(room_to_cones(*pose_on_track(env.centerline, info["route_s"], info["d_lat"],
                                                             info["heading_error"]), watch["cones"]))
            # along the lap from the start pose (the lap may wrap between the spawn and its goal)
            ahead = (info["route_s"] - pose["route_s"]) % env.centerline.length if env.centerline.closed \
                else info["route_s"] - pose["route_s"]
            if ahead < env.centerline.length / 2:
                far = max(far, pose["route_s"] + ahead)
            if terminated:
                how = "stall" if info.get("stall") else "crash"
                break
            if far >= goal + ((env.centerline.length if goal < pose["route_s"] else 0.0)):
                how = "passed"
                break
            if truncated and (info["lap_complete"] or info["time_limit"]):
                how = "step limit"
                break
            if truncated:
                obs, _ = env.reset()
                hidden = None
                continue
            obs = after
        results.append(dict(drive=index + 1, start_route_s=round(pose["route_s"], 3), ended_by=how, steps=steps,
                            reached_route_s=round(float(far), 3), mean_speed=float(np.mean(speeds)),
                            d_lat=float(info["d_lat"])))
        if made:
            results[-1]["kind"] = made["name"]
        if off_line:
            results[-1]["in_zone"] = dict(
                zone=watch["zone"], steps=len(off_line), mean_off_line_m=float(np.mean(off_line)),
                max_off_line_m=float(np.max(off_line)), mean_speed=float(np.mean(zone_speed)),
                min_room_to_cones_m=float(np.min(room)) if room else None)
    ended = [r["ended_by"] for r in results]
    summary = dict(deterministic=True, from_spawn=poses[0]["name"], pass_route_s=poses[0]["pass_route_s"], drives=results,
                   passed=ended.count("passed"), crashes=ended.count("crash"), stalls=ended.count("stall"),
                   step_limits=ended.count("step limit"),
                   mean_reached_route_s=float(np.mean([r["reached_route_s"] for r in results])),
                   mean_speed=float(np.mean([r["mean_speed"] for r in results])))
    if setup is not None:
        kinds = {}
        for r in results:
            entry = kinds.setdefault(r["kind"], dict(drives=0, passed=0, crashes=0, stalls=0))
            entry["drives"] += 1
            for how, label in (("passed", "passed"), ("crash", "crashes"), ("stall", "stalls")):
                entry[label] += r["ended_by"] == how
            rooms = [x["in_zone"]["min_room_to_cones_m"] for x in results if x["kind"] == r["kind"] and "in_zone" in x
                     and x["in_zone"]["min_room_to_cones_m"] is not None]
            entry["min_room_to_cones_m"] = float(np.min(rooms)) if rooms else None
        summary["by_kind"] = kinds
    measured = [r["in_zone"] for r in results if "in_zone" in r]
    if measured:
        rooms = [m["min_room_to_cones_m"] for m in measured if m["min_room_to_cones_m"] is not None]
        summary["in_zone"] = dict(zone=measured[0]["zone"], drives=len(measured),
                                  mean_off_line_m=float(np.mean([m["mean_off_line_m"] for m in measured])),
                                  max_off_line_m=float(np.max([m["max_off_line_m"] for m in measured])),
                                  mean_speed=float(np.mean([m["mean_speed"] for m in measured])),
                                  min_room_to_cones_m=float(np.min(rooms)) if rooms else None)
    return summary


def describe(focus, demo):
    """demo: (first row, row after the last, sequences per batch) or None when no share is taken (share 0)."""
    return dict(asdict(focus), rows=None if demo is None else list(demo[:2]),
                sequences_per_batch=0 if demo is None else demo[2])
