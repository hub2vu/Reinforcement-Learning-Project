"""Convert synchronized legacy BC episodes to RLPD replay, without running a learner."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from rlpd_core.bev import FrozenBEV
from rlpd_core.config import DEFAULT_CONFIG, load_config
from rlpd_core.observations import ActionScale, fpv_uint8, normalize_lidar
from rlpd_core.replay import ReplayBuffer
from rlpd_core.rewards import DEFAULT_WEIGHTS, Centerline, bundled_track, compute_reward, priv_state, replay_contract
from rlpd_core.zones import path_of_zone_id, slow_of_zone_id, target_of_zone_id


def discover(root, sources, split):
    directories = [root / name for name in sources] if sources else sorted(root.glob("Data--*"))
    episodes = []
    for source in directories:
        marker = source / "DO_NOT_USE.txt"
        if marker.is_file():
            if sources:
                raise ValueError(f"{source.name} is excluded by its data producer; see {marker}")
            print(f"Skipping {source.name} ({marker.name})")
            continue
        drives = sorted((p for p in source.glob("d*") if p.is_dir() and p.name[1:].isdigit()),
                        key=lambda p: int(p.name[1:]))
        if not drives:
            raise ValueError(f"{source}: no numbered episodes")
        # This matches the prior numeric per-source partition. The sole drive of
        # a one-episode source is available in train and all.
        cut = max(1, len(drives) * 4 // 5)
        selected = drives[:cut] if split == "train" else drives[cut:] if split == "val" else drives
        for folder in selected:
            if not (folder / "samples.npz").is_file():
                raise FileNotFoundError(folder / "samples.npz")
        episodes.extend(selected)
    if not episodes:
        raise ValueError("No episodes selected")
    return episodes


def _flags(samples, name, n):
    values = samples[name] if name in samples else np.zeros(n, np.bool_)
    if values.shape != (n,) or not np.isin(values, (0, 1)).all():
        raise ValueError(f"invalid per-frame flag {name}")
    return values.astype(np.bool_)


def track_states(samples, route):
    n = len(samples["t"])
    pose = [_column(samples, name, n) for name in ("true_x", "true_y", "true_yaw", "true_speed")]
    return [route.state(*row) for row in zip(*pose)]


def layout(folder, samples, exclude_red, max_gap, states, offtrack_m):
    time = samples["t"]
    if time.ndim != 1 or not len(time) or not np.isfinite(time).all():
        raise ValueError(f"{folder}: invalid timestamp vector")
    n = len(time)
    eligible = np.ones(n, np.bool_)
    if exclude_red and folder.parent.name.startswith("Data--TrafficSignal"):
        if "red_light" not in samples:
            raise ValueError(f"{folder}: missing TrafficSignal red_light field")
        eligible &= ~_flags(samples, "red_light", n)
    # A legacy contact/off-track event is observed at the resulting pose.
    # Extended logs may instead label an explicit transition t as terminated.
    # For the latter, require the terminal outcome so a reset pose never leaks.
    terminal = _flags(samples, "terminated", n)
    if terminal.any():
        for key in ("next_true_x", "next_true_y", "next_true_yaw", "next_true_speed"):
            if key not in samples:
                raise ValueError(f"{folder}: transition-aligned terminated requires {key}")
    failure = np.asarray([abs(s["d_lat"]) > offtrack_m for s in states])
    for event in ("collision", "cone_contact", "off_track", "crash"):
        failure |= _flags(samples, event, n)
    dt = np.diff(time)
    continuous = (dt > 0) & (dt <= max_gap)
    cutoff = _flags(samples, "truncated", n)
    if "episode_id" in samples:
        reset = samples["episode_id"]
        if reset.shape != (n,):
            raise ValueError(f"{folder}: misaligned episode_id")
        continuous &= reset[1:] == reset[:-1]
    terminal[:-1] |= failure[1:] & continuous & ~cutoff[:-1]
    eligible &= ~failure
    # Legacy files omit event channels and carry a producer-issued clean-run
    # report. New recordings with frame-resolved events can use those directly.
    event_columns = {"terminated", "crash", "collision", "cone_contact", "off_track"}
    if event_columns.isdisjoint(samples.files):
        with (folder / "meta.json").open(encoding="utf-8-sig") as stream:
            check = json.load(stream).get("check", {})
        if check.get("passed") is not True or check.get("collisions") != 0:
            raise ValueError(f"{folder}: require a verified clean drive or per-transition failures")
    # End input at gaps, red-light splits and the end of a recording, preserving
    # the last valid observation for its predecessor's bootstrap.
    cutoff[:-1] |= ~eligible[1:] | ~continuous
    cutoff[-1] = True
    cutoff &= ~terminal
    return eligible, terminal, cutoff


def _column(samples, name, n):
    col = samples[name]
    if col.shape != (n,) or not np.isfinite(col).all():
        raise ValueError(f"invalid or misaligned column {name}")
    return col


def yaw_rate_column(samples, n, max_gap):
    """Yaw rate per frame, rad/s, left turn positive (the sign of the steering command). No heading is stored.

    Logs that have it recorded (true_yaw_rate) are used as they are. Logs with the heading only get
    wrap(yaw[t] - yaw[t-1]) / dt; the first frame of a recording or after a gap takes the value of the next one.
    """
    if "true_yaw_rate" in samples:
        return _column(samples, "true_yaw_rate", n).astype(np.float32)
    yaw, time = _column(samples, "true_yaw", n), samples["t"]
    rate = np.zeros(n, np.float32)
    if n < 2:
        return rate
    dt = np.diff(time)
    known = (dt > 0) & (dt <= max_gap)
    step = np.remainder(np.diff(yaw) + np.pi, 2 * np.pi) - np.pi
    rate[1:][known] = (step[known] / dt[known]).astype(np.float32)
    first = np.r_[True, ~known]
    follows = np.r_[known, False]
    rate[first & follows] = rate[1:][(first & follows)[:-1]]
    return rate


def _image(archive, index):
    with archive.open(f"{index:06d}.jpg") as entry, Image.open(entry) as image:
        return image.convert("RGB")


def append_episode(buffer, folder, route, teacher, scale, exclude_red, max_gap, batch_size, episode_id, offtrack_m,
                   weights=DEFAULT_WEIGHTS, targets=None, path=None, slow=None):
    """weights: the reward weights the buffer is in (scripts/add_offline_drives.py adds to a relabelled buffer).
    targets: {zone name: m/s} when the buffer's rewards have speed targets by zone (rlpd_core/zones.py): the zone
    of each sample is the one the teacher noted with it (samples.npz `zone`)."""
    with (np.load(folder / "samples.npz", allow_pickle=False) as samples,
          ZipFile(folder / "frames.zip") as fpv, ZipFile(folder / "bev.zip") as bev):
        states = track_states(samples, route)
        eligible, terminal, cutoff = layout(folder, samples, exclude_red, max_gap, states, offtrack_m)
        n = len(eligible)
        measured = _column(samples, "measured_speed", n)
        turning = yaw_rate_column(samples, n, max_gap)
        explicit_terminal = _flags(samples, "terminated", n)
        outcomes = {}
        if explicit_terminal.any():
            next_pose = [samples[k] for k in ("next_true_x", "next_true_y", "next_true_yaw", "next_true_speed")]
            for i in np.flatnonzero(explicit_terminal):
                outcomes[i] = route.state(*(col[i] for col in next_pose), crash=True)
        # The transition follows the command actually sent, including pushes.
        steering = "sent_steering" if "sent_steering" in samples else "steering"
        actions = scale.normalize(np.column_stack((_column(samples, steering, n),
                                                    _column(samples, "speed", n))))
        if len(fpv.namelist()) != n or len(bev.namelist()) != n:
            raise ValueError(f"{folder}: camera archive frame counts differ from samples.npz")
        scan = samples["scan"]
        if scan.ndim != 2 or len(scan) != n:
            raise ValueError(f"{folder}: LiDAR row count differs from timestamps")
        lidar = normalize_lidar(scan)
        by_zone = targets is not None or path is not None or slow is not None
        if by_zone and "zone" not in samples:
            raise ValueError(f"{folder}: rules by zone need the zone of every sample (samples.npz `zone`)")
        zone = samples["zone"] if by_zone else None

        indices = np.flatnonzero(eligible)
        previous = np.zeros(2, np.float32)
        for start in range(0, len(indices), batch_size):
            ids = indices[start:start + batch_size]
            embeddings = teacher.encode([_image(bev, i) for i in ids])
            for i, embedding in zip(ids, embeddings):
                # A cutoff has no usable successor. It is excluded from all
                # training windows. Never compute reward using a reset frame.
                successor = i if cutoff[i] or i in outcomes else i + 1
                outcome = dict(outcomes.get(i, states[successor]), crash=terminal[i])
                if zone is not None:
                    outcome["v_target"] = target_of_zone_id(targets, zone[successor])
                    outcome["path_weights"] = path_of_zone_id(path, zone[successor])
                    outcome["slow"] = slow_of_zone_id(slow, zone[successor])
                buffer.append({
                    "fpv_img": fpv_uint8(_image(fpv, i)), "lidar": lidar[i],
                    "current_speed": measured[i:i + 1].astype(np.float32), "yaw_rate": turning[i:i + 1],
                    "prev_action": previous, "action": actions[i], "bev_emb": embedding,
                    "priv_state": priv_state(states[i], buffer.priv_dim),
                    "reward": compute_reward(outcome, actions[i], previous, weights),
                    "terminated": terminal[i], "truncated": cutoff[i], "episode_id": episode_id,
                })
                if terminal[i] or cutoff[i]:
                    previous = np.zeros(2, np.float32)
                    episode_id += 1
                else:
                    previous = actions[i]
    return episode_id


def build(args):
    cfg = load_config(args.config)
    if args.batch_size <= 0 or not np.isfinite(args.max_gap) or args.max_gap <= 0:
        raise ValueError("require positive batch size and maximum sample interval")
    episodes = discover(args.data_root, args.source, args.split)
    sources = sorted({folder.parent.name for folder in episodes})
    if args.centerline and len(sources) != 1:
        raise ValueError("--centerline requires selecting one --source")
    paths = {name: args.centerline or bundled_track(name) for name in sources}
    routes = {name: Centerline.from_csv(path) for name, path in paths.items()}
    exclude_red = cfg.exclude_red_light_stops if args.exclude_red_light_stops is None else args.exclude_red_light_stops
    scale = ActionScale(args.steer_min, args.steer_max, args.speed_min, args.speed_max)
    if not np.isfinite(args.offtrack_m) or args.offtrack_m <= 0:
        raise ValueError("--offtrack-m must be positive and finite")
    contract = replay_contract(args.bev_checkpoint, scale, paths, exclude_red, args.offtrack_m)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"choose a new offline buffer directory: {output}")
    nrows = 0
    for folder in episodes:
        with np.load(folder / "samples.npz", allow_pickle=False) as samples:
            states = track_states(samples, routes[folder.parent.name])
            eligible, _, _ = layout(folder, samples, exclude_red, args.max_gap, states, args.offtrack_m)
            nrows += int(eligible.sum())
    if not nrows:
        raise ValueError("no eligible frames after filtering")
    teacher = FrozenBEV(args.bev_checkpoint).to(args.device)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete, flushed set of columns. Temporary outputs belong
    # to this invocation, so a failed conversion can be retried at the same path.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".rlpd-build-") as tmp:
        stage = Path(tmp) / "replay"
        buffer = ReplayBuffer.create(stage, nrows, cfg.priv_dim)
        episode_id = 0
        try:
            for count, folder in enumerate(episodes, start=1):
                episode_id = append_episode(buffer, folder, routes[folder.parent.name], teacher,
                                            scale, exclude_red, args.max_gap, args.batch_size, episode_id, args.offtrack_m)
                print(f"[{count}/{len(episodes)}] {folder.parent.name}/{folder.name}: {len(buffer):,} cumulative rows", flush=True)
            if buffer.total != nrows:
                raise ValueError("episode contents changed during conversion")
            buffer.flush()
            (stage / "contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
            (stage / "episodes.json").write_text(json.dumps({
                "split": args.split, "episodes": [p.relative_to(args.data_root).as_posix() for p in episodes],
                "max_gap_seconds": args.max_gap, "total_rows": nrows,
            }, indent=2), encoding="utf-8")
        finally:
            buffer.arrays.clear()
        stage.rename(output)
    print(f"Saved {nrows:,} prior-data rows to {output}")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=PROJECT.parent)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--bev-checkpoint", type=Path, required=True)
    p.add_argument("--source", action="append", help="Select a Data--... directory (repeatable)")
    p.add_argument("--centerline", type=Path, help="Override the selected course with an ordered x,y CSV")
    p.add_argument("--split", choices=("train", "val", "all"), default="train")
    p.add_argument("--offtrack-m", type=float, default=.55)
    p.add_argument("--max-gap", type=float, default=.15, help="Split a run at larger time gaps (s)")
    p.add_argument("--exclude-red-light-stops", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--device", default="cpu", help="Device used only for frozen BEV inference")
    p.add_argument("--batch-size", type=int, default=16, help="BEV cache encoding batch size")
    scale = ActionScale()
    for name in ("steer_min", "steer_max", "speed_min", "speed_max"):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(scale, name))
    return p


if __name__ == "__main__":
    build(parser().parse_args())

