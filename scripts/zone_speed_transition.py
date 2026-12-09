"""Change a run that is in stage 2 to a stage file with speed targets by zone (rlpd_core/zones.py).

    python scripts/zone_speed_transition.py --run-dir runs/<run> --offline buffers/<buffer>
                                            --stage config/rlpd_stage3_zone_speed.yaml [--dry-run]

The reward weights stay; in zones with a target the progress term becomes progress * (target - |v - target|).
For a stored transition that is a change of   -2 * progress * max(0, v_progress - target)   and nothing below the
target. What it does (--dry-run stops before the first write and prints the numbers):

 1. Computes that change for every row.
      offline  exactly, from the drive logs the buffer was built from: the zone is the one the teacher noted with
               the sample its action led to, v_progress as build_offline_buffer.py computes it. The stored reward
               of every row must come out of the recomputation without targets, or nothing is written.
      online   rows with the pose terms logged (online/track_state.npy): exactly; their stored reward must come
               out of those terms as well (a crash -15 and a stall -5 apart). Rows from before that log (stage 1):
               v_progress estimated as in the change to stage 2, the place along the lap by adding up the speed
               from the scene's start; how far that is off is measured on later rows and written down.
 2. Copies, never overwritten once they exist: <run>/backup_stage2/ (reward columns and markers of both buffers,
    settings.json, stage2_state.json, progress.json) and the weights at the change, as the stage file names them
    (stage2_transition.resume_ckpt_path) plus the deploy actor beside them.
 3. Adds the change to both reward columns in place, notes the targets in the buffers' reward_relabel.json, the
    stage in settings.json and stage2_state.json (the stage begins at the present step: critic warm-up first).
    Training then goes on with: train_rlpd.py ... --resume --stage2 <the stage file>

To undo: copy backup_stage2/*_reward.npy back over reward.npy of each buffer, the two *_reward_relabel.json back
over reward_relabel.json, settings.json and stage2_state.json back.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))
import build_offline_buffer as builder                                                    # noqa: E402
from stage2_transition import keep, spread, write_json                                   # noqa: E402
from rlpd_core import stage2 as staging                                                   # noqa: E402
from rlpd_core.focus import added_centerlines                                                   # noqa: E402
from rlpd_core.observations import ActionScale                                            # noqa: E402
from rlpd_core.replay import ReplayBuffer, TrackLog                                       # noqa: E402
from rlpd_core.rewards import Centerline, bundled_track, compute_reward, file_sha256     # noqa: E402
from rlpd_core.zones import ZONE_NAMES, SpeedTargets, target_of_zone_id                   # noqa: E402

BACKUP = "backup_stage2"
STARTS = "drive_starts.jsonl"


def offline_rows(offline_dir, data_root, weights, targets):
    """Per row of the offline buffer, in its order: the reward without and with the targets, v_progress, the
    zone number of the pose the action led to, and the action."""
    contract = json.loads((offline_dir / "contract.json").read_text(encoding="utf-8"))
    listing = json.loads((offline_dir / "episodes.json").read_text(encoding="utf-8"))
    added = json.loads((offline_dir / "added.json").read_text(encoding="utf-8")) if (offline_dir / "added.json").is_file() else {}
    scale = ActionScale(**contract["action_bounds"])
    routes = {}
    r_old, r_new, v, zones, actions_all = [], [], [], [], []
    for relative in listing["episodes"]:
        folder = data_root / relative
        name = folder.parent.name
        if name not in routes:
            path = PROJECT / added_centerlines(added)[name] if name in added.get("sources", []) else bundled_track(name)
            if file_sha256(path) != contract["centerlines"][name]:
                raise ValueError(f"The centerline of {name} is not the one the buffer was built with")
            routes[name] = Centerline.from_csv(path)
        with np.load(folder / "samples.npz", allow_pickle=False) as samples:
            if "zone" not in samples:
                raise ValueError(f"{folder}: the samples have no zone")
            states = builder.track_states(samples, routes[name])
            eligible, terminal, cutoff = builder.layout(folder, samples, contract["exclude_red_light_stops"],
                                                        listing["max_gap_seconds"], states, contract["offtrack_m"])
            n = len(eligible)
            if builder._flags(samples, "terminated", n).any():
                raise ValueError(f"{folder}: transitions marked as terminated in the log are not handled here")
            steering = "sent_steering" if "sent_steering" in samples else "steering"
            actions = scale.normalize(np.column_stack((builder._column(samples, steering, n),
                                                       builder._column(samples, "speed", n))))
            zone = np.asarray(samples["zone"])
        previous = np.zeros(2, np.float32)
        for i in np.flatnonzero(eligible):
            successor = i if cutoff[i] else i + 1
            outcome = dict(states[successor], crash=terminal[i])
            r_old.append(compute_reward(outcome, actions[i], previous, weights))
            r_new.append(compute_reward(dict(outcome, v_target=target_of_zone_id(targets, zone[successor])),
                                        actions[i], previous, weights))
            v.append(outcome["v_progress"])
            zones.append(int(zone[successor]))
            actions_all.append(actions[i])
            previous = np.zeros(2, np.float32) if terminal[i] or cutoff[i] else actions[i]
    return (np.asarray(r_old, np.float64), np.asarray(r_new, np.float64), np.asarray(v, np.float64),
            np.asarray(zones), np.asarray(actions_all))


def places_from_speed(v_after, drive_start, start_s, length):
    """Lap position after every row, by adding up the speed after the action from where its drive began.
    drive_start: bool per row, True on the first row of a drive (a hard reset before it)."""
    out = np.empty(len(v_after), np.float64)
    position = start_s
    for i, (speed, first) in enumerate(zip(v_after, drive_start)):
        if first:
            position = start_s
        position += speed * staging.STEP_SECONDS
        out[i] = position % length
    return out


def stage1_drive_starts(terminated, truncated, episode, size, resumed_at, episode_steps):
    """First rows of the drives, for rows written before the trainer noted them. A new drive (a hard reset)
    begins after a failure, after a step limit (a truncation after about episode_steps rows of driving; a red
    light cuts earlier and the drive goes on from where the car stands), where the run was continued, and where
    the episode number changes without the row before being an end at all (an evaluation came in between)."""
    start = np.zeros(size, np.bool_)
    start[0] = True
    rows_in_drive = 0
    for i in range(size - 1):
        rows_in_drive += 1
        cut = episode[i + 1] != episode[i] and not terminated[i] and not truncated[i]
        if terminated[i] or cut or (truncated[i] and rows_in_drive >= 0.9 * episode_steps) or (i + 1) in resumed_at:
            start[i + 1] = True
            rows_in_drive = 0
    return start


def online_rows(run, weights, speed_targets, length, progress, settings):
    """Per row of the online buffer: the change of its reward, and what it was computed from."""
    online_dir = run / "online"
    buffer = ReplayBuffer.open(online_dir)
    size = len(buffer)
    if buffer.total > buffer.capacity or size != int(progress["online_rows"]):
        raise ValueError("the online replay is not as progress.json says (or it has wrapped)")
    column = lambda name: np.asarray(buffer.arrays[name][:size])
    reward = column("reward").astype(np.float64)
    terminated, truncated, episode = column("terminated").astype(bool), column("truncated").astype(bool), column("episode_id")
    steer = np.abs(column("action")[:, 0].astype(np.float64) - column("prev_action")[:, 0].astype(np.float64))
    track = np.asarray(np.load(online_dir / TrackLog.NAME, mmap_mode="r")[:size], np.float64)
    logged = np.isfinite(track).all(axis=1)
    first_logged = int(np.flatnonzero(logged)[0]) if logged.any() else size
    if not logged[first_logged:].all():
        raise ValueError("rows without pose terms after the first row that has them")
    d, h, v_log, s_log = track[:, 0], track[:, 1], track[:, 2], track[:, 3]

    # logged rows: the stored reward out of the logged terms (a crash -15 and a stall -5 apart)
    plain = (weights.progress * v_log - weights.lateral * d ** 2 - weights.heading * np.abs(h)
             - weights.steering_change * steer + weights.alive)
    residual = (reward - plain)[first_logged:]
    ended = terminated[first_logged:]
    stall_penalty = settings["stage2"]["stall_termination"]["penalty"]
    allowed = np.minimum(np.abs(residual[ended] + weights.crash), np.abs(residual[ended] + stall_penalty))
    worst = max(float(np.abs(residual[~ended]).max(initial=0.0)), float(allowed.max(initial=0.0)))

    # rows before the log: v_progress as in the change to stage 2, the place by adding up the speed
    v_est, floor, has_next = staging.estimate_v_progress(buffer, weights)
    starts = [json.loads(line) for line in (run / STARTS).read_text(encoding="utf-8").splitlines() if line.strip()]
    scene = [record["route_s"] for record in starts if record["spawn"] is None]
    if not scene:
        raise ValueError(f"{STARTS} has no drive from the scene's start: the start position is not known")
    start_s = float(np.median(scene))
    episode_steps = int(settings["arguments"]["episode_steps"])
    drive_start = stage1_drive_starts(terminated, truncated, episode, size, set(progress.get("resumed_at", [])), episode_steps)
    s_est = places_from_speed(v_est, drive_start, start_s, length)
    # the same estimate where the truth is known: logged rows of drives that began at the scene's start
    noted = {int(record["row"]): record for record in starts}
    first_noted = min(noted) if noted else size
    check = np.zeros(size, np.bool_)
    check[first_logged:first_noted] = True
    known_start = drive_start.copy()
    for row, record in noted.items():
        if row < size:
            known_start[row] = True
    in_scene_drive, current = np.zeros(size, np.bool_), True
    for i in range(first_noted, size):
        if i in noted:
            current = noted[i]["spawn"] is None
        in_scene_drive[i] = current
    check |= in_scene_drive
    s_check = places_from_speed(v_est, known_start, start_s, length)
    off = np.abs((s_check - s_log + length / 2) % length - length / 2)[check & logged]
    v_off = np.abs(v_est - v_log)[logged & has_next]

    v = np.where(logged, v_log, v_est)
    s = np.where(logged, s_log, s_est)
    target = speed_targets.array(np.mod(s, length))
    over = np.where(np.isnan(target), 0.0, np.clip(v - np.nan_to_num(target), 0.0, None))
    delta = -2.0 * weights.progress * over
    names = np.array(speed_targets.zones.names_at(np.mod(s, length)))
    return dict(size=size, delta=delta, logged=logged, first_logged=first_logged, worst=worst, names=names, v=v, over=over,
                place_error=spread(off) if len(off) else None, speed_error=spread(v_off) if len(v_off) else None,
                start_s=start_s, reward=reward, plain=plain, target=target, terminated=terminated)


def by_zone(names, over, delta, label):
    for name in sorted(set(names.tolist())):
        m = names == name
        print(f"  {label} {name:13s}: rows {int(m.sum()):6d}, above the target {int((over[m] > 0).sum()):6d}, "
              f"mean change of the reward {delta[m].mean():+.3f}")


def apply(folder, backup_reward, delta, targets, note):
    """Add `delta` to the reward column of a buffer directory unless its marker says it has these targets."""
    marker_file = folder / staging.RELABEL
    marker = json.loads(marker_file.read_text(encoding="utf-8"))
    before = np.load(backup_reward, allow_pickle=False)
    size = len(delta)
    wanted = (before[:size].astype(np.float64) + delta).astype(np.float32)
    done = marker.get("zone_speed") is not None
    if done and marker["zone_speed"] != targets:
        raise ValueError(f"{folder} already has other speed targets: {marker['zone_speed']}")
    if not done:
        buffer = ReplayBuffer.open(folder, writable=True)
        reward = buffer.arrays["reward"]
        if not np.array_equal(np.asarray(reward), before):
            raise ValueError(f"{folder}: the reward column is no longer the one that was backed up")
        reward[:size] = wanted
        reward.flush()
        del buffer, reward
        write_json(marker_file, dict(marker, zone_speed=targets, zone_speed_change=dict(
            rows=size, backup=str(backup_reward), time=time.strftime("%Y-%m-%d %H:%M:%S"), **note)))
    now = np.load(folder / "reward.npy", mmap_mode="r", allow_pickle=False)
    if not np.array_equal(np.asarray(now[:size]), wanted) or not np.array_equal(np.asarray(now[size:]), before[size:]):
        raise ValueError(f"{folder}: the reward column is not the backup plus the change")
    return "was done before, checked" if done else "changed"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--offline", type=Path, required=True)
    p.add_argument("--stage", type=Path, required=True, help="The stage file with zone_speed")
    p.add_argument("--centerline", type=Path, required=True, help="The centerline the run is trained with now")
    p.add_argument("--data-root", type=Path, default=PROJECT.parent, help="Where the Data--* folders of the offline buffer are")
    p.add_argument("--dry-run", action="store_true", help="Compute and print everything, write nothing")
    args = p.parse_args()
    run, offline_dir = args.run_dir.resolve(), args.offline.resolve()
    online_dir = run / "online"
    stage = staging.load_stage2(args.stage)
    if stage.targets is None:
        raise ValueError(f"{args.stage} has no zone_speed section")
    targets, weights = stage.targets, stage.reward
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    progress = json.loads((run / "progress.json").read_text(encoding="utf-8"))
    state = staging.read_state(run)
    if state is None:
        raise ValueError(f"{run} is not in stage 2")
    done = state["config"] == stage.as_dict()
    if not done and (state["config"]["reward"] != asdict(weights) or state["config"].get("zone_speed") is not None):
        raise ValueError("the run's present stage must have the same reward weights and no speed targets yet")
    steps = int(progress["env_step"]) if not done else int(state["stage1_env_step"])
    if (run / "STOP").exists():
        raise ValueError("a STOP file lies in the run folder: is the trainer still ending?")
    track = Centerline.from_csv(args.centerline)
    speed_targets = SpeedTargets.for_centerline(args.centerline, targets, track.length)
    print(f"run {run.name} at step {steps}; reward weights {asdict(weights)}; speed targets {targets}")

    marked = json.loads((offline_dir / staging.RELABEL).read_text(encoding="utf-8")).get("zone_speed") is not None
    backup = run / BACKUP
    r_old, r_new, v_off, zone_off, actions = offline_rows(offline_dir, args.data_root.resolve(), weights, targets)
    offline = ReplayBuffer.open(offline_dir)
    if len(r_old) != len(offline):
        raise ValueError(f"The drive logs give {len(r_old)} rows, the offline buffer has {len(offline)}")
    if not np.allclose(np.asarray(offline.arrays["action"][:len(offline)]), actions, atol=1e-6):
        raise ValueError("The actions of the drive logs are not those of the offline buffer")
    stored = (np.asarray(offline.arrays["reward"][:len(offline)], np.float64) if not marked else
              np.load(backup / "offline_reward.npy")[:len(offline)].astype(np.float64))
    mismatch = float(np.abs(stored - r_old).max())
    print(f"offline: {len(offline):,} rows; stored reward against the recomputation without targets: largest difference {mismatch:.2e}")
    if mismatch > 1e-5:
        raise ValueError("The offline rewards cannot be reproduced from the drive logs: nothing was changed")
    delta_off = r_new - r_old
    names_off = np.array([ZONE_NAMES.get(int(z), "?") for z in zone_off])
    over_off = np.array([0.0 if targets.get(n) is None else max(0.0, s - targets[n]) for n, s in zip(names_off, v_off)])
    by_zone(names_off, over_off, delta_off, "offline")
    print(f"offline: mean reward {stored.mean():+.3f} -> {(stored + delta_off).mean():+.3f}; "
          f"rows changed {int((delta_off != 0).sum()):,}; largest change {delta_off.min():+.2f}")
    del offline

    on = online_rows(run, weights, speed_targets, track.length, progress, settings) if not done else None
    if on is None:
        on_marker = json.loads((online_dir / staging.RELABEL).read_text(encoding="utf-8"))
        delta_on = None
    else:
        print(f"online: {on['size']:,} rows, pose terms logged from row {on['first_logged']:,}; stored reward of the logged rows "
              f"against those terms: largest difference {on['worst']:.2e}")
        if on["worst"] > 1e-4:
            raise ValueError("The online rewards of the logged rows cannot be reproduced: nothing was changed")
        early = ~on["logged"]
        print(f"  rows before the log: {int(early.sum()):,}. Their place along the lap is added up from the speed; tried on later "
              f"rows of drives from the scene's start (start {on['start_s']:.2f} m): off by mean {on['place_error']['mean']:.2f} m, "
              f"95 % below {on['place_error']['p95']:.2f} m; speed estimate off by mean {on['speed_error']['mean']:.3f} m/s")
        by_zone(on["names"][~early], on["over"][~early], on["delta"][~early], "online, logged")
        if early.any():
            by_zone(on["names"][early], on["over"][early], on["delta"][early], "online, early ")
        print(f"online: mean reward {on['reward'].mean():+.3f} -> {(on['reward'] + on['delta']).mean():+.3f}; "
              f"rows changed {int((on['delta'] != 0).sum()):,}; largest change {on['delta'].min():+.2f}")
        # the logged rows afterwards: stored + change = the reward the environment would give now
        tent = np.where(np.isnan(on["target"]), on["v"], np.nan_to_num(on["target"]) - np.abs(on["v"] - np.nan_to_num(on["target"])))
        again = on["plain"] + weights.progress * (tent - on["v"])
        gap = np.abs((on["reward"] + on["delta"]) - again)[on["logged"] & ~on["terminated"]]
        print(f"  logged rows: changed reward against rewards.py with the targets: largest difference {float(gap.max(initial=0.0)):.2e}")
        delta_on = on["delta"]
    if args.dry_run:
        print("dry run: nothing written")
        return

    checkpoint = run / stage.transition.resume_ckpt_path
    copies = {
        checkpoint: run / "training.pt",
        checkpoint.with_name(checkpoint.stem + "_deploy_actor.pt"): run / "deploy_actor.pt",
        backup / "offline_reward.npy": offline_dir / "reward.npy",
        backup / "offline_reward_relabel.json": offline_dir / staging.RELABEL,
        backup / "online_reward.npy": online_dir / "reward.npy",
        backup / "online_reward_relabel.json": online_dir / staging.RELABEL,
        backup / "settings.json": run / "settings.json",
        backup / "stage2_state.json": run / staging.STATE,
        backup / "progress.json": run / "progress.json",
    }
    if not done and not marked:
        for target, source in copies.items():
            print(f"  {keep(source, target)}: {target}")
    missing = [str(t) for t in copies if not t.is_file()]
    if missing:
        raise FileNotFoundError(f"Backups missing, nothing changed: {missing}")

    print("offline:", apply(offline_dir, backup / "offline_reward.npy", delta_off, targets,
                            dict(how="exact, recomputed from the drive logs (the teacher's zone of every sample)",
                                 rows_changed=int((delta_off != 0).sum()))))
    if delta_on is None:
        size = int(on_marker["zone_speed_change"]["rows"])
        now = np.load(online_dir / "reward.npy", mmap_mode="r")
        print("online: was done before" if on_marker.get("zone_speed") == targets and len(now) >= size else "online: ?")
    else:
        print("online:", apply(online_dir, backup / "online_reward.npy", delta_on, targets, dict(
            how="rows with logged pose terms exact; earlier rows: speed estimated as in the change to stage 2, the place "
                "along the lap added up from that speed",
            rows_changed=int((delta_on != 0).sum()), rows_estimated=int((~on["logged"]).sum()),
            place_error_m=on["place_error"], speed_error_mps=on["speed_error"])))

    if not done:
        history = [*state.get("history", []), dict(config=state["config"], began_at_step=state["stage1_env_step"],
                                                   ended_at_step=steps, warmup=state.get("warmup"))]
        state.update(config=stage.as_dict(), stage1_env_step=steps,
                     total_env_steps=steps + stage.transition.additional_env_steps, warmup_done=False,
                     passes_in_a_row=0, finished=None, history=history, changed=time.strftime("%Y-%m-%d %H:%M:%S"))
        state.pop("warmup", None)
        staging.write_state(run, state)
        settings["stage2"] = stage.as_dict()
        settings["zone_speed"] = dict(env_step=steps, targets=targets, stage_file=str(args.stage),
                                      centerline=str(args.centerline), time=time.strftime("%Y-%m-%d %H:%M:%S"))
        write_json(run / "settings.json", settings)
    print(f"done: continue with  train_rlpd.py ... --run-dir {args.run_dir} --resume --stage2 {args.stage}  "
          f"(critic warm-up first; to step {steps + stage.transition.additional_env_steps} unless --steps says otherwise)")


if __name__ == "__main__":
    main()
