"""Change a run to a stage file with other rules by zone (rlpd_core/zones.py): speed targets (zone_speed), path
weights (zone_path) and the charge for going too slowly (zone_slow). The reward weights themselves stay.

    python scripts/zone_rules_transition.py --run-dir runs/<run> --offline buffers/<buffer> --stage <stage file>
                                            --centerline config/tracks/<track>.csv [--dry-run]
                                            [--tracks-dir config/tracks]

From the rules the buffers have now (their reward_relabel.json: zone_speed, zone_path, zone_slow) to those of the
stage file, in either direction: adding rules, changing them, taking them away again. Per stored transition the
reward changes by

    progress * (paid_new - paid_old) - (lateral_new - lateral_old) * d_lat^2 - (heading_new - heading_old) * |heading error|
    - (slow_new - slow_old)               slow = weight * max(0, below - v_progress) in a zone with that rule
    - (stall_new - stall_old)             on the row a drive ended on by standing still: the zone's stall penalty

with paid = v_progress, or target - |v_progress - target| in a zone with a target, and the lateral / heading weights
those of the zone where it has its own. What it does (--dry-run stops before the first write and prints the numbers):

 1. Computes that change for every row.
      offline  exactly, from the drive logs the buffer was built from (the zone the teacher noted with the sample
               an action led to). The stored reward must come out of the recomputation with the present rules.
      online   rows with the pose terms logged (online/track_state.npy): exactly, and their stored reward must come
               out of those terms with the present rules (a crash -15 and a stall -5 apart). Rows from before that
               log: a change of the speed targets as in zone_speed_transition.py (speed and place estimated); a
               change of the path weights cannot be computed for them (their distance from the line was not kept)
               and is left out; how many such rows lie in a zone concerned is printed and noted.
 2. Copies, never overwritten once they exist: <run>/backup_rules_<step>/ (reward columns and markers of both
    buffers, settings.json, stage2_state.json, progress.json) and the weights at the change, as the stage file
    names them (stage2_transition.resume_ckpt_path) plus the deploy actor beside them.
 3. Adds the change to both reward columns in place, notes the rules in the buffers' reward_relabel.json, the stage
    in settings.json and stage2_state.json (the stage begins at the present step: critic warm-up first).
    Training then goes on with: train_rlpd.py ... --resume --stage2 <the stage file>

To go back: run this again with the stage file of before (rows added meanwhile are changed back exactly as well).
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
from zone_speed_transition import places_from_speed, stage1_drive_starts                 # noqa: E402
from rlpd_core import stage2 as staging                                                   # noqa: E402
from rlpd_core.focus import added_centerlines                                             # noqa: E402
from rlpd_core.observations import ActionScale                                            # noqa: E402
from rlpd_core.replay import ReplayBuffer, TrackLog                                       # noqa: E402
from rlpd_core.rewards import Centerline, bundled_track, compute_reward, file_sha256, proximity_bonus     # noqa: E402
from rlpd_core.zones import (ZONE_NAMES, TrackZones, path_of_zone_id, slow_of_zone_id, target_of_zone_id,   # noqa: E402
                             zones_file)

STARTS = "drive_starts.jsonl"


KEYS = ("zone_speed", "zone_path", "zone_slow")


def rules_of(folder):
    """(speed targets, path weights, rule for going slowly) the reward column of a buffer directory has now;
    None where it has none."""
    marker = json.loads((Path(folder) / staging.RELABEL).read_text(encoding="utf-8"))
    return tuple(marker.get(key) for key in KEYS)


def offline_rows(offline_dir, data_root, weights, present, wanted):
    """Per row of the offline buffer, in its order: the reward with the present and with the wanted rules, the
    zone number of the pose the action led to, and the action."""
    contract = json.loads((offline_dir / "contract.json").read_text(encoding="utf-8"))
    listing = json.loads((offline_dir / "episodes.json").read_text(encoding="utf-8"))
    added = json.loads((offline_dir / "added.json").read_text(encoding="utf-8")) if (offline_dir / "added.json").is_file() else {}
    scale = ActionScale(**contract["action_bounds"])
    lines = added_centerlines(added)
    routes = {}
    r_now, r_new, zones, actions_all = [], [], [], []
    for relative in listing["episodes"]:
        folder = data_root / relative
        name = folder.parent.name
        if name not in routes:
            path = PROJECT / lines[name] if name in lines else bundled_track(name)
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
            rewards = [compute_reward(dict(outcome, v_target=target_of_zone_id(targets, zone[successor]),
                                           path_weights=path_of_zone_id(path, zone[successor]),
                                           slow=slow_of_zone_id(slow, zone[successor])),
                                      actions[i], previous, weights) for targets, path, slow in (present, wanted)]
            r_now.append(rewards[0])
            r_new.append(rewards[1])
            zones.append(int(zone[successor]))
            actions_all.append(actions[i])
            previous = np.zeros(2, np.float32) if terminal[i] or cutoff[i] else actions[i]
    return np.asarray(r_now, np.float64), np.asarray(r_new, np.float64), np.asarray(zones), np.asarray(actions_all)


def by_names(names, rules, weights):
    """Per row, from its zone name and (targets, path, slow): target speed (NaN: none), lateral and heading weight."""
    targets, path = rules[0] or {}, rules[1] or {}
    target = np.array([targets.get(name, np.nan) for name in names], np.float64)
    lateral = np.array([path.get(name, {}).get("lateral", weights.lateral) for name in names], np.float64)
    heading = np.array([path.get(name, {}).get("heading", weights.heading) for name in names], np.float64)
    return target, lateral, heading


def slow_by_names(names, rules, v, stall_penalty):
    """Per row: what going too slowly costs there (weight * max(0, below - v), 0 without the rule), and the
    penalty a stall has in that zone (the stall rule's own without the rule)."""
    slow = rules[2] or {}
    below = np.array([slow.get(name, {}).get("below", 0.0) for name in names], np.float64)
    weight = np.array([slow.get(name, {}).get("weight", 0.0) for name in names], np.float64)
    penalty = np.array([slow.get(name, {}).get("stall_penalty", stall_penalty) for name in names], np.float64)
    return weight * np.clip(below - v, 0.0, None), penalty


def bonuses_by_zone(names, path_rules, d):
    bonus = np.zeros_like(d, dtype=np.float64)
    for zone, rule in (path_rules or {}).items():
        if "proximity_peak" in rule:
            mask = names == zone
            bonus[mask] = proximity_bonus(d[mask], rule)
    return bonus


def stall_rows(terminated, speed, episode, rule):
    """Rows a drive ended on by standing still: the stall rule counts `max_consecutive_steps` steps in a row below
    its speed; the speeds after the steps before the last one are the stored speeds of the rows up to it."""
    limit, threshold = int(rule["max_consecutive_steps"]), np.float32(rule["speed_threshold_mps"])
    out = np.zeros(len(terminated), np.bool_)
    for i in np.flatnonzero(terminated):
        first = i - (limit - 2)
        if first >= 0 and episode[first] == episode[i] and (speed[first:i + 1].astype(np.float32) < threshold).all():
            out[i] = True
    return out


def paid(v, target):
    """What the progress weight multiplies: v, or target - |v - target| where there is a target."""
    return np.where(np.isnan(target), v, np.nan_to_num(target) - np.abs(v - np.nan_to_num(target)))


def tracks_of_rows(starts, size):
    """Per online row: the name of the track its drive was judged by, or None. From the drive starts: each names the
    first row of its drive and, since 2026-12-03, its track (the scene's cones were moved that day, and a share of the
    drives has the zigzag's cones mirrored: rlpd_core/mirror.py)."""
    names = np.full(size, None, dtype=object)
    ordered = sorted(starts, key=lambda record: record["row"])
    for record, following in zip(ordered, ordered[1:] + [None]):
        if record.get("track"):
            names[record["row"]:size if following is None else following["row"]] = record["track"]
    return names


def online_rows(run, weights, zones, length, progress, settings, present, wanted, tracks_dir=None):
    """Per row of the online buffer: the change of its reward, and what it was computed from.
    zones, length: of the track of the drives that do not name theirs (--centerline). tracks_dir: where the tracks
    that drives name are kept (<name>.csv and <name>.zones.csv)."""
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

    # rows before the log: speed and place estimated (see zone_speed_transition.py)
    v_est, _, _ = staging.estimate_v_progress(buffer, weights)
    starts = [json.loads(line) for line in (run / STARTS).read_text(encoding="utf-8").splitlines() if line.strip()]
    scene = [record["route_s"] for record in starts if record["spawn"] is None]
    if not scene:
        raise ValueError(f"{STARTS} has no drive from the scene's start: the start position is not known")
    drive_start = stage1_drive_starts(terminated, truncated, episode, size, set(progress.get("resumed_at", [])),
                                      int(settings["arguments"]["episode_steps"]))
    s_est = places_from_speed(v_est, drive_start, float(np.median(scene)), length)

    v = np.where(logged, track[:, 2], v_est)
    d = np.where(logged, track[:, 0], 0.0)
    h = np.where(logged, track[:, 1], 0.0)
    place = np.where(logged, track[:, 3], s_est)
    names = np.array(zones.names_at(np.mod(place, length)), dtype=object)
    named = tracks_of_rows(starts, size)
    references = {}
    for record in starts:
        if record.get("track_file"):
            name = record["track"]
            candidate = Path(record["track_file"])
            if name in references and references[name] != candidate:
                raise ValueError(f"Conflicting centerline paths for {name}")
            references[name] = candidate
    by_track = {}
    for name in sorted({n for n in named.tolist() if n is not None}):
        if tracks_dir is None:
            raise ValueError(f"drives of the online replay name their track ({name}): give --tracks-dir")
        csv = Path(tracks_dir) / f"{name}.csv"
        if name in references and references[name].is_file():
            csv = references[name]
        own, own_length = TrackZones.from_csv(zones_file(csv)), Centerline.from_csv(csv).length
        if abs(own.end - own_length) > 0.1:
            raise ValueError(f"{zones_file(csv)} does not fit its centerline")
        rows = named == name
        names[rows] = own.names_at(np.mod(place[rows], own_length))
        by_track[name] = int(rows.sum())
    t_now, l_now, h_now = by_names(names, present, weights)
    t_new, l_new, h_new = by_names(names, wanted, weights)

    rule = settings["stage2"]["stall_termination"]
    slow_now, stall_now = slow_by_names(names, present, v, rule["penalty"])
    slow_new, stall_new = slow_by_names(names, wanted, v, rule["penalty"])
    # a stall can only be told on rows from stage 2 on (the rule did not exist before): those are the logged rows
    stalled = stall_rows(terminated, column("current_speed").reshape(size), episode, rule) & logged

    # logged rows: the stored reward out of the logged terms with the present rules
    bonus_now = bonuses_by_zone(names, present[1], d)
    bonus_new = bonuses_by_zone(names, wanted[1], d)
    again = (weights.progress * paid(v, t_now) - l_now * d ** 2 - h_now * np.abs(h) + bonus_now - weights.steering_change * steer
             + weights.alive - slow_now - np.where(stalled, stall_now, 0.0)
             - np.where(terminated & ~stalled, weights.crash, 0.0))
    worst = float(np.abs((reward - again)[first_logged:]).max(initial=0.0))

    speed_part = weights.progress * (paid(v, t_new) - paid(v, t_now))
    path_part = np.where(logged, -(l_new - l_now) * d ** 2 - (h_new - h_now) * np.abs(h) + bonus_new - bonus_now, 0.0)
    slow_part = -(slow_new - slow_now) - np.where(stalled, stall_new - stall_now, 0.0)
    left_out = (~logged) & ((l_new != l_now) | (h_new != h_now))
    for zone in set(present[1] or {}) | set(wanted[1] or {}):
        old_rule, new_rule = ((rules[1] or {}).get(zone,{}) for rules in (present,wanted))
        if any(old_rule.get(k)!=new_rule.get(k) for k in ("proximity_peak","proximity_radius_m")):
            left_out |= (~logged) & (names==zone)
    return dict(size=size, delta=speed_part + path_part + slow_part, speed_part=speed_part, path_part=path_part,
                slow_part=slow_part, logged=logged, first_logged=first_logged, worst=worst, names=names,
                left_out=int(left_out.sum()), reward=reward, d=d, h=h, stalled=stalled, by_track=by_track)


def by_zone(names, delta, label):
    for name in sorted(set(names.tolist())):
        m = names == name
        print(f"  {label} {name:13s}: rows {int(m.sum()):6d}, changed {int((delta[m] != 0).sum()):6d}, "
              f"mean change of the reward {delta[m].mean():+.3f}, largest {delta[m].min():+.2f} / {delta[m].max():+.2f}")


def apply(folder, backup_reward, delta, wanted, note):
    """Add `delta` to the reward column of a buffer directory unless its marker already has the wanted rules."""
    marker_file = folder / staging.RELABEL
    marker = json.loads(marker_file.read_text(encoding="utf-8"))
    before = np.load(backup_reward, allow_pickle=False)
    size = len(delta)
    target = (before[:size].astype(np.float64) + delta).astype(np.float32)
    done = tuple(marker.get(key) for key in KEYS) == tuple(wanted)
    if not done:
        buffer = ReplayBuffer.open(folder, writable=True)
        reward = buffer.arrays["reward"]
        if not np.array_equal(np.asarray(reward), before):
            raise ValueError(f"{folder}: the reward column is no longer the one that was backed up")
        reward[:size] = target
        reward.flush()
        del buffer, reward
        changed = {k: v for k, v in marker.items() if k not in KEYS}
        changed.update({k: v for k, v in zip(KEYS, wanted) if v is not None})
        changed["zone_rules_changes"] = [*marker.get("zone_rules_changes", []), dict(
            rows=size, backup=str(backup_reward), time=time.strftime("%Y-%m-%d %H:%M:%S"), **note)]
        write_json(marker_file, changed)
    now = np.load(folder / "reward.npy", mmap_mode="r", allow_pickle=False)
    if not np.array_equal(np.asarray(now[:size]), target) or not np.array_equal(np.asarray(now[size:]), before[size:]):
        raise ValueError(f"{folder}: the reward column is not the backup plus the change")
    return "was done before, checked" if done else "changed"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--offline", type=Path, required=True)
    p.add_argument("--stage", type=Path, required=True, help="The stage file to change to")
    p.add_argument("--centerline", type=Path, required=True,
                   help="The centerline of the online rows whose drives do not name their track (the drives before "
                        "2026-12-03: the track the run was trained with until then)")
    p.add_argument("--tracks-dir", type=Path, default=PROJECT / "config" / "tracks",
                   help="Where the tracks are kept that drives of the online replay name (drive_starts.jsonl `track`)")
    p.add_argument("--data-root", type=Path, default=PROJECT.parent, help="Where the Data--* folders of the offline buffer are")
    p.add_argument("--dry-run", action="store_true", help="Compute and print everything, write nothing")
    args = p.parse_args()
    run, offline_dir = args.run_dir.resolve(), args.offline.resolve()
    online_dir = run / "online"
    stage = staging.load_stage2(args.stage)
    weights, wanted = stage.reward, (stage.targets, stage.path, stage.slow)
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    progress = json.loads((run / "progress.json").read_text(encoding="utf-8"))
    state = staging.read_state(run)
    if state is None or state["config"]["reward"] != asdict(weights):
        raise ValueError(f"{run} must be in a stage with the same reward weights")
    if (run / "STOP").exists():
        raise ValueError("a STOP file lies in the run folder: is the trainer still ending?")
    present = rules_of(offline_dir)
    if rules_of(online_dir) != present:
        raise ValueError("the two buffers have different rules by zone now")
    if state["config"] == stage.as_dict() and present == wanted:
        print("the run is in this stage already and both buffers have its rules: nothing to do")
        return
    if present == wanted:
        raise ValueError("the buffers have these rules already but the run is in another stage: only the stage file differs "
                         "(warm-up, steps, evaluation): that is not what this script changes")
    steps = int(progress["env_step"])
    track = Centerline.from_csv(args.centerline)
    zones = TrackZones.from_csv(zones_file(args.centerline))
    if abs(zones.end - track.length) > 0.1:
        raise ValueError("the zones file does not fit the centerline")
    print(f"run {run.name} at step {steps}; reward weights {asdict(weights)}")
    print(f"  rules now:    speed targets {present[0]}, path weights {present[1]}, going slowly {present[2]}")
    print(f"  rules wanted: speed targets {wanted[0]}, path weights {wanted[1]}, going slowly {wanted[2]}")

    r_now, r_new, zone_off, actions = offline_rows(offline_dir, args.data_root.resolve(), weights, present, wanted)
    offline = ReplayBuffer.open(offline_dir)
    if len(r_now) != len(offline):
        raise ValueError(f"The drive logs give {len(r_now)} rows, the offline buffer has {len(offline)}")
    if not np.allclose(np.asarray(offline.arrays["action"][:len(offline)]), actions, atol=1e-6):
        raise ValueError("The actions of the drive logs are not those of the offline buffer")
    stored = np.asarray(offline.arrays["reward"][:len(offline)], np.float64)
    mismatch = float(np.abs(stored - r_now).max())
    print(f"offline: {len(offline):,} rows; stored reward against the recomputation with the present rules: largest difference {mismatch:.2e}")
    if mismatch > 1e-5:
        raise ValueError("The offline rewards cannot be reproduced from the drive logs: nothing was changed")
    delta_off = r_new - r_now
    by_zone(np.array([ZONE_NAMES.get(int(z), "?") for z in zone_off]), delta_off, "offline")
    print(f"offline: mean reward {stored.mean():+.3f} -> {(stored + delta_off).mean():+.3f}; rows changed {int((delta_off != 0).sum()):,}")
    del offline

    on = online_rows(run, weights, zones, track.length, progress, settings, present, wanted, args.tracks_dir)
    print(f"online: {on['size']:,} rows (of drives that name their track: {on['by_track'] or 'none'}), pose terms logged "
          f"from row {on['first_logged']:,}; stored reward of the logged rows "
          f"against those terms with the present rules: largest difference {on['worst']:.2e}")
    if on["worst"] > 1e-4:
        raise ValueError("The online rewards of the logged rows cannot be reproduced: nothing was changed")
    by_zone(on["names"][on["logged"]], on["delta"][on["logged"]], "online, logged")
    if (~on["logged"]).any():
        by_zone(on["names"][~on["logged"]], on["delta"][~on["logged"]], "online, early ")
        print(f"  rows before the log in a zone whose path weights change: {on['left_out']:,} (their rewards keep the path weights "
              "they have: the distance from the line was not kept for them)")
    print(f"  drives of the logged rows that ended by standing still: {int(on['stalled'].sum())}; by zone: "
          f"{dict(zip(*[x.tolist() for x in np.unique(on['names'][on['stalled']], return_counts=True)]))}")
    print(f"  parts of the change (mean per row): speed targets {on['speed_part'].mean():+.4f}, path {on['path_part'].mean():+.4f}, "
          f"going slowly and stalls {on['slow_part'].mean():+.4f}")
    print(f"online: mean reward {on['reward'].mean():+.3f} -> {(on['reward'] + on['delta']).mean():+.3f}; "
          f"rows changed {int((on['delta'] != 0).sum()):,}; largest change {on['delta'].min():+.2f} / {on['delta'].max():+.2f}")
    if args.dry_run:
        print("dry run: nothing written")
        return

    backup = run / f"backup_rules_{steps}"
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
    if checkpoint.exists():
        raise FileExistsError(f"{checkpoint} is there already: the stage file must name a checkpoint of its own")
    for target, source in copies.items():
        print(f"  {keep(source, target)}: {target}")

    print("offline:", apply(offline_dir, backup / "offline_reward.npy", delta_off, wanted,
                            dict(how="exact, recomputed from the drive logs (the teacher's zone of every sample)",
                                 rows_changed=int((delta_off != 0).sum()), rules_before=list(present), rules=list(wanted))))
    print("online:", apply(online_dir, backup / "online_reward.npy", on["delta"], wanted, dict(
        how="rows with logged pose terms exact; earlier rows: a change of speed targets from the estimated speed and place, "
            "a change of path weights left out",
        rows_changed=int((on["delta"] != 0).sum()), rows_before_the_log=int((~on["logged"]).sum()),
        rows_before_the_log_in_a_zone_with_other_path_weights=on["left_out"], rules_before=list(present), rules=list(wanted))))

    history = [*state.get("history", []), dict(config=state["config"], began_at_step=state["stage1_env_step"],
                                               ended_at_step=steps, warmup=state.get("warmup"))]
    state.update(config=stage.as_dict(), stage1_env_step=steps,
                 total_env_steps=steps + stage.transition.additional_env_steps, warmup_done=False,
                 passes_in_a_row=0, finished=None, history=history, changed=time.strftime("%Y-%m-%d %H:%M:%S"))
    state.pop("warmup", None)
    staging.write_state(run, state)
    settings["stage2"] = stage.as_dict()
    settings["zone_rules"] = [*settings.get("zone_rules", []), dict(
        env_step=steps, speed_targets=wanted[0], path_weights=wanted[1], going_slowly=wanted[2], stage_file=str(args.stage),
        centerline=str(args.centerline), time=time.strftime("%Y-%m-%d %H:%M:%S"))]
    write_json(run / "settings.json", settings)
    print(f"done: continue with  train_rlpd.py ... --run-dir {args.run_dir} --resume --stage2 {args.stage}  "
          f"(critic warm-up first; to step {steps + stage.transition.additional_env_steps} unless --steps says otherwise)")


if __name__ == "__main__":
    main()
