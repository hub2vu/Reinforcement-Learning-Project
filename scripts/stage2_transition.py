"""Change a finished stage 1 run to the stage 2 reward, keeping its weights and both replay buffers.

    python scripts/stage2_transition.py --run-dir runs/<run> --offline buffers/prior_yawrate
                                        [--stage2 config/rlpd_stage2_speed.yaml] [--dry-run]

What it does, in this order (--dry-run stops before the first write and prints the numbers):

 1. Copies, never overwritten once they exist:
      <run>/checkpoints/stage1_<N>k.pt, stage1_<N>k_deploy_actor.pt     the stage 1 weights (N = its steps / 1000)
      <run>/backup_stage1/                                              reward columns of both buffers, the offline
                                                                        contract, settings.json, progress.json
 2. Relabels the reward of every valid row of both buffers in place (rlpd_core.stage2.relabel_buffer_rewards):
      reward += (new.progress - old.progress) * v_progress + (new.alive - old.alive)
    Rows, size and write position stay. A marker file (reward_relabel.json) beside the columns says what was done,
    so a second call does not add the difference again.
 3. Writes the new weights into the offline contract, the stage into settings.json, and stage2_state.json.
    Training then goes on with: train_rlpd.py ... --resume --stage2 <file>

Where v_progress comes from. The buffers do not store it (priv_dim 0).
  offline  recomputed from the drive logs the buffer was built from (Data--*/d*/samples.npz), by the code of
           build_offline_buffer.py. The stored reward of every row must come out of that recomputation with the
           old weights, or nothing is written. The new reward is then exact.
  online   the simulator's poses were not kept. Estimated from the measured speed of the next row
           (rlpd_core.stage2.estimate_v_progress); the error this leaves is printed and written to the marker.
           From this change on train_rlpd.py logs the pose terms of every new row (online/track_state.npy).

To undo: copy backup_stage1/*_reward.npy back over reward.npy of each buffer, offline_contract.json over the
offline contract.json, settings.json back, and delete the two reward_relabel.json and stage2_state.json.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))
import build_offline_buffer as builder                                                    # noqa: E402
from rlpd_core import stage2 as staging                                                   # noqa: E402
from rlpd_core.observations import ActionScale                                            # noqa: E402
from rlpd_core.replay import ReplayBuffer                                                 # noqa: E402
from rlpd_core.rewards import (Centerline, bundled_track, compute_reward, file_sha256,    # noqa: E402
                               reward_weights)


def offline_outcomes(offline_dir, data_root, old, new):
    """Per row of the offline buffer, in its order: v_progress and the reward in the old and the new weights."""
    contract = json.loads((offline_dir / "contract.json").read_text(encoding="utf-8"))
    listing = json.loads((offline_dir / "episodes.json").read_text(encoding="utf-8"))
    scale = ActionScale(**contract["action_bounds"])
    routes = {}
    v, r_old, r_new, actions_all = [], [], [], []
    for relative in listing["episodes"]:
        folder = data_root / relative
        name = folder.parent.name
        if name not in routes:
            path = bundled_track(name)
            if file_sha256(path) != contract["centerlines"][name]:
                raise ValueError(f"The centerline of {name} is not the one the buffer was built with")
            routes[name] = Centerline.from_csv(path)
        with np.load(folder / "samples.npz", allow_pickle=False) as samples:
            states = builder.track_states(samples, routes[name])
            eligible, terminal, cutoff = builder.layout(folder, samples, contract["exclude_red_light_stops"],
                                                        listing["max_gap_seconds"], states, contract["offtrack_m"])
            n = len(eligible)
            outcomes = {}
            if builder._flags(samples, "terminated", n).any():
                pose = [samples[k] for k in ("next_true_x", "next_true_y", "next_true_yaw", "next_true_speed")]
                for i in np.flatnonzero(builder._flags(samples, "terminated", n)):
                    outcomes[i] = routes[name].state(*(col[i] for col in pose), crash=True)
            steering = "sent_steering" if "sent_steering" in samples else "steering"
            actions = scale.normalize(np.column_stack((builder._column(samples, steering, n),
                                                       builder._column(samples, "speed", n))))
        previous = np.zeros(2, np.float32)
        for i in np.flatnonzero(eligible):
            successor = i if cutoff[i] or i in outcomes else i + 1
            outcome = dict(outcomes.get(i, states[successor]), crash=terminal[i])
            v.append(outcome["v_progress"])
            r_old.append(compute_reward(outcome, actions[i], previous, old))
            r_new.append(compute_reward(outcome, actions[i], previous, new))
            actions_all.append(actions[i])
            previous = np.zeros(2, np.float32) if terminal[i] or cutoff[i] else actions[i]
    return np.asarray(v, np.float64), np.asarray(r_old, np.float64), np.asarray(r_new, np.float64), np.asarray(actions_all)


def spread(values):
    values = np.abs(np.asarray(values, np.float64))
    return dict(mean=float(values.mean()), p95=float(np.percentile(values, 95)), p99=float(np.percentile(values, 99)),
                max=float(values.max()))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def keep(source, target):
    """A copy that is made once and then only checked: a second call never replaces what the first one saved."""
    if target.exists():
        return "kept"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".copying")
    shutil.copy2(source, tmp)
    if sha256(tmp) != sha256(source):
        tmp.unlink()
        raise OSError(f"The copy of {source} differs from it")
    tmp.replace(target)
    return "copied"


def write_json(path, payload):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def relabel(folder, backup, v, old, new, note):
    """Relabel one buffer directory unless its marker says it was done; either way check it against the backup."""
    marker = folder / staging.RELABEL
    before = np.load(backup, allow_pickle=False)
    buffer = ReplayBuffer.open(folder, writable=True)
    size, total, capacity = len(buffer), buffer.total, buffer.capacity
    wanted = (before[:size].astype(np.float64) + staging.reward_delta(v, old, new)).astype(np.float32)
    done = marker.is_file()
    if done:
        if json.loads(marker.read_text(encoding="utf-8"))["to"] != asdict(new):
            raise ValueError(f"{folder} was relabelled to other weights before")
    else:
        if not np.array_equal(np.asarray(buffer.arrays["reward"]), before):
            raise ValueError(f"{folder}: the reward column is no longer the one that was backed up, and there is no marker")
        staging.relabel_buffer_rewards(buffer, v, old, new)
        write_json(marker, {"from": asdict(old), "to": asdict(new), "rows": size, "backup": str(backup),
                            "time": time.strftime("%Y-%m-%d %H:%M:%S"), **note})
    now = np.load(folder / "reward.npy", mmap_mode="r", allow_pickle=False)
    if not np.array_equal(np.asarray(now[:size]), wanted) or not np.array_equal(np.asarray(now[size:]), before[size:]):
        raise ValueError(f"{folder}: the reward column is not the backup plus the difference")
    meta = json.loads((folder / "replay.json").read_text(encoding="utf-8"))
    if (meta["total"], meta["capacity"]) != (total, capacity):
        raise ValueError(f"{folder}: size or write position changed")
    del buffer
    return "was done before, checked" if done else "relabelled"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--offline", type=Path, required=True)
    p.add_argument("--stage2", type=Path, default=PROJECT / "config" / "rlpd_stage2_speed.yaml")
    p.add_argument("--data-root", type=Path, default=PROJECT.parent, help="Where the Data--* folders of the offline buffer are")
    p.add_argument("--dry-run", action="store_true", help="Compute and print everything, write nothing")
    args = p.parse_args()
    run, offline_dir = args.run_dir.resolve(), args.offline.resolve()
    online_dir = run / "online"
    stage = staging.load_stage2(args.stage2)
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    progress = json.loads((run / "progress.json").read_text(encoding="utf-8"))
    state = staging.read_state(run)
    if state is not None and state["config"] != stage.as_dict():
        raise ValueError(f"{run} was already changed to stage 2 with another stage file")
    marked = (offline_dir / staging.RELABEL).is_file()
    contract = json.loads((offline_dir / "contract.json").read_text(encoding="utf-8"))
    backup = run / "backup_stage1"
    first = not (backup / "offline_contract.json").is_file()
    old = reward_weights(contract["reward_weights"] if first else
                         json.loads((backup / "offline_contract.json").read_text(encoding="utf-8"))["reward_weights"])
    new = stage.reward
    steps = int(progress["env_step"]) if state is None else state["stage1_env_step"]
    print(f"run {run.name}: stage 1 ended at step {steps}; reward weights {asdict(old)} -> {asdict(new)}")

    v_off, r_old, r_new, actions = offline_outcomes(offline_dir, args.data_root.resolve(), old, new)
    offline = ReplayBuffer.open(offline_dir)
    stored = np.asarray(offline.arrays["reward"][:len(offline)], np.float64) if not marked else \
        np.load(backup / "offline_reward.npy")[:len(offline)].astype(np.float64)
    if len(v_off) != len(offline):
        raise ValueError(f"The drive logs give {len(v_off)} rows, the offline buffer has {len(offline)}")
    if not np.allclose(np.asarray(offline.arrays["action"][:len(offline)]), actions, atol=1e-6):
        raise ValueError("The actions of the drive logs are not those of the offline buffer")
    mismatch = np.abs(stored - r_old).max()
    print(f"offline: {len(offline):,} rows; stored reward against the recomputation with the old weights: "
          f"largest difference {mismatch:.2e}")
    if mismatch > 1e-5:
        raise ValueError("The offline rewards cannot be reproduced from the drive logs: nothing was changed")
    exact_error = np.abs((stored + staging.reward_delta(v_off, old, new)).astype(np.float32) - r_new).max()
    print(f"offline: relabelled reward against rewards.py with the new weights: largest difference {exact_error:.2e}")

    online = ReplayBuffer.open(online_dir)
    if len(online) != steps:
        raise ValueError(f"The online replay has {len(online)} rows, the run is at step {steps}")
    if not marked and (online_dir / staging.RELABEL).is_file():
        raise ValueError("The online replay is marked as relabelled but the offline one is not")
    source = online if not (online_dir / staging.RELABEL).is_file() else None
    if source is None:
        source = ReplayBuffer(online_dir, online.capacity, online.priv_dim, "memmap",
                              dict(online.arrays, reward=np.load(backup / "online_reward.npy")), online.total, True)
    v_on, floor, has_next = staging.estimate_v_progress(source, old)
    # the same estimate on the offline rows, where the truth is known
    check_buffer = offline if not marked else ReplayBuffer(
        offline_dir, offline.capacity, offline.priv_dim, "memmap",
        dict(offline.arrays, reward=np.load(backup / "offline_reward.npy")), offline.total, True)
    v_check, _, next_check = staging.estimate_v_progress(check_buffer, old)
    on_offline = spread((v_check - v_off)[next_check])
    # online: how far the estimate can be off. It is the speed after the action; v_progress is that times
    # cos(heading_error), and |heading_error| <= (estimate - floor) / heading weight.
    gap = np.clip(v_on - floor, 0, None)
    angle = np.minimum(gap / old.heading, np.pi / 2)
    bound = spread((np.abs(v_on) * (1 - np.cos(angle)))[has_next])
    dp = new.progress - old.progress
    note = dict(
        v_progress="estimated: measured speed of the next row of the episode (own speed on an episode's last row), "
                   "not below the floor the stored reward gives",
        rows_with_next=int(has_next.sum()), rows_without_next=int((~has_next).sum()),
        estimate_error_on_offline_rows_mps=on_offline,
        estimate_error_bound_online_mps=bound,
        reward_error_factor=dp)
    print(f"online: {len(online):,} rows, {int((~has_next).sum())} of them the last of an episode")
    print(f"  the estimate tried on the offline rows (truth known): v_progress off by mean {on_offline['mean']:.4f}, "
          f"95 % below {on_offline['p95']:.4f}, largest {on_offline['max']:.4f} m/s")
    print(f"  bound on the online rows themselves: mean {bound['mean']:.4f}, 95 % below {bound['p95']:.4f}, "
          f"largest {bound['max']:.4f} m/s  (reward error = {dp:g} x these)")
    print(f"  mean reward before {np.asarray(source.arrays['reward'][:steps]).mean():+.3f} -> after "
          f"{(np.asarray(source.arrays['reward'][:steps], np.float64) + staging.reward_delta(v_on, old, new)).mean():+.3f}; "
          f"offline {stored.mean():+.3f} -> {r_new.mean():+.3f}")
    if args.dry_run:
        print("dry run: nothing written")
        return
    del offline, online, source, check_buffer

    name = f"stage1_{steps // 1000}k"
    wanted = (run / stage.transition.resume_ckpt_path).name
    if wanted != name + ".pt":
        raise ValueError(f"The stage file expects {wanted}, the run's stage 1 ended at step {steps} ({name}.pt)")
    copies = {
        run / stage.transition.resume_ckpt_path: run / "training.pt",
        run / "checkpoints" / f"{name}_deploy_actor.pt": run / "deploy_actor.pt",
        backup / "offline_reward.npy": offline_dir / "reward.npy",
        backup / "offline_contract.json": offline_dir / "contract.json",
        backup / "online_reward.npy": online_dir / "reward.npy",
        backup / "settings.json": run / "settings.json",
        backup / "progress.json": run / "progress.json",
    }
    if state is None and not marked:
        for target, source_path in copies.items():
            print(f"  {keep(source_path, target)}: {target}")
    missing = [str(t) for t in copies if not t.is_file()]
    if missing:
        raise FileNotFoundError(f"Backups missing, nothing changed: {missing}")

    print("offline:", relabel(offline_dir, backup / "offline_reward.npy", v_off, old, new,
                              dict(v_progress="exact, recomputed from the drive logs",
                                   largest_difference_to_rewards_py=float(exact_error))))
    print("online:", relabel(online_dir, backup / "online_reward.npy", v_on, old, new, note))

    contract["reward_weights"] = asdict(new)
    write_json(offline_dir / "contract.json", contract)
    settings["offline"]["contract"] = contract
    settings["stage2"] = stage.as_dict()
    settings["stage1"] = dict(env_steps=steps, reward_weights=asdict(old), checkpoint=stage.transition.resume_ckpt_path)
    write_json(run / "settings.json", settings)
    if state is None:
        staging.write_state(run, dict(
            version=1, config=stage.as_dict(), stage1_env_step=steps,
            total_env_steps=steps + stage.transition.additional_env_steps, warmup_done=False,
            evaluations=[], passes_in_a_row=0, finished=None, changed=time.strftime("%Y-%m-%d %H:%M:%S")))
    print(f"done: continue with  train_rlpd.py ... --run-dir {args.run_dir} --resume --stage2 {args.stage2}  "
          f"(to step {steps + stage.transition.additional_env_steps})")


if __name__ == "__main__":
    main()
