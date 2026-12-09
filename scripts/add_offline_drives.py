"""Add the drives of more data sets to an offline buffer: a new buffer = the old rows + the new drives.

    python scripts/add_offline_drives.py --base buffers/prior_yawrate --output buffers/prior_yawrate_zigzag ^
        --source Data--ConeZigzag_WideEntry --centerline config/tracks/<track of that set>.csv ^
        --bev-checkpoint <bev_encoder.pth> --device cuda

The base buffer is only read. Its rows are copied as they are (rewards included); the new drives are converted as
scripts/build_offline_buffer.py converts them (every drive of the set, checked clean by its producer), with the
rewards in the weights the base buffer is in now (a buffer changed to stage 2 stays a stage 2 buffer), and get
the episode numbers after the base's last one. The output has the base's contract plus the new sets' centerline,
the base's reward_relabel.json, episodes.json with all drives, and added.json: what was added, from where.

Sets that were recorded on different layouts of the scene have different centerlines: give --centerline once per
--source, in the same order. The base may itself be a buffer with added drives (2026-12-03: the scene's cones
were moved, and sets were driven with the zigzag's cones mirrored). added.json then counts all added drives
together: base_rows is where the first added drive begins, sources names every added set, centerlines says which
line each set was driven on, and parts lists the calls one by one.

A run that was trained with the base buffer goes on with the new one by
    python train_rlpd.py --resume --offline <output> --offline-changed ...
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_offline_buffer as builder  # noqa: E402
from rlpd_core import stage2 as staging  # noqa: E402
from rlpd_core.bev import FrozenBEV  # noqa: E402
from rlpd_core.focus import added_centerlines  # noqa: E402
from rlpd_core.config import DEFAULT_CONFIG, load_config  # noqa: E402
from rlpd_core.observations import ActionScale  # noqa: E402
from rlpd_core.replay import ReplayBuffer  # noqa: E402
from rlpd_core.rewards import Centerline, RewardWeights, file_sha256  # noqa: E402

ADDED = "added.json"
CHUNK = 2048


def add(args):
    cfg = load_config(args.config)
    base_dir, output = args.base.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(f"choose a new offline buffer directory: {output}")
    contract = json.loads((base_dir / "contract.json").read_text(encoding="utf-8"))
    weights = RewardWeights(**contract["reward_weights"])
    marker = base_dir / staging.RELABEL
    noted = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
    targets, zone_path, zone_slow = noted.get("zone_speed"), noted.get("zone_path"), noted.get("zone_slow")
    staging.check_buffer_weights(base_dir, weights, "base", targets, zone_path, zone_slow)
    if file_sha256(args.bev_checkpoint) != contract["bev_sha256"]:
        raise ValueError("--bev-checkpoint is not the encoder the base buffer was made with")
    scale = ActionScale(**contract["action_bounds"])
    offtrack_m, exclude_red = contract["offtrack_m"], contract["exclude_red_light_stops"]
    known = json.loads((base_dir / "episodes.json").read_text(encoding="utf-8"))
    before = json.loads((base_dir / ADDED).read_text(encoding="utf-8")) if (base_dir / ADDED).is_file() else None
    episodes = builder.discover(args.data_root, args.source, "all")
    sources = sorted({folder.parent.name for folder in episodes})
    already = sorted(set(sources) & {name.split("/")[0] for name in known["episodes"]})
    if already:
        raise ValueError(f"the base buffer already holds drives of {', '.join(already)}")
    given = args.centerline if isinstance(args.centerline, list) else [args.centerline]
    if len(given) not in (1, len(args.source)):
        raise ValueError("give one --centerline for all sets, or one per --source in the same order")
    line_of = {name: given[0] if len(given) == 1 else given[i] for i, name in enumerate(args.source)}
    routes = {name: Centerline.from_csv(path) for name, path in line_of.items()}
    rows = 0
    for folder in episodes:
        with np.load(folder / "samples.npz", allow_pickle=False) as samples:
            states = builder.track_states(samples, routes[folder.parent.name])
            eligible, _, _ = builder.layout(folder, samples, exclude_red, args.max_gap, states, offtrack_m)
            rows += int(eligible.sum())
    if not rows:
        raise ValueError("no eligible frames in the new drives")
    base = ReplayBuffer.open(base_dir)
    if base.priv_dim != cfg.priv_dim or len(base) != base.total:
        raise ValueError("the base buffer does not fit the configuration, or is a ring that has wrapped")
    teacher = FrozenBEV(args.bev_checkpoint).to(args.device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".rlpd-add-") as tmp:
        stage = Path(tmp) / "replay"
        buffer = ReplayBuffer.create(stage, base.total + rows, cfg.priv_dim)
        try:
            for key, column in base.arrays.items():
                for begin in range(0, base.total, CHUNK):
                    end = min(begin + CHUNK, base.total)
                    buffer.arrays[key][begin:end] = column[begin:end]
            buffer.total = base.total
            episode_id = first_id = int(np.asarray(base.arrays["episode_id"][:base.total]).max()) + 1
            for count, folder in enumerate(episodes, start=1):
                episode_id = builder.append_episode(buffer, folder, routes[folder.parent.name], teacher, scale, exclude_red,
                                                    args.max_gap, args.batch_size, episode_id, offtrack_m, weights, targets,
                                                    zone_path, zone_slow)
                print(f"[{count}/{len(episodes)}] {folder.parent.name}/{folder.name}: {len(buffer) - base.total:,} new rows",
                      flush=True)
            if buffer.total != base.total + rows:
                raise ValueError("episode contents changed during conversion")
            buffer.flush()
            sha = {name: file_sha256(path) for name, path in line_of.items()}
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            part = dict(sources=list(args.source), drives=len(episodes), first_row=base.total, rows=rows,
                        centerlines={name: str(path) for name, path in line_of.items()}, time=now)
            if before is None:
                first_row, parts, lines = base.total, [part], {}
            else:
                first_row, first_id = int(before["base_rows"]), int(before["first_episode_id"])
                lines = added_centerlines(before)
                parts = [*(before.get("parts") or [dict(
                    sources=before["sources"], drives=before["drives"], first_row=first_row, rows=before["added_rows"],
                    centerlines=dict(lines), time=before.get("time"))]), part]
            lines.update(part["centerlines"])
            new = slice(first_row, buffer.total)
            facts = dict(
                base=str(base_dir), base_rows=first_row, added_rows=buffer.total - first_row,
                sources=[name for p in parts for name in p["sources"]], drives=sum(p["drives"] for p in parts),
                centerlines=lines, parts=parts,
                reward_weights=asdict(weights), zone_speed=targets, zone_path=zone_path, zone_slow=zone_slow,
                first_episode_id=first_id,
                last_episode_id=episode_id - 1,
                terminated=int(np.asarray(buffer.arrays["terminated"][new]).sum()),
                truncated=int(np.asarray(buffer.arrays["truncated"][new]).sum()),
                mean_reward=float(np.asarray(buffer.arrays["reward"][new]).mean()),
                mean_speed=float(np.asarray(buffer.arrays["current_speed"][new]).mean()),
                time=now)
            if len(set(lines.values())) == 1:
                facts.update(centerline=str(given[0]), centerline_sha256=sha[args.source[0]])
            contract["centerlines"] = dict(contract["centerlines"], **sha)
            (stage / "contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
            (stage / "episodes.json").write_text(json.dumps(dict(
                known, episodes=[*known["episodes"], *(p.relative_to(args.data_root).as_posix() for p in episodes)],
                total_rows=base.total + rows), indent=2), encoding="utf-8")
            (stage / ADDED).write_text(json.dumps(facts, indent=2), encoding="utf-8")
            if (base_dir / staging.RELABEL).is_file():
                shutil.copy2(base_dir / staging.RELABEL, stage / staging.RELABEL)
        finally:
            buffer.arrays.clear()
            base.arrays.clear()
        stage.rename(output)
    print(f"Saved {facts['base_rows'] + facts['added_rows'] - rows:,} + {rows:,} = "
          f"{facts['base_rows'] + facts['added_rows']:,} prior-data rows to {output}")
    return facts


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, required=True, help="The offline buffer to add to (it is only read)")
    p.add_argument("--output", type=Path, required=True, help="The new offline buffer directory")
    p.add_argument("--source", action="append", required=True, help="A Data--... directory to add (repeatable)")
    p.add_argument("--centerline", type=Path, action="append", required=True,
                   help="The course of the new drives, an ordered x,y CSV: one for all sets, or one per --source in "
                        "the same order (sets recorded on different layouts of the scene)")
    p.add_argument("--bev-checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=PROJECT.parent)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--max-gap", type=float, default=.15, help="Split a run at larger time gaps (s)")
    p.add_argument("--device", default="cpu", help="Device used only for frozen BEV inference")
    p.add_argument("--batch-size", type=int, default=16, help="BEV cache encoding batch size")
    return p


if __name__ == "__main__":
    add(parser().parse_args())
