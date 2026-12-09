"""The mirrored BEV embeddings of an offline buffer: bev_emb_mirror.npy beside its columns.

    python scripts/add_mirror_embeddings.py --buffer buffers/<buffer> --bev-checkpoint <bev_encoder.pth> --device cuda

For train_rlpd.py --mirror (rlpd_core/mirror.py): a share of the sequences drawn from the offline buffer is given
to the learner with left and right exchanged. The camera picture, the LiDAR, the yaw rate and the steering of a
row can be mirrored from the row itself; its BEV embedding cannot (it is the frozen encoder's answer to the picture
from above, and the answer to the flipped picture is another one). So this script goes through the drive logs the
buffer was built from, in the buffer's order, flips every row's picture from above left-right, encodes it with the
same encoder, and writes the result row for row.

The buffer's own columns are only read. As a check that rows and drive logs belong together, the unflipped picture
of every row is encoded too and compared with the stored bev_emb; the script stops without writing when they differ.
What was done is noted in mirror_embeddings.json.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_offline_buffer as builder  # noqa: E402
from rlpd_core.bev import FrozenBEV  # noqa: E402
from rlpd_core.focus import ADDED, added_centerlines  # noqa: E402
from rlpd_core.mirror import EMBEDDINGS  # noqa: E402
from rlpd_core.replay import ReplayBuffer  # noqa: E402
from rlpd_core.rewards import Centerline, bundled_track, file_sha256  # noqa: E402

NOTE = "mirror_embeddings.json"
TOLERANCE = 0.02


def source_routes(offline_dir, contract):
    """name of a data set -> its Centerline (the one the buffer was built with, by its checksum)."""
    added = json.loads((offline_dir / ADDED).read_text(encoding="utf-8")) if (offline_dir / ADDED).is_file() else None
    lines = added_centerlines(added)
    routes = {}

    def route(name):
        if name not in routes:
            path = PROJECT / lines[name] if name in lines else bundled_track(name)
            if file_sha256(path) != contract["centerlines"][name]:
                raise ValueError(f"The centerline of {name} is not the one the buffer was built with")
            routes[name] = Centerline.from_csv(path)
        return routes[name]
    return route


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--buffer", type=Path, required=True, help="The offline buffer (only bev_emb_mirror.npy is written)")
    p.add_argument("--bev-checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=PROJECT.parent, help="Where the Data--* folders of the buffer are")
    p.add_argument("--device", default="cpu", help="Device for the frozen BEV encoder")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    offline_dir = args.buffer.resolve()
    target = offline_dir / EMBEDDINGS
    if target.exists():
        raise FileExistsError(f"{target} is there already")
    contract = json.loads((offline_dir / "contract.json").read_text(encoding="utf-8"))
    listing = json.loads((offline_dir / "episodes.json").read_text(encoding="utf-8"))
    if file_sha256(args.bev_checkpoint) != contract["bev_sha256"]:
        raise ValueError("--bev-checkpoint is not the encoder the buffer was made with")
    buffer = ReplayBuffer.open(offline_dir)
    if len(buffer) != buffer.total:
        raise ValueError("the buffer is a ring that has wrapped: its rows are no longer in the order of the drive logs")
    stored = buffer.arrays["bev_emb"]
    route = source_routes(offline_dir, contract)
    teacher = FrozenBEV(args.bev_checkpoint).to(args.device)
    partial = offline_dir / (EMBEDDINGS + ".partial")
    out = np.lib.format.open_memmap(partial, "w+", np.float16, (buffer.capacity, 128))
    row, worst, scale, began, complete = 0, 0.0, 0.0, time.time(), False
    try:
        for count, relative in enumerate(listing["episodes"], start=1):
            folder = args.data_root.resolve() / relative
            with np.load(folder / "samples.npz", allow_pickle=False) as samples, ZipFile(folder / "bev.zip") as bev:
                states = builder.track_states(samples, route(folder.parent.name))
                eligible, _, _ = builder.layout(folder, samples, contract["exclude_red_light_stops"],
                                                listing["max_gap_seconds"], states, contract["offtrack_m"])
                ids = np.flatnonzero(eligible)
                if row + len(ids) > len(buffer):
                    raise ValueError(f"{relative}: the drive logs hold more rows than the buffer")
                for start in range(0, len(ids), args.batch_size):
                    chunk = ids[start:start + args.batch_size]
                    pictures = [builder._image(bev, i) for i in chunk]
                    plain = teacher.encode(pictures).astype(np.float32)
                    have = np.asarray(stored[row:row + len(chunk)], np.float32)
                    worst = max(worst, float(np.abs(plain - have).max()))
                    scale = max(scale, float(np.abs(have).max()))
                    out[row:row + len(chunk)] = teacher.encode(
                        [picture.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for picture in pictures])
                    row += len(chunk)
            if count % 20 == 0 or count == len(listing["episodes"]):
                print(f"[{count}/{len(listing['episodes'])}] {relative}: {row:,} rows, largest difference of a re-encoded "
                      f"embedding from the stored one {worst:.4f} (largest value {scale:.2f})", flush=True)
            if worst > TOLERANCE * max(scale, 1e-6):
                raise ValueError(f"{relative}: the pictures of the drive log do not give the stored embeddings "
                                 f"(difference {worst:.4f}): rows and drive logs do not belong together")
        if row != len(buffer):
            raise ValueError(f"the drive logs give {row} rows, the buffer has {len(buffer)}")
        out.flush()
        complete = True
    finally:
        del out
        if not complete:
            partial.unlink(missing_ok=True)
    partial.replace(target)
    note = dict(rows=row, file=EMBEDDINGS, bev_sha256=contract["bev_sha256"],
                check=dict(what="the unflipped picture of every row encoded again and compared with the stored bev_emb",
                           largest_difference=worst, largest_value=scale, allowed=TOLERANCE * scale),
                seconds=round(time.time() - began, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (offline_dir / NOTE).write_text(json.dumps(note, indent=2), encoding="utf-8")
    print(f"Saved the mirrored embeddings of {row:,} rows to {target}")
    return note


if __name__ == "__main__":
    main()
