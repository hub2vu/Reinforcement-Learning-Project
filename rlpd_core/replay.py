"""Columnar sequence replay. A row contains the observation *before* its action."""
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from .mirror import mirror_rows


class NoValidSequence(ValueError):
    """The buffer does not yet contain a usable recurrent training window."""


def schema(priv_dim):
    return {
        "fpv_img": (np.uint8, (3, 180, 320)),
        "lidar": (np.float32, (360,)),
        "current_speed": (np.float32, (1,)),
        "yaw_rate": (np.float32, (1,)),
        "prev_action": (np.float32, (2,)),
        "bev_emb": (np.float16, (128,)),
        "priv_state": (np.float32, (priv_dim,)),
        "action": (np.float32, (2,)),
        "reward": (np.float32, ()),
        "terminated": (np.bool_, ()),
        "truncated": (np.bool_, ()),
        "episode_id": (np.int32, ()),
    }


class ReplayBuffer:
    def __init__(self, path, capacity, priv_dim, storage, arrays, total=0, readonly=False):
        self.path = path
        self.capacity = capacity
        self.priv_dim = priv_dim
        self.storage = storage
        self.arrays = arrays
        self.total = total
        self.readonly = readonly
        self.historical_eligible = None
        self.focus_zone_ids = None
        self.focus_windows = {}

    @classmethod
    def create(cls, path, capacity, priv_dim=0, storage="memmap"):
        if capacity <= 0 or priv_dim < 0 or storage not in {"memmap", "ram"}:
            raise ValueError("Invalid replay capacity, privileged dimension, or storage mode")
        if storage == "ram" and capacity > 30000:
            raise ValueError("RAM replay capacity must be at most 30,000 rows")
        fields = schema(priv_dim)
        arrays = {}
        if storage == "memmap":
            path = Path(path)
            path.mkdir(parents=True, exist_ok=True)
            if any(path.iterdir()):
                raise FileExistsError(f"Choose a new or empty replay directory: {path}")
            size = sum(np.dtype(dt).itemsize * int(np.prod(shape)) for dt, shape in fields.values())
            if shutil.disk_usage(path).free < capacity * size + 4096 * len(fields):
                raise OSError(f"Insufficient disk space for {capacity:,} replay rows")
        for key, (dtype, shape) in fields.items():
            dims = (capacity, *shape)
            if storage == "memmap":
                arrays[key] = np.lib.format.open_memmap(path / f"{key}.npy", "w+", dtype, dims)
            else:
                arrays[key] = np.empty(dims, dtype)
        return cls(path, capacity, priv_dim, storage, arrays)

    @classmethod
    def open(cls, path, writable=False):
        """Reopen a flushed disk buffer. With writable=True appending continues where its manifest ends."""
        path = Path(path)
        with (path / "replay.json").open(encoding="utf-8") as handle:
            meta = json.load(handle)
        if meta["version"] != 1 or meta["capacity"] <= 0 or meta["total"] < 0 or meta["priv_dim"] < 0:
            raise ValueError("Invalid replay manifest")
        arrays = {}
        for key, (dt, shape) in schema(meta["priv_dim"]).items():
            arr = np.load(path / f"{key}.npy", mmap_mode="r+" if writable else "r", allow_pickle=False)
            if arr.shape != (meta["capacity"], *shape) or arr.dtype != dt:
                raise ValueError(f"Invalid replay column {key}: {arr.shape}, {arr.dtype}")
            arrays[key] = arr
        # Rows written after the last flush lie beyond `total`: they are not sampled and are overwritten.
        replay = cls(path, meta["capacity"], meta["priv_dim"], "memmap", arrays, meta["total"], not writable)
        selection = path / "historical_eligible.npy"
        if selection.exists():
            replay.historical_eligible = np.load(selection, mmap_mode="r", allow_pickle=False)
            eligible = replay.historical_eligible
            if eligible.ndim != 1 or eligible.dtype != np.bool_ or not 0 < len(eligible) <= replay.total:
                raise ValueError("Invalid historical replay eligibility mask")
        zone_file = path / "focus_zone_ids.npy"
        if zone_file.exists() and not writable:
            replay.focus_zone_ids = np.load(zone_file,mmap_mode="r",allow_pickle=False)
            if replay.total!=len(replay) or replay.focus_zone_ids.shape!=(len(replay),):
                raise ValueError("Invalid cone-priority prior")
        return replay

    def __len__(self):
        return min(self.total, self.capacity)

    def append(self, row):
        if self.readonly:
            raise ValueError("Read-only replay")
        if row["terminated"] and row["truncated"]:
            raise ValueError("A transition cannot be both terminated and truncated")
        values = {}
        for key, arr in self.arrays.items():
            raw = () if key == "priv_state" and self.priv_dim == 0 and key not in row else row[key]
            value = np.asarray(raw, dtype=arr.dtype)
            if value.shape != arr.shape[1:]:
                raise ValueError(f"{key} expected {arr.shape[1:]}, got {value.shape}")
            if value.dtype.kind == "f" and not np.isfinite(value).all():
                raise ValueError(f"Nonfinite value in {key}")
            values[key] = value
        index = self.total % self.capacity
        for key, value in values.items():
            self.arrays[key][index] = value
        self.total += 1

    def flush(self):
        if self.storage == "memmap" and not self.readonly:
            for arr in self.arrays.values():
                arr.flush()
            tmp = self.path / "replay.json.tmp"
            tmp.write_text(json.dumps(dict(version=1, capacity=self.capacity,
                                           total=self.total, priv_dim=self.priv_dim)), encoding="utf-8")
            tmp.replace(self.path / "replay.json")

    def _windows(self, starts, length, burn):
        # Absolute chronological coordinates also work after multiple ring wraps.
        idx = (starts[:, None] + np.arange(length + 1)) % self.capacity
        term = self.arrays["terminated"][idx[:, :-1]]
        trunc = self.arrays["truncated"][idx[:, :-1]]
        episode = self.arrays["episode_id"][idx]
        # The terminal transition itself is valid. Its bootstrap and all later
        # transitions are discarded, even if the following observation is a reset.
        alive = np.ones_like(term)
        alive[:, 1:] = ~np.logical_or.accumulate(term[:, :-1], axis=1)
        crosses_reset = (episode[:, 1:] != episode[:, :-1]) & alive & ~term
        good = ~(term[:, :burn].any(1) | trunc.any(1) | crosses_reset.any(1))
        if self.historical_eligible is not None:
            # Mask by absolute row, so an old dark slot becomes eligible when replaced by a new bright drive.
            absolute = starts[:,None] + np.arange(length+1)
            limit = len(self.historical_eligible)
            good &= ((absolute >= limit) | self.historical_eligible[np.minimum(absolute,limit-1)]).all(1)
        return idx[good], alive[good, burn:]

    def sample_indices(self, count, length, burn, rng, rows=None):
        """rows=(first, after the last): windows that lie in that part of the buffer only (not for a ring that
        has wrapped), e.g. the drives that were added to an offline buffer."""
        if not (count > 0 and 0 <= burn < length):
            raise ValueError("Invalid sample dimensions")
        if self.focus_zone_ids is not None and rows is None:
            from .bright_focus import REPLAY_SLOTS
            key=(length,burn)
            if key not in self.focus_windows:
                parts=[[] for _ in range(4)]
                for begin in range(0,self.total-length,4096):
                    starts=np.arange(begin,min(self.total-length,begin+4096))
                    idx,mask=self._windows(starts,length,burn)
                    final=burn+mask.sum(1).astype(int)-1
                    zone=self.focus_zone_ids[idx[np.arange(len(idx)),final]]
                    for k in range(4):
                        if (zone==k).any(): parts[k].append(idx[zone==k,0])
                if not all(parts): raise NoValidSequence("Need valid demonstrations of all bright-course sections")
                self.focus_windows[key]=[np.concatenate(part) for part in parts]
            table=self.focus_windows[key]
            slots=np.asarray(REPLAY_SLOTS)
            if count==len(slots):
                zones=slots
            else:
                zones=rng.choice(slots,count)
            sampled=np.array([rng.choice(table[k]) for k in zones])
            return self._windows(sampled,length,burn)
        first, stop = self.total - len(self), self.total - length
        if rows is not None:
            if self.total > self.capacity or not first <= rows[0] < rows[1] <= self.total:
                raise ValueError("rows must be a part of a buffer that has not wrapped")
            first, stop = rows[0], rows[1] - length
        if first >= stop:
            raise NoValidSequence("Need at least seq_len + 1 rows")
        for _ in range(8):
            starts = rng.integers(first, stop, size=max(32, 3 * count))
            idx, mask = self._windows(starts, length, burn)
            if len(idx) >= count:
                return idx[:count], mask[:count]
        # Sparse valid windows must stay sampleable, without looping forever
        # on a short drive or a buffer consisting entirely of reset boundaries.
        valid = []
        for begin in range(first, stop, 4096):
            starts = np.arange(begin, min(stop, begin + 4096))
            idx, _ = self._windows(starts, length, burn)
            if len(idx):
                valid.append(idx[:, 0])
        if not valid:
            raise NoValidSequence("No continuous windows with a valid burn-in and bootstrap")
        physical = rng.choice(np.concatenate(valid), count)
        absolute = first + (physical - first) % self.capacity
        return self._windows(absolute, length, burn)


class TrackLog:
    """Beside an online replay, not a part of it: where on the track each stored transition ended.

    One row per replay row, at the same index: d_lat (m), heading_error (rad), v_progress (m/s) and route_s (m)
    of the pose its action led to, the quantities the reward is made of. Nothing samples it. It is there so that
    a later change of the reward weights can be computed exactly, and to see where drives end. Rows written
    before this file existed are NaN.
    """
    COLUMNS = ("d_lat", "heading_error", "v_progress", "route_s")
    NAME = "track_state.npy"

    def __init__(self, folder, capacity):
        path = Path(folder) / self.NAME
        if path.is_file():
            self.array = np.load(path, mmap_mode="r+", allow_pickle=False)
            if self.array.shape != (capacity, len(self.COLUMNS)) or self.array.dtype != np.float32:
                raise ValueError(f"Invalid track log {path}: {self.array.shape}, {self.array.dtype}")
        else:
            self.array = np.lib.format.open_memmap(path, "w+", np.float32, (capacity, len(self.COLUMNS)))
            self.array[:] = np.nan

    def write(self, index, info):
        self.array[index] = [info[name] for name in self.COLUMNS]

    def flush(self):
        self.array.flush()


def mixed_batch(offline, online, batch_size, seq_len, burn_in_len, rng, demo=None, mirror=None):
    """demo=(first row, row after the last, count): `count` of the offline half's sequences are drawn from that
    part of the offline buffer (rlpd_core/focus.py); they are the first of the batch and batch["demo"] marks them.
    mirror=(share, embeddings): each sequence of the offline half is mirrored left-right with that probability
    (rlpd_core/mirror.py; embeddings: the buffer's mirrored bev_emb, row for row). The online half is stored as
    it was driven, mirrored or not."""
    if batch_size < 2 or batch_size % 2 or offline.priv_dim != online.priv_dim:
        raise ValueError("50:50 replay requires an even batch and matching schemas")
    n = batch_size // 2
    if demo is None:
        oi, om = offline.sample_indices(n, seq_len, burn_in_len, rng)
    else:
        first, after, count = demo
        if not 0 < count < n:
            raise ValueError("the demonstrations take a part of the offline half, not none and not all of it")
        di, dm = offline.sample_indices(count, seq_len, burn_in_len, rng, rows=(first, after))
        oi, om = offline.sample_indices(n - count, seq_len, burn_in_len, rng)
        oi, om = np.concatenate((di, oi)), np.concatenate((dm, om))
    ni, nm = online.sample_indices(n, seq_len, burn_in_len, rng)
    prior = {key: offline.arrays[key][oi] for key in offline.arrays}
    if mirror is not None and mirror[0] > 0:
        which = rng.random(n) < mirror[0]
        mirror_rows(prior, which, np.asarray(mirror[1][oi[which]]))
    batch = {key: torch.from_numpy(np.concatenate((prior[key], online.arrays[key][ni]))) for key in offline.arrays}
    batch["offline"] = torch.arange(batch_size) < n
    if demo is not None:
        batch["demo"] = torch.arange(batch_size) < demo[2]
    batch["valid_mask"] = torch.from_numpy(np.concatenate((om, nm)).astype(np.float32))
    return batch
