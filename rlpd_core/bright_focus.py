"""Section sampling for bright maps. A cone corridor and the dark road tunnel have separate IDs."""
from pathlib import Path
import numpy as np
from .course_layouts import stem
from .zones import TrackZones

OTHER, ZIGZAG, CORRIDOR, DARK = range(4)
BC_SLOTS = (ZIGZAG,)*9 + (CORRIDOR,)*9 + (OTHER,)*5 + (DARK,)
REPLAY_SLOTS = (ZIGZAG,)*6 + (CORRIDOR,)*6 + (OTHER,)*3 + (DARK,)


def zone_ids(track_dir, wide, mirrored_cones, positions, reverse=False):
    grid = TrackZones.from_csv(stem(Path(track_dir),wide,mirrored_cones,reverse).with_suffix(".zones.csv"))
    names = grid.names_at(np.mod(positions,grid.end))
    mapping={"cones":ZIGZAG, "cone corridor":CORRIDOR, "tunnel":DARK}
    return np.asarray([mapping.get(n,OTHER) for n in names],np.uint8)


def windows_by_zone(segments, codes, length):
    """Bucket valid windows by their endpoint. All endpoints are inside a single uninterrupted sequence."""
    buckets=[{} for _ in range(4)]
    for lo,hi,_,group in segments:
        start=np.arange(lo,hi-length+1)
        for zone,bucket in enumerate(buckets):
            chosen=start[codes[start+length-1]==zone]
            if len(chosen):
                bucket.setdefault(group,[]).append(np.column_stack((chosen,np.full_like(chosen,lo))))
    return [{g:np.concatenate(parts) for g,parts in b.items()} for b in buckets]


def cone_correction_slots(buckets, codes, steer_disagreement, current_prefix, length=24, burn=6):
    """Reserve two windows per cone section for expert corrections on recent student states."""
    slots = {}
    if not current_prefix:
        return slots
    group = current_prefix + "policy_approach"
    for zone in (ZIGZAG, CORRIDOR):
        table = buckets[zone].get(group)
        if table is None:
            continue
        first, begin = table.T
        lo = first + np.where(first == begin, 0, burn)
        hi = first + length
        valid = codes == zone
        sums = np.r_[0., np.cumsum(np.where(valid, steer_disagreement, 0.), dtype=np.float64)]
        counts = np.r_[0, np.cumsum(valid)]
        mean_error = (sums[hi] - sums[lo]) / np.maximum(1, counts[hi] - counts[lo])
        # Keep easy approaches in the mix even when one failure has unusually large errors.
        weights = np.full(len(table), 1 / len(table))
        if mean_error.sum() > 0:
            weights = .5 * (weights + mean_error / mean_error.sum())
        cdf = np.cumsum(weights)
        cdf[-1] = 1.
        for slot in [i for i, z in enumerate(BC_SLOTS) if z == zone][2::4]:
            slots[slot] = group, table, cdf
    return slots


def focus_start(codes, section):
    """Exclude a dark approach preceding an otherwise valid cone-only recording."""
    if section=="full":
        return 0
    lit=np.flatnonzero(codes!=DARK)
    if not len(lit) or np.any(codes[lit[0]:]==DARK):
        raise ValueError("Focused cone drive enters the dark tunnel after the approach")
    return int(lit[0])

