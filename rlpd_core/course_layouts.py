"""Per-layout expert references for bright full-course collection and online use."""
from pathlib import Path
import csv
import numpy as np
from .rewards import Centerline
from .zones import SpeedTargets, ZONE_NAMES


def stem(folder,wide,mirrored,reverse=False):
    suffix="_reverse" if reverse else ""
    return Path(folder)/f"expert_{'wide' if wide else 'base'}_{'mirrored' if mirrored else 'normal'}{suffix}"


def save_route(folder,wide,mirrored,route,reverse=False):
    p=stem(folder,wide,mirrored,reverse)
    p.parent.mkdir(parents=True,exist_ok=True)
    xy=np.concatenate((route.xy,route.xy[:1]))
    line=Centerline(xy)
    if p.with_suffix(".csv").exists():
        existing=Centerline.from_csv(p.with_suffix(".csv"))
        if existing.starts.shape!=line.starts.shape or np.max(abs(existing.starts-line.starts))>.01:
            raise ValueError(f"Unity cone geometry changed for {p}")
    else:
        np.savetxt(p.with_suffix(".csv"),xy,delimiter=",",header="x,y",comments="",fmt="%.8f")
    boundaries=np.r_[0,np.flatnonzero(np.diff(route.zone))+1,len(route.xy)]
    if not p.with_suffix(".zones.csv").exists():
        with p.with_suffix(".zones.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(("start_s","end_s","zone"))
            for lo,hi in zip(boundaries,boundaries[1:]):
                w.writerow((line.distances[lo],line.distances[hi],ZONE_NAMES[int(route.zone[lo])]))


def load_route(folder,wide,mirrored,stage,reverse=False):
    p=stem(folder,wide,mirrored,reverse).with_suffix(".csv")
    track=Centerline.from_csv(p)
    return track,SpeedTargets.for_centerline(p,stage.targets,track.length,stage.path,stage.slow)

