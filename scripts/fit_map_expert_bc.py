"""Supervise the max/16 LiDAR encoder and recurrent actor on current-map expert commands."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rlpd_core.models import load_deploy, recurrent
from rlpd_core.learner import RLPDLearner
from rlpd_core.observations import normalize_lidar, fpv_uint8
from rlpd_core.rewards import file_sha256
from rlpd_core.bright_focus import BC_SLOTS, zone_ids, windows_by_zone, focus_start, cone_correction_slots


def recorded(folder, scale):
    with np.load(folder/"samples.npz",allow_pickle=False) as d:
        t=d["t"]
        begins=np.r_[True,(np.diff(t)<=0)|(np.diff(t)>.15)]
        action=scale.normalize(np.column_stack((d["steering"],d["speed"])))
        sent=scale.normalize(np.column_stack((d["sent_steering"],d["speed"])))
        previous=np.roll(sent,1,axis=0)
        previous[begins]=0
        out=dict(lidar=normalize_lidar(d["scan"]), action=action, prev_action=previous,
                 current_speed=d["measured_speed"][:,None].astype("f"),
                 yaw_rate=d["true_yaw_rate"][:,None].astype("f"))
    with ZipFile(folder/"frames.zip") as archive:
        pixels=[]
        for i in range(len(action)):
            with archive.open(f"{i:06d}.jpg") as entry, Image.open(entry) as img:
                pixels.append(fpv_uint8(img))
        out["fpv_img"]=np.stack(pixels)
    return out, np.flatnonzero(begins)


def recovery_view_probabilities(manifests):
    """Favor the approach views that actually failed; reserve examples of both views in every group."""
    probabilities = {}
    for path in manifests:
        repair = json.loads(path.read_text(encoding="utf-8"))
        for index, group in enumerate(repair["groups"]):
            if "mirrored_view_failures" in group:
                total = group["count"]
                mirrored = group["mirrored_view_failures"]
                if not 0 <= mirrored <= total or total <= 0:
                    raise ValueError(f"Invalid view counts for recovery group {index} in {path}")
                # Demonstrations are stored in physical, unreflected coordinates. Each reflected
                # forward pass mirrors every sensor and the steering label together.
                probabilities[f"cycle_{repair['cycle']}_group_{index:02d}"] = (1 + mirrored) / (2 + total)
    return probabilities


def cache(args, actor):
    files=defaultdict(list)
    if args.bright_manifest:
        for manifest in args.bright_manifest:
            data=json.loads(manifest.read_text(encoding="utf-8"))
            for filename in data["files"]:
                source=Path(filename)
                files[f"bright_{data['cycle']}_{source.parent.name}"].append(source)
    else:
        part=json.loads((args.prior/"added.json").read_text())["parts"][-1]
        for src in part["sources"]:
            p=ROOT.parent/src
            if (p/"DO_NOT_USE.txt").exists():
                raise ValueError(p)
            files[src]=sorted(x for x in p.glob("d*") if (x/"samples.npz").is_file())
        for layout in ("original","cones_mirrored"):
            files["new_"+layout]=sorted(((args.reference_run or args.run_dir)/"demonstrations").glob(layout+"_*.npz"))
            if len(files["new_"+layout]) != args.drives:
                raise ValueError(f"Incomplete collection for {layout}")
    for manifest in args.recovery_manifest:
        repair=json.loads(manifest.read_text(encoding="utf-8"))
        for filename in repair["files"]:
            p=Path(filename)
            files[f"cycle_{repair['cycle']}_{p.parent.name}"].append(p)
        if args.bright_manifest:
            for filename in repair.get("bc_only_files",[]):
                files[f"cycle_{repair['cycle']}_policy_approach"].append(Path(filename))
    adapt_camera=any(group.endswith("_policy_approach") for group in files)
    spatial_basis=actor.fpv_encoder.spatial_head[:-2] if adapt_camera else None
    arrays=defaultdict(list)
    segments=[[],[]]
    drives=[[],[]]
    audit={}
    cursor=0
    for group,paths in sorted(files.items()):
        # Reserve entire original drives before augmenting. Keep both camera views in the same split.
        held=set(np.random.default_rng(137).permutation(len(paths))[:max(1 if args.bright_manifest else 2,len(paths)//5)])
        if group.endswith("_policy_approach"):
            # These already-scored trajectories are additional training labels. Score generalization on independent
            # original drives and accepted recovery demonstrations, then a new ten-seed closed-loop evaluation.
            held=set()
        if args.bright_manifest and group.startswith("bright_"):
            # Keep a full lap out of training in every lighting/width/reflection combination.
            full=[j for j,path in enumerate(paths) if path.stem.startswith("drive_")]
            if len(full)<2: raise ValueError(f"Need two independent full laps in {group}")
            held={full[-1]}
        for i,p in enumerate(paths):
            new=p.is_file()
            if new:
                with np.load(p) as d:
                    a={k:d[k] for k in ("fpv_img","lidar","action","prev_action","current_speed","yaw_rate")}
                    starts=np.flatnonzero(d["begins"]) if "begins" in d else np.array([0])
                    if args.bright_manifest:
                        tracks=args.bright_manifest[0].resolve().parents[2]/"tracks"
                        physical=bool(d["cones_mirror"] if "cones_mirror" in d else d["cone_layout"])
                        reverse=bool(d["reverse_route"]) if "reverse_route" in d else False
                        a["bc_zone"]=zone_ids(tracks,bool(d["wide_cones"]),physical,d["route_s"],reverse)
                        if group.endswith("_policy_approach"):
                            applied=d["executed_action"]
                            if applied.shape != a["action"].shape or not np.isfinite(applied).all():
                                raise ValueError(f"Invalid student commands in {p}")
                            a["steer_disagreement"]=np.abs(a["action"][:,0]-applied[:,0])
                        if reverse and ("npc_disabled" not in d or not bool(d["npc_disabled"]) or
                                        int(d["npc_visible_steps"])!=0 or int(d["signal_stop_steps"])!=0):
                            raise ValueError(f"Invalid reverse-route environment: {p}")
                        if group.startswith("bright_"):
                            section=str(d["section"]) if "section" in d else "full"
                            expected={"drive":"full","zigzag":"cones","corridor":"cone corridor"}[p.stem.split("_")[0]]
                            if section!=expected:
                                raise ValueError(f"Unexpected section coverage in {p}")
                            skip=focus_start(a["bc_zone"],section)
                            if skip:
                                a={key:value[skip:] for key,value in a.items()}
                                starts=np.unique(np.r_[0,starts[starts>skip]-skip])
                            widths=np.sort(np.asarray(d["cone_widths_m"]))
                            reference=np.repeat([.15,.19,.22,.24],2) if bool(d["wide_cones"]) else np.full(8,.15)
                            if widths.shape!=reference.shape or not np.allclose(widths,reference,atol=.001,rtol=0):
                                raise ValueError(f"Wrong zigzag cone widths in {p}")
                            entry=audit.setdefault(group,dict(drives=0,section_drives={},frames=0,black_frames=0,
                                                              cone_focus_black_frames=0,npc_triggers=0,max_delay_error_s=0.))
                            entry["drives"]+=1
                            entry["section_drives"][section]=entry["section_drives"].get(section,0)+1
                            entry["frames"]+=len(a["action"])
                            dark=int(np.count_nonzero(a["bc_zone"]==3))
                            entry["black_frames"]+=dark
                            if section!="full":entry["cone_focus_black_frames"]+=dark
                            events=d["npc_events"]
                            if len(events):
                                lag=events[:,1]-events[:,0]
                                error=float(np.abs(lag-1.).max())
                                if lag.min()<.999 or (events[:,2]>.01).any(): raise ValueError(f"NPC delay violation in {p}")
                                entry["npc_triggers"]+=len(events)
                                entry["max_delay_error_s"]=max(entry["max_delay_error_s"],error)
            else:
                a,starts=recorded(p,actor.action_scale)
            n=len(a["action"])
            drives[int(i in held)].append(str(p))
            for lo,hi in zip(starts,np.r_[starts[1:],n]):
                if hi-lo>=24:
                    segments[int(i in held)].append((cursor+lo,cursor+hi,new,group))
            views=[]
            with torch.no_grad():
                for off in range(0,n,24):
                    pixels=torch.as_tensor(a["fpv_img"][off:off+24],device="cuda")
                    rgb=actor.preprocessor(torch.stack((pixels,pixels.flip((-1,)))))
                    frames=rgb.flatten(0,1)
                    if spatial_basis is None:
                        v=actor.fpv_encoder(frames)
                    else:
                        v=spatial_basis(actor.fpv_encoder.feature_map(frames))
                    v=v.reshape(2,len(pixels),-1)
                    views.append(v.half().cpu())
            arrays["fpv"].append(torch.cat(views,dim=1))
            for k in ("lidar","action","prev_action","current_speed","yaw_rate"):
                arrays[k].append(torch.from_numpy(a[k].astype(np.float32,copy=False)))
            if args.bright_manifest:
                arrays["bc_zone"].append(torch.from_numpy(a["bc_zone"]))
                arrays["steer_disagreement"].append(torch.from_numpy(a.get("steer_disagreement",np.zeros(n,np.float32))))
            cursor+=n
        print(json.dumps(dict(group=group,frames_cached=cursor)),flush=True)
    result={k:torch.cat(v,dim=int(k=="fpv")).to("cuda") for k,v in arrays.items()}
    (args.run_dir/"bc_split.json").write_text(json.dumps(dict(train=drives[0],validation=drives[1]),indent=2))
    if audit:
        (args.run_dir/"bright_data_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    return result,segments


@torch.no_grad()
def policy_previous_actions(actor, sensors, speed, yaw, initial):
    """Roll out the actor's command history on the recorded observations, without reading future expert actions."""
    hidden=None
    previous=initial
    inputs=[]
    for t in range(sensors.shape[1]):
        inputs.append(previous)
        motion=actor.proprio_actor(actor.proprio_input(speed[:,t],yaw[:,t],previous))
        states,hidden=recurrent(actor.gru_actor,torch.cat((sensors[:,t],motion),-1)[:,None],hidden)
        previous=actor.head(states[:,0])[0].tanh().clamp(-.999,.999)
    return torch.stack(inputs,dim=1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",required=True,type=Path)
    p.add_argument("--prior",type=Path,default=Path("buffers/prior_yawrate_cones_mirror"))
    p.add_argument("--drives",type=int,default=16)
    p.add_argument("--steps",type=int,default=2000)
    p.add_argument("--seed",type=int,default=460)
    p.add_argument("--reference-run",type=Path)
    p.add_argument("--recovery-manifest",action="append",default=[],type=Path)
    p.add_argument("--bright-manifest",action="append",default=[],type=Path)
    p.add_argument("--env-step",type=int,default=54000)
    args=p.parse_args()
    out=args.run_dir
    settings=json.loads((ROOT/"runs/fulllap_proprio_20261202_01/settings.json").read_text())
    torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    no_gain=out/"bc_no_gain.json"
    no_gain.unlink(missing_ok=True)
    from_checkpoint=bool(args.recovery_manifest or args.bright_manifest)
    initial=out/("evaluated_training.pt" if from_checkpoint else "max16_initial.pt")
    actor=load_deploy(out/("evaluated_actor.pt" if from_checkpoint else "max16_initial_actor.pt"),"cuda")
    learner=RLPDLearner(dict(settings["config"],pretrained=False,pool_type="max",pool_bins=16),"cuda",action_scale=actor.action_scale)
    learner.load(initial)
    del actor
    actor=learner.policy
    actor.fpv_encoder.requires_grad_(False).eval()
    a,(training,validation)=cache(args,actor)
    # The failed-state probe showed far smaller steering changes when masking the camera than LiDAR.
    # Learn a new camera readout from the teacher's on-policy corrections, keeping the backbone frozen.
    adapt_camera=any(group.endswith("_policy_approach") for _,_,_,group in training)
    camera_readout=actor.fpv_encoder.spatial_head[-2:] if adapt_camera else None
    if camera_readout is not None:
        camera_readout.requires_grad_(True)
    use_feedback=bool(args.bright_manifest and args.recovery_manifest)
    def prediction(indices,view,augment=False,feedback=False):
        lidar=a["lidar"][indices]
        lidar=torch.where(view[:,:,None].bool(),lidar.flip((-1,)),lidar)
        fpv=a["fpv"][view,indices].float()
        if camera_readout is not None:
            fpv=camera_readout(fpv)
        if augment:
            lidar=(lidar+torch.randn_like(lidar)*(.03/15)).clamp(0,1)
            lidar=lidar.masked_fill(torch.rand_like(lidar)<.05,1.)
            fpv=fpv*(torch.rand(len(fpv),1,1,device="cuda")>=.15)
        b,t=lidar.shape[:2]
        scan=actor.lidar_encoder(lidar.flatten(0,1)).reshape(b,t,-1)
        sign=(1-2*view.float())[:,:,None]
        prev=a["prev_action"][indices].clone()
        prev[...,:1]*=sign
        speed,yaw=a["current_speed"][indices],a["yaw_rate"][indices]*sign
        if feedback:
            prev=policy_previous_actions(actor,torch.cat((fpv,scan),-1),speed,yaw,prev[:,0])
        motion=actor.proprio_input(speed,yaw,prev)
        fused=torch.cat((fpv,scan,actor.proprio_actor(motion)),-1)
        h,_=recurrent(actor.gru_actor,fused)
        mu=actor.head(h)[0].tanh()
        y=a["action"][indices].clone()
        y[...,:1]*=sign
        return mu-y
    # Fixed windows, held out by drive. Compare both histories on identical observations, in both orientations.
    probes=[]
    if use_feedback:
        for lo,hi,_,group in validation:
            for first in np.linspace(lo,hi-24,4,dtype=int):
                for side in (0,1):
                    probes.append((int(first),side))
    @torch.no_grad()
    def evaluate():
        actor.eval()
        errors=defaultdict(list)
        for lo,hi,new,group in validation:
            idx=torch.arange(lo,hi,device="cuda")[None].expand(2,-1)
            err=prediction(idx,torch.arange(2,device="cuda")[:,None])
            errors[group].append(err.abs().mean((0,1)).cpu().numpy())
        score=np.mean([np.mean(v,axis=0) for v in errors.values()],axis=0)
        probe_mae=None
        if use_feedback:
            sums=np.zeros(2)
            for off in range(0,len(probes),32):
                selection=np.asarray(probes[off:off+32])
                ix=torch.as_tensor(selection[:,:1]+np.arange(24),device="cuda")
                view=torch.as_tensor(selection[:,1:],device="cuda")
                delta=prediction(ix,view,feedback=True)[:,8:]
                sums+=delta.abs().sum((0,1)).cpu().numpy()
            probe_mae=(sums/(16*len(probes))).tolist()
        actor.gru_actor.train()
        return score.tolist(),probe_mae
    groups=defaultdict(list)
    for lo,hi,new,group in training:
        groups[group].append((lo,hi))
    current_prefix=None
    buckets=None
    correction_slots={}
    if args.bright_manifest:
        codes=a["bc_zone"].cpu().numpy()
        buckets=windows_by_zone(training,codes,24)
        if any(not bucket for bucket in buckets):raise ValueError("Missing a full-course training section")
    view_probabilities=recovery_view_probabilities(args.recovery_manifest)
    if args.recovery_manifest:
        current_prefix=f"cycle_{json.loads(args.recovery_manifest[-1].read_text())['cycle']}_"
        if buckets is not None:
            correction_slots=cone_correction_slots(buckets,codes,a["steer_disagreement"].cpu().numpy(),current_prefix)
    params=[{"params":actor.lidar_encoder.blocks[:12].parameters(),"lr":.00012},
            {"params":actor.lidar_encoder.blocks[12:].parameters(),"lr":.0004},
            {"params":[*actor.proprio_actor.parameters(),*actor.gru_actor.parameters(),*actor.head.parameters()],"lr":.00045}]
    opt=torch.optim.Adam(params)
    if camera_readout is not None:
        opt.add_param_group(dict(params=camera_readout.parameters(),lr=.00008))
    def selection_score(mae,feedback_mae):
        regular=mae[0]+.5*mae[1]
        return regular if feedback_mae is None else .5*(regular+feedback_mae[0]+.5*feedback_mae[1])
    initial_error,initial_feedback=evaluate()
    best=selection_score(initial_error,initial_feedback)
    best_step=0
    print(json.dumps(dict(step=0,holdout_mae=initial_error)),flush=True)
    for step in range(1,args.steps+1):
        starts=[]; left=[]; flip_prob=[]
        for b in range(24):
            if b in correction_slots:
                group, table, cdf=correction_slots[b]
                first,lo=table[np.searchsorted(cdf,rng.random(),side="right")]
                starts.append(first);left.append(lo);flip_prob.append(view_probabilities.get(group,.5))
                continue
            if buckets is not None:
                bucket=buckets[BC_SLOTS[b]]
                choices=list(bucket)
                if current_prefix and b%2:
                    choices=[g for g in choices if g.startswith(current_prefix)] or choices
                group=rng.choice(choices)
                table=bucket[group]
                first,lo=table[rng.integers(len(table))]
                starts.append(first);left.append(lo);flip_prob.append(view_probabilities.get(group,.5))
                continue
            if current_prefix:
                choices=[g for g in groups if g.startswith(current_prefix)==bool(b%2)]
            elif args.bright_manifest:
                choices=list(groups)
            else:
                choices=[g for g in groups if g.startswith("new_")==bool(b%2)]
            group=rng.choice(choices)
            spans=groups[group]
            flip_prob.append(view_probabilities.get(group,.5))
            lo,hi=spans[rng.integers(len(spans))]
            first=lo if rng.random()<.2 else rng.integers(lo,hi-24+1)
            starts.append(first);left.append(lo)
        idx=torch.as_tensor(np.array(starts)[:,None]+np.arange(24),device="cuda")
        if view_probabilities:
            view=torch.as_tensor((rng.random(len(starts))<flip_prob).astype(np.int64),device="cuda")[:,None]
        else:
            view=torch.randint(2,(len(starts),1),device="cuda")
        valid=torch.as_tensor((np.array(starts)==left)[:,None]|(np.arange(24)>=6),device="cuda")
        delta=prediction(idx,view,True,feedback=use_feedback and step%2==0)
        error=(delta.square()*delta.new_tensor([1.,.5])).sum(-1)
        if buckets is not None:
            valid=valid & (a["bc_zone"][idx]==torch.as_tensor(BC_SLOTS,device="cuda")[:,None])
            loss=((error*valid).sum(1)/valid.sum(1).clamp_min(1)).mean()
        else:
            loss=error[valid].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),10,error_if_nonfinite=True)
        opt.step()
        if step in (900,1600):
            for pg in opt.param_groups: pg["lr"]*=.45
        if step%100==0 or step==args.steps:
            err,feedback_mae=evaluate()
            score=selection_score(err,feedback_mae)
            print(json.dumps(dict(step=step,holdout_mae=err,loss=loss.item())),flush=True)
            if score<best:
                best,best_step=score,step
                learner.export(out/"expert_bc_actor.pt")
                learner.save(out/"expert_bc_training.pt")
                (out/"bc_selection.json").write_text(json.dumps(dict(step=step,holdout_mae=err,
                     before_mae=initial_error,initial_sha256=file_sha256(initial),
                     actor_sha256=file_sha256(out/"expert_bc_actor.pt"),loss="expert steer MSE + 0.5 speed MSE",
                     pool="max/16",env_step=args.env_step,utd_steps=learner.total_utd_steps,
                     recovery_view_probabilities=view_probabilities,feedback_rollout_fraction=.5 if use_feedback else 0.,
                     reserved_cone_correction_slots=sorted(correction_slots),
                     camera_readout_lr=.00008 if adapt_camera else 0.,
                     self_fed_holdout_mae=feedback_mae,initial_self_fed_mae=initial_feedback,
                     bright_bc_slots=BC_SLOTS if buckets is not None else None),indent=2))
    if not best_step:
        no_gain.write_text(json.dumps(dict(seed=args.seed,before_mae=initial_error,steps=args.steps,
                                           initial_sha256=file_sha256(initial))),encoding="utf-8")
        raise RuntimeError("Validation did not improve")
    print(json.dumps(dict(complete=True,selected_step=best_step)),flush=True)


if __name__=="__main__":
    main()
