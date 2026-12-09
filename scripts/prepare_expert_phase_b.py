"""Prepare an independent online run from a verified max/16 map-expert BC checkpoint."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rlpd_core import anchor, stage2
from rlpd_core.config import load_config
from rlpd_core.learner import RLPDLearner
from rlpd_core.observations import ActionScale
from rlpd_core.replay import ReplayBuffer, mixed_batch
from rlpd_core.rewards import file_sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf-8")
    tmp.replace(path)


def prepare(run):
    parent=ROOT/"runs/fulllap_proprio_20261202_01"
    lineage=read(run/"lineage.json")
    selected=read(run/"bc_selection.json")
    gate=read(run/"expert_bc_gate_054000.json")
    if not (gate["sha256"]==selected["actor_sha256"]==file_sha256(run/"expert_bc_actor.pt")
            and gate["gate_passed"] and len(gate["drives"])==10 and gate["passed"]>=5):
        raise ValueError("Require a passing 10-drive gate for these exact weights")
    if (run/"progress.json").exists():
        raise FileExistsError("This branch already has committed progress")
    original_progress=read(parent/"progress.json")
    if original_progress["env_step"]!=lineage["env_step"] or original_progress["online_rows"]!=54000:
        raise ValueError("Source replay advanced beyond fork point")
    if not (run/"online").exists():
        # The child must own every writable memmap. A failed copy is safely repeatable.
        tmp=run/"online.copying"
        shutil.copytree(parent/"online",tmp,dirs_exist_ok=True)
        if read(parent/"progress.json")!=original_progress:
            raise ValueError("Source run changed during copy")
        for f in (parent/"online").iterdir():
            if f.is_file() and f.stat().st_size!=(tmp/f.name).stat().st_size:
                raise OSError(f"Incomplete replay copy: {f}")
        tmp.rename(run/"online")
    online=ReplayBuffer.open(run/"online")
    offline=ReplayBuffer.open(ROOT/"buffers/prior_yawrate_cones_mirror")
    if (online.total,online.capacity,len(offline))!=(54000,80000,74758):
        raise ValueError("Unexpected forked replay size")
    cfg=load_config()
    stage=stage2.load_stage2(ROOT/"config/rlpd_stage4_zigzag_path.yaml")
    opts=anchor.load_anchor(ROOT/"config/rlpd_stage2_bc_anchor.yaml")
    for b,name in [(online,"online"),(offline,"offline")]:
        stage2.check_buffer_weights(b.path,stage.reward,name,stage.targets,stage.path,stage.slow)
    settings=read(parent/"settings.json")
    settings["arguments"]["run_dir"]=str(run)
    settings["arguments"]["offline"]=str(offline.path)
    settings["expert_bc"]=dict(source=selected,gate=str(run/"expert_bc_gate_054000.json"),lineage=lineage)
    write(run/"settings.json",settings)
    model=RLPDLearner(dict(settings["config"],pretrained=False,pool_type="max",pool_bins=16),"cuda",
                      action_scale=ActionScale(**settings["offline"]["contract"]["action_bounds"]))
    checkpoints=run/"checkpoints";checkpoints.mkdir(exist_ok=True)
    warm_ckpt=checkpoints/"expert_bc_critic_warmup.pt"
    model.load(warm_ckpt if warm_ckpt.exists() else run/"expert_bc_training.pt")
    initial_warm=torch.load(run/"expert_bc_training.pt",weights_only=True,map_location="cpu",mmap=True)["warmup_steps"]
    completed=model.warmup_steps-initial_warm
    total=opts.transition["fallback_critic_warmup_steps"]
    if not 0<=completed<=total:
        raise ValueError("Invalid warm-up checkpoint")
    model.set_alpha(opts.phase_b["alpha_init"])
    model.configure_robustness(opts.robustness)
    for first in range(completed,total,100):
        rng=np.random.default_rng([42,54000,first])
        torch.manual_seed(42+first)
        def sample():
            return mixed_batch(offline,online,cfg.batch_size,cfg.seq_len,cfg.burn_in_len,rng)
        count=min(100,total-first)
        last=stage2.critic_warmup(model,sample,count)
        model.save(warm_ckpt)
        print(json.dumps(dict(critic_warmup=first+count,of=total,env_step=54000,loss=last["critic_loss"])),flush=True)
    model.reset_actor_optimizer()
    model.save(run/"training.pt");model.export(run/"deploy_actor.pt")
    # Critic-only calibration must not change any deployed actor tensor.
    deployed=torch.load(run/"deploy_actor.pt",weights_only=True,map_location="cpu")["actor"]
    approved=torch.load(run/"expert_bc_actor.pt",weights_only=True,map_location="cpu")["actor"]
    if not all(torch.equal(v,deployed[k]) for k,v in approved.items()):
        raise RuntimeError("Warm-up changed the evaluated actor")
    shutil.copy2(parent/"stage2_state.json",run/"stage2_state.json")
    for name in ("layout_changes.json","drive_starts.jsonl"):
        shutil.copy2(parent/name,run/name)
    for name in ("pre_lidar_pool_upgrade.pt","stage2_pre_bc_anchor.pt"):
        anchor.backup_once(parent/"checkpoints"/name,checkpoints/name)
    state=dict(version=1,config=opts.as_dict(),began_at_step=54000,backup=str(checkpoints/"stage2_pre_bc_anchor.pt"),
               phase_a=dict(done=True,method="offline map-expert BC",checkpoint=str(run/"expert_bc_training.pt"),
                            pool_type="max",pool_bins=16,selected_step=selected["step"],steps=2000),
               gate=dict(at_step=54000,pass_rate=gate["passed"]/10,passed_drives=gate["passed"],drives=10,
                         passed=True,needed=.5,by_kind=gate["by_kind"],actor_sha256=gate["sha256"]),
               critic_calibration=dict(steps=total,checkpoint=str(warm_ckpt)),phase_b=None)
    anchor.write_state(run,state)
    write(run/"progress.json",dict(original_progress,utd_steps=model.total_utd_steps))
    print(json.dumps(dict(ready_for_online=True,env_step=54000,next_step=54001,target=64000,
                          replay_rows=len(online),source_actor_verified=True)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    prepare(p.parse_args().run_dir)
