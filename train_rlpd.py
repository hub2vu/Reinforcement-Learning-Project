"""Collect from a lockstep Unity bridge and update SAC using cached prior data."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from rlpd_core.bev import FrozenBEV
from rlpd_core.config import DEFAULT_CONFIG, load_config
from rlpd_core import anchor as anchoring
from rlpd_core import cones as coning
from rlpd_core import focus as focusing
from rlpd_core import look as looking
from rlpd_core import mirror as mirroring
from rlpd_core.learner import RLPDLearner
from rlpd_core.observations import ActionScale
from rlpd_core import stage2 as staging
from rlpd_core.replay import NoValidSequence, ReplayBuffer, TrackLog, mixed_batch
from rlpd_core.rewards import DEFAULT_WEIGHTS, Centerline, bundled_track, replay_contract, file_sha256
from rlpd_core.spawn import Spawner, load_spawns, pose_at
from rlpd_core.zones import SpeedTargets
from rlpd_core.unity_env import StallCounter, UnityEnv

PROGRESS = "progress.json"
STOP = "STOP"
STARTS = "drive_starts.jsonl"


def check_contract(args, cfg, weights=DEFAULT_WEIGHTS):
    recorded = json.loads((args.offline / "contract.json").read_text(encoding="utf-8"))
    scale = ActionScale(**recorded["action_bounds"])
    track = args.centerline or bundled_track(args.scenario)
    expected = replay_contract(args.bev_checkpoint, scale, {args.scenario: track},
                               cfg.exclude_red_light_stops, args.offtrack_m, weights)
    for key, value in expected.items():
        actual = recorded.get(key)
        if key == "centerlines":
            if not isinstance(actual, dict) or not actual:
                raise ValueError("Offline replay is missing its centerline manifest")
            # Prior drives may come from different courses. When both sources
            # use this course, its coordinate reference must be identical.
            if args.scenario not in actual:
                continue
            actual = {args.scenario: actual[args.scenario]}
        if actual != value:
            raise ValueError(f"Offline and online {key} differ. Check the conversion inputs.")
    return scale, Centerline.from_csv(track)


def _write_json(path, payload):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def check_resume(args, settings):
    """Saved progress of args.run_dir, after checking that it is this experiment.

    The comparison is by content (configuration, prior-data rows and contract, course), so a run can be
    continued from another working directory or on another machine.
    """
    run_dir = args.run_dir
    missing = [name for name in ("settings.json", PROGRESS, "training.pt", "online/replay.json")
               if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot continue {run_dir}: missing {', '.join(missing)}")
    saved = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    offline_before = None
    for section in ("config", "offline"):
        before, now = saved.get(section) or {}, settings[section]
        if before != now:
            if section == "offline" and getattr(args, "offline_changed", False):
                offline_before = before
                continue
            changed = sorted(k for k in before.keys() | now.keys() if before.get(k) != now.get(k))
            raise ValueError(f"Cannot continue {run_dir}: {section} differs from the saved run ({', '.join(changed)})"
                             + ("; add --offline-changed if drives were added to the offline buffer on purpose"
                                if section == "offline" else ""))
    for key in ("scenario", "offtrack_m", "episode_steps"):
        if saved["arguments"].get(key) != settings["arguments"][key]:
            raise ValueError(f"Cannot continue {run_dir}: --{key.replace('_', '-')} was "
                             f"{saved['arguments'].get(key)!r}, now {settings['arguments'][key]!r}")
    if saved.get("stage2") != settings.get("stage2"):
        raise ValueError(f"Cannot continue {run_dir}: " + (
            "it is in stage 2, continue it with --stage2 and the stage file it was changed with"
            if saved.get("stage2") else "it has not been changed to this stage (scripts/stage2_transition.py)"))
    progress = json.loads((run_dir / PROGRESS).read_text(encoding="utf-8"))
    if progress.get("version") != 1:
        raise ValueError(f"Cannot continue {run_dir}: unknown {PROGRESS} version")
    if offline_before is not None:
        progress["offline_before"] = offline_before
    return progress


@torch.inference_mode()
def select_action(policy, obs, hidden, device):
    inputs = [torch.as_tensor(obs[k], device=device).unsqueeze(0)
              for k in ("fpv_img", "lidar", "current_speed", "yaw_rate", "prev_action")]
    action, hidden = policy(*inputs, hidden=hidden, deterministic=False)
    return action[0].clamp(-0.999, 0.999).cpu().numpy(), hidden


def evaluation_picture(shots, step):
    """After the first drive of an evaluation: the Unity window as it stands, for the board (never fatal)."""
    def after_drive(index, result):
        if index:
            return
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
            import watch_milestones
            time.sleep(0.15)
            size = watch_milestones.take(shots, f"evaluation_{step:06d}", (0.169, 0.067, 0.839, 0.639), (1458, 2518))
            after_drive.picture = None if size is None else dict(file=f"evaluation_{step:06d}.jpg", size=list(size),
                                                                 drive=1)
        except Exception as error:
            print(json.dumps(dict(evaluation_picture_failed=repr(error))), flush=True)
    after_drive.picture = None
    return after_drive


def run(args):
    cfg = load_config(args.config)
    phase_only = bool(getattr(args, "bc_anchor", None) and getattr(args, "stop_after_phase_a", False))
    resume = bool(getattr(args, "resume", False))
    stage = staging.load_stage2(args.stage2) if getattr(args, "stage2", None) else None
    state = None
    steps_given = getattr(args, "steps", None) is not None
    if stage is not None:
        if not resume:
            raise ValueError("--stage2 continues the run of the stage before: add --resume")
        state = staging.read_state(args.run_dir)
        if state is None:
            raise FileNotFoundError(f"{args.run_dir} has not been changed to stage 2: run scripts/stage2_transition.py")
        if state["config"] != stage.as_dict():
            raise ValueError(f"{args.stage2} differs from the stage file this run was changed with")
        if getattr(args, "steps", None) is None:
            args.steps = state["total_env_steps"]
    if getattr(args, "steps", None) is None:
        raise ValueError("--steps is required")
    weights = stage.reward if stage is not None else DEFAULT_WEIGHTS
    if min(args.steps, args.save_every, args.log_every) <= 0:
        raise ValueError("Steps and reporting intervals must be positive")
    offline = ReplayBuffer.open(args.offline)
    if offline.priv_dim != cfg.priv_dim:
        raise ValueError("priv_dim must match the offline buffer")
    targets = stage.targets if stage is not None else None
    zone_path = stage.path if stage is not None else None
    zone_slow = stage.slow if stage is not None else None
    staging.check_buffer_weights(args.offline, weights, "offline", targets, zone_path, zone_slow)
    settings = dict(config=asdict(cfg), arguments={k: str(v) if isinstance(v, Path) else v
                                                   for k, v in vars(args).items()},
                    offline=dict(rows=len(offline), contract=json.loads(
                        (args.offline / "contract.json").read_text(encoding="utf-8"))))
    if stage is not None:
        settings["stage2"] = stage.as_dict()
    if resume:
        progress = check_resume(args, settings)
        # A continued run starts a fresh episode: its number must differ from the one that was cut.
        start, episode = int(progress["env_step"]), int(progress["episode"]) + 1
        resumed_at = [*progress.get("resumed_at", []), start]
    elif args.run_dir.exists():
        raise FileExistsError(f"Choose a new run directory, or continue this one with --resume: {args.run_dir}")
    else:
        start, episode, resumed_at = 0, 0, []
    # A continued run must not replay the random numbers of its first part.
    rng = np.random.default_rng([args.seed, start] if start else args.seed)
    torch.manual_seed(args.seed + start)
    offline.sample_indices(1, cfg.seq_len, cfg.burn_in_len, rng)
    scale, track = check_contract(args, cfg, weights)
    teacher = None if phase_only else FrozenBEV(args.bev_checkpoint).to(args.device)
    # The saved weights replace the initial ones, so a continued run does not fetch the pretrained backbone.
    latest = args.run_dir / "training.pt"
    learner_cfg = cfg
    if resume:
        # Deployment and ordinary resume also recognize an upgraded model without changing base settings.json.
        meta = torch.load(latest, map_location="cpu", mmap=True, weights_only=True)["architecture"]
        learner_cfg = dict(asdict(cfg), pretrained=False, pool_type=meta.get("pool_type", "avg"),
                           pool_bins=meta.get("pool_bins", 8))
    learner = RLPDLearner(learner_cfg, args.device, action_scale=scale)
    # First start of stage 2: the weights of stage 1 with new optimizers, then the critic warm-up below.
    warm = stage is not None and not state["warmup_done"]
    if warm:
        if start != state["stage1_env_step"]:
            raise ValueError(f"The run is at step {start}, the change of stage was made at {state['stage1_env_step']}")
        learner.load(args.run_dir / stage.transition.resume_ckpt_path, optimizers=not stage.transition.reset_optimizers)
    elif resume:
        learner.load(args.run_dir / "training.pt")
    # --bc-anchor: the actor is anchored to the actions of the offline data (rlpd_core/anchor.py). Phase A (offline
    # refinement, then drives through the zigzag) on the first call, phase B (online, Q-filtered) from then on.
    anchor_file = getattr(args, "bc_anchor", None)
    anchor = anchor_state = actuators = None
    if anchor_file:
        if not resume or stage is None or warm:
            raise ValueError("--bc-anchor goes on with a run that is in a stage, after its warm-up: add --resume and --stage2")
        anchor = anchoring.load_anchor(anchor_file)
        if not (args.run_dir / anchor.transition["resume_ckpt_path"]).is_file():
            raise FileNotFoundError(args.run_dir / anchor.transition["resume_ckpt_path"])
        anchor_state = anchoring.read_state(args.run_dir)
        if anchor.upgrade is not None and learner.policy.architecture["pool_bins"] == 8:
            pre_lidar = args.run_dir / anchor.upgrade["backup_ckpt_path"]
            if anchor_state is None or not pre_lidar.exists():
                anchoring.backup_once(latest, pre_lidar)
        if anchor_state is None:
            anchor_state = anchoring.begin(args.run_dir, anchor, start)
        else:
            # what may be changed after a failed phase A: the fallback checkpoint and the pass rate asked for
            free = lambda c: {k: {x: y for x, y in v.items() if x not in ("fallback_bc_ckpt_path", "pass_rate", "not_yet")}
                              for k, v in c.items()}
            if free(anchor_state["config"]) != free(anchor.as_dict()):
                raise ValueError(f"{anchor_file} differs from the anchor file this run was changed with")
            anchor_state["config"] = anchor.as_dict()
        if not anchor_state["phase_a"]["done"]:
            if start != anchor_state["began_at_step"]:
                raise ValueError(f"The run is at step {start}, the BC anchor began at {anchor_state['began_at_step']}")
            marker = anchor_state.get("pre_phase_a_realign")
            # A fresh constructor is needed when recovering from an interruption between model/state saves.
            source = args.run_dir / (marker["checkpoint"] if marker else anchor.transition["backup_ckpt_path"])
            src_arch = torch.load(source, weights_only=True, map_location="cpu", mmap=True)["architecture"]
            source_pool = dict(pool_type=src_arch.get("pool_type","avg"), pool_bins=src_arch.get("pool_bins",8))
            if any(learner.policy.architecture[k] != v for k,v in source_pool.items()):
                learner = RLPDLearner(dict(asdict(cfg), pretrained=False, **source_pool), args.device, action_scale=scale)
            learner.load(source)
        if anchor.randomization["enabled"]:
            actuators = anchoring.Actuators(anchor.randomization, [args.seed, start, 4])
    stall = (StallCounter(stage.stall.speed_threshold_mps, stage.stall.max_consecutive_steps, stage.stall.penalty)
             if stage is not None and stage.stall.enabled else None)
    speed_targets = None if targets is None and zone_path is None and zone_slow is None else SpeedTargets.for_centerline(
        args.centerline or bundled_track(args.scenario), targets, track.length, zone_path, zone_slow)
    env = None if phase_only else UnityEnv(track, action_scale=scale, priv_dim=cfg.priv_dim, host=args.host, port=args.port,
                   max_steps=args.episode_steps, offtrack_m=args.offtrack_m,
                   exclude_red_light_stops=cfg.exclude_red_light_stops,
                   scenario=args.scenario, reward_weights=weights, stall=stall, speed_targets=speed_targets)
    layout_rng=np.random.default_rng([args.seed,start,141])
    if env is not None and getattr(args,"bright_widths",False):
        from rlpd_core.course_layouts import load_route
        env.layout_tracks={(wide,physical):load_route(args.run_dir/"tracks",wide,physical,stage)
                           for wide in (False,True) for physical in (False,True)}
        env.layout_tracks.update({(wide,physical,True):load_route(args.run_dir/"tracks",wide,physical,stage,True)
                                  for wide in (False,True) for physical in (False,True)})
    online = track_log = None
    # --spawns: part of the new drives begin at another place of the track (evaluations never do).
    spawn_file = getattr(args, "spawns", None)
    if anchor is not None and spawn_file is None and not getattr(args,"bright_widths",False):
        spawn_file = Path(__file__).resolve().parent / "config/spawn_zigzag_anchor.yaml"
    entries = load_spawns(spawn_file) if spawn_file and not phase_only else []
    if anchor is not None and entries:
        d = anchor.randomization
        entries = [replace(s, probability=d["zigzag_spawn_prob"], lateral_jitter_m=d["spawn_lat_jitter_m"],
                           yaw_jitter_deg=d["spawn_yaw_jitter_deg"]) if s.name == "zigzag_entry" else s for s in entries]
    spawner = Spawner(entries, track, [args.seed, start, 1]) if entries else None
    starts = []
    # --demo-focus: for this call, lean on the demonstrations that were added to the offline buffer (rlpd_core/focus.py)
    focus_file = getattr(args, "demo_focus", None)
    focus = demo = checked = None
    if focus_file:
        focus = focusing.load_focus(focus_file)
        if focus.share > 0:
            demo = (*focusing.demo_rows(args.offline, focus.source), focusing.sequences(focus, cfg.batch_size // 2))
        learner.demo_bc = focus.bc_coef
        if anchor is not None and focus.bc_coef > 0:
            raise ValueError("--bc-anchor is the imitation term of the actor: give a focus file with bc_coef 0")
        if focus.check_every and not phase_only:
            checked = next((s for s in spawner.spawns if s.pass_route_s is not None), None) if spawner else None
            if checked is None:
                raise ValueError("the checks of --demo-focus drive from a spawn with pass_route_s: give --spawns")
    # the spawn before the section, for phase A's drives through the zigzag
    gate_spawn = next((s for s in spawner.spawns if s.pass_route_s is not None), None) if spawner else None
    user_advanced = bool(anchor_state and (anchor_state.get("gate") or {}).get("user_requested_phase_b"))
    if (anchor is not None and not phase_only and gate_spawn is None and anchor.phase_a["eval_after_refine"]
            and not user_advanced and not (anchor_state.get("gate") or {}).get("passed")):
        raise ValueError("phase A of --bc-anchor drives from a spawn with pass_route_s: give --spawns")
    looks = None if focus is None else focus.look_tests
    # A process that was killed in the middle of such test drives left the other look in the simulator's settings.
    put_back = looking.restore_interrupted(args.run_dir / looking.NOTE) if args.run_dir.is_dir() and not phase_only else None
    if put_back is not None:
        print(json.dumps(dict(look_put_back=put_back)), flush=True)
    # --looks: a share of the training drives is driven with another look of the simulator (a brighter road ...).
    looks_file = getattr(args, "looks", None)
    dressing = None
    if looks_file and not phase_only:
        wanted = looking.load_training_looks(looks_file)
        dressing = looking.TrainingLooks(wanted["settings"], wanted["looks"], wanted["probability"], [args.seed, start, 2],
                                         note=args.run_dir / looking.NOTE if args.run_dir.is_dir() else None)
    # --mirror: a share of the drives with the map mirrored for the learner, and / or with the zigzag's cones
    # mirrored in the simulator (rlpd_core/mirror.py). A killed process may have left the cones mirrored.
    if not phase_only and args.run_dir.is_dir() and coning.restore_interrupted(args.run_dir / coning.NOTE):
        print(json.dumps(dict(cones_put_back=True)), flush=True)
    mirror_file = getattr(args, "mirror", None)
    plan = worlds = offline_mirror = None
    tracks = {False: (track, speed_targets)}
    track_names = {False: Path(args.centerline or bundled_track(args.scenario)).stem}
    if mirror_file:
        plan = mirroring.load_mirror(mirror_file)
        layouts = None
        if plan.cones is not None and not phase_only:
            other = Centerline.from_csv(plan.cones["centerline"])
            if other.closed != track.closed or abs(other.length - track.length) > 0.5:
                raise ValueError(f"{plan.cones['centerline']} is not the same course as the run's centerline")
            for s in (spawner.spawns if spawner is not None else []):
                # a start pose is drawn on the run's centerline: it must be the same place on the other one
                for edge in (s.route_s - s.jitter_m, s.route_s + s.jitter_m):
                    if np.hypot(*np.subtract(pose_at(track, edge)[:2], pose_at(other, edge)[:2])) > 0.05:
                        raise ValueError(f"spawn {s.name}: the two cone layouts have different lines at {edge:.2f} m")
            tracks[True] = (other, None if speed_targets is None else SpeedTargets.for_centerline(
                plan.cones["centerline"], targets, other.length, zone_path, zone_slow))
            track_names[True] = Path(plan.cones["centerline"]).stem
            layouts = coning.ConeLayouts(plan.cones["settings"],
                                         note=args.run_dir / coning.NOTE if args.run_dir.is_dir() else None)
        if not phase_only:
            worlds = mirroring.Worlds(plan, env, tracks, layouts, [args.seed, start, 3])
        if plan.map:
            offline_mirror = (plan.map, mirroring.open_embeddings(args.offline, len(offline)))

    cone_segment_length=None

    def begin_drive(step, seed=None):
        """Reset for the next sequence. A new drive (not the going on after a red light) is noted in STARTS."""
        nonlocal cone_segment_length
        new = seed is not None or not env.continues
        use_spawn = anchor is None or (anchor.randomization["enabled"] and anchor_state["phase_b"] is not None)
        spawn = spawner.draw() if spawner is not None and new and use_spawn else None
        if dressing is not None and new:
            dressing.use(dressing.draw())
        options = dict(spawn=spawn) if spawn else {}
        if worlds is not None and new:
            options.update(worlds.use(**worlds.draw()))
        if getattr(args,"bright_widths",False) and new:
            options["wide_cones"]=bool(layout_rng.integers(2))
            options["reverse_route"]=bool(layout_rng.integers(2))
            layout_key=(options["wide_cones"],options["physical_cone_mirror"])
            local_track,local_zones=env.layout_tracks[(*layout_key,True) if options["reverse_route"] else layout_key]
            draw=layout_rng.random()
            cone_segment_length=None
            if draw<.8:
                section="cones" if draw<.4 else "cone corridor"
                lo,hi=next((a,b) for a,b,n in local_zones.zones.rows if n==section)
                along=lo-layout_rng.uniform(.8,2.1)
                x,y,h=pose_at(local_track,along)
                side=layout_rng.uniform(-anchor.randomization["spawn_lat_jitter_m"],anchor.randomization["spawn_lat_jitter_m"])
                turn=layout_rng.uniform(-anchor.randomization["spawn_yaw_jitter_deg"],anchor.randomization["spawn_yaw_jitter_deg"])
                spawn=dict(name=section,x=x-side*np.sin(h),y=y+side*np.cos(h),yaw=h+np.deg2rad(turn),
                           route_s=along,pass_route_s=hi+.06,lateral_m=side,yaw_deg=turn)
                options["spawn"]=spawn
                cone_segment_length=hi+.06-along
        if actuators is not None and new and anchor_state["phase_b"] is not None:
            options["actuation"] = actuators.draw()
        obs, info = env.reset(seed=seed, options=options or None)
        if info.get("hard_reset"):
            used = spawn if spawn is not None and info.get("spawn") == spawn["name"] else None
            cones_mirrored = worlds is not None and worlds.current["cones"]
            track_id = track_names[cones_mirrored]
            track_source = {}
            if getattr(args,"bright_widths",False):
                from rlpd_core.course_layouts import stem
                reference = stem(args.run_dir/"tracks",env.wide_cones,cones_mirrored,env.reverse_route).with_suffix(".csv")
                track_id = reference.stem
                track_source["track_file"] = str(reference.resolve())
            starts.append(dict(row=0 if online is None else online.total, env_step=step, episode=episode,
                               spawn=None if used is None else used["name"], route_s=round(info["route_s"], 3),
                               pass_route_s=None if used is None else used["pass_route_s"],
                               **({} if dressing is None else {"look": dressing.current}),
                               **({} if worlds is None else worlds.current),
                               **({k: used[k] for k in ("lateral_m", "yaw_deg") if used and k in used}),
                               **({"actuation": options["actuation"].describe()} if "actuation" in options else {}),
                               **({"reset_dr": info.get("reset_dr")} if "actuation" in options else {}),
                               **({"wide_cones":env.wide_cones,"reverse_route":env.reverse_route,
                                   "npc_disabled":env.reverse_route,"signal_ignored":env.reverse_route}
                                  if getattr(args,"bright_widths",False) else {}),
                               # the centerline this drive is judged by (a later change of the rules by zone needs it)
                               track=track_id, **track_source,
                               time=time.strftime("%Y-%m-%d %H:%M:%S")))
        write_starts()
        return obs

    def write_starts():
        if starts and args.run_dir.is_dir():
            with open(args.run_dir / STARTS, "a", encoding="utf-8") as file:
                file.writelines(json.dumps(record) + "\n" for record in starts)
            starts.clear()

    writer = None
    if anchor_file and getattr(args, "tensorboard", False):
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(args.run_dir / "tensorboard"))

    def say(message):
        print(json.dumps(message), flush=True)
        if writer is not None:
            for key, value in message.items():
                if key.startswith("actor/"):
                    writer.add_scalar(key, value, learner.total_utd_steps)

    try:
        def sample():
            return mixed_batch(offline, online, cfg.batch_size, cfg.seq_len, cfg.burn_in_len, rng, demo, offline_mirror)

        def note_focus(step):
            """settings.json keeps when the demo focus was turned on, changed and turned off; the mirroring too."""
            path = args.run_dir / "settings.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            log = saved.get("demo_focus_log", [])
            now = None if focus is None else focusing.describe(focus, demo)
            changed = now != (log[-1]["focus"] if log else None)
            if changed:
                saved["demo_focus_log"] = [*log, dict(env_step=step, focus=now, time=time.strftime("%Y-%m-%d %H:%M:%S"))]
            log = saved.get("mirror_log", [])
            mirrored = None if plan is None else dict(map=plan.map, cones=plan.cones)
            if mirrored != (log[-1]["mirror"] if log else None):
                saved["mirror_log"] = [*log, dict(env_step=step, mirror=mirrored, time=time.strftime("%Y-%m-%d %H:%M:%S"))]
                changed = True
            if changed:
                _write_json(path, saved)
            if now is not None:
                say(dict(demo_focus=now))
            if mirrored is not None:
                say(dict(mirror=mirrored))
            if anchor is None:
                note_anchor(step)

        def note_anchor(step):
            """settings.json keeps when the BC anchor's term of the actor loss was set, changed and taken away."""
            path = args.run_dir / "settings.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            log = saved.get("bc_anchor_log", [])
            now = None if anchor is None else dict(term=asdict(learner.anchor), alpha_max=learner.alpha_max,
                                                   randomization=anchor.randomization if actuators is not None else None)
            if now != (log[-1]["bc_anchor"] if log else None):
                saved["bc_anchor_log"] = [*log, dict(env_step=step, bc_anchor=now, time=time.strftime("%Y-%m-%d %H:%M:%S"))]
                _write_json(path, saved)

        # the zigzag is also measured in the checks when the stage has zones: off the line, room to the cones
        watch = None
        watches = {}
        if focus is not None and speed_targets is not None:
            watch = dict(zones=speed_targets.zones, zone="cones",
                         cones=focusing.load_cones(focus.cones_map) if focus.cones_map else None)
            watches[False] = watch
            if True in tracks:
                there = plan.cones.get("cones_map")
                watches[True] = dict(zones=tracks[True][1].zones, zone="cones",
                                     cones=focusing.load_cones(there) if there else None)

        def kind_of_drive(index):
            """Evaluations and checks go through the kinds of drive in turn (map mirrored or not, cones mirrored
            or not): puts the kind of drive `index` in place."""
            if dressing is not None and dressing.probability==1.0:
                # Preserve the bright-only run's domain in its intermediate evaluations too.
                names=[entry["name"] for entry in dressing.looks]
                dressing.use(names[(index//4 if index<8 else index-8)%len(names)])
            made = worlds.setup(index)
            if getattr(args,"bright_widths",False):
                made["options"]["wide_cones"]=bool((index//2)%2)
                made["options"]["reverse_route"]=bool(index%2)
            if watches:
                made["watch"] = watches[made["world"]["cones"]]
            return made

        in_turn = kind_of_drive if worlds is not None else None

        def spawn_check(step):
            """Drives without exploration from the spawn, with the weights just saved: how many pass the section."""
            poses = focusing.check_poses(checked, track, focus.check_drives)
            result = focusing.spawn_check(learner.policy, env, scale, poses, args.device, seed=args.seed + 200000 + step,
                                          watch=watch, setup=in_turn)
            result.update(run=args.run_dir.name, actor="deploy_actor.pt", at_step=step,
                          time=time.strftime("%Y-%m-%d %H:%M:%S"))
            folder = args.run_dir / "evaluations"
            folder.mkdir(exist_ok=True)
            _write_json(folder / f"spawn_check_{step:06d}.json", result)
            say(dict(spawn_check_at_env_step=step, passed=result["passed"], of=focus.check_drives,
                     **{k: result[k] for k in ("crashes", "stalls", "step_limits", "mean_reached_route_s", "mean_speed")},
                     **({"in_zone": result["in_zone"]} if "in_zone" in result else {}),
                     **({"by_kind": result["by_kind"]} if "by_kind" in result else {})))
            return result["passed"]

        def look_tests(step):
            """The check's drives again with other looks of the simulator (a brighter road ...). Only looked at:
            nothing is learned from them, and the look of the training is back before this returns. They are
            driven in the scene as it is: nothing mirrored."""
            if worlds is not None:
                worlds.use()
            poses = focusing.check_poses(checked, track, looks["drives"])
            path = args.run_dir / "evaluations" / f"spawn_check_{step:06d}.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            record["looks"] = {}
            for case in looks["looks"]:
                values = {k: v for k, v in case.items() if k != "name"}
                with looking.applied(looks["settings"], values, note=args.run_dir / looking.NOTE) as seen:
                    result = focusing.spawn_check(learner.policy, env, scale, poses, args.device,
                                                  seed=args.seed + 300000 + step, watch=watch)
                result.update(look=values, look_seen_by_unity=seen)
                record["looks"][case["name"]] = result
                say(dict(look_test_at_env_step=step, look=case["name"], passed=result["passed"], of=looks["drives"],
                         look_seen_by_unity=seen,
                         **{k: result[k] for k in ("crashes", "stalls", "step_limits", "mean_reached_route_s", "mean_speed")}))
            _write_json(path, record)

        def checkpoint(step):
            online.flush()
            write_starts()
            if track_log is not None:
                track_log.flush()
            learner.save(args.run_dir / "training.pt")
            learner.export(args.run_dir / "deploy_actor.pt")
            offline_only = resume and step == start and anchor is not None
            _write_json(args.run_dir / PROGRESS, dict(version=1, env_step=step,
                                                      episode=progress["episode"] if offline_only else episode,
                                                      online_rows=online.total, utd_steps=learner.total_utd_steps,
                                                      resumed_at=progress.get("resumed_at", []) if offline_only else resumed_at))

        if resume:
            online = ReplayBuffer.open(args.run_dir / "online", writable=True)
            if online.total != progress["online_rows"]:
                raise RuntimeError("Online replay total differs from committed progress.json")
            if online.capacity != cfg.online_capacity or online.priv_dim != cfg.priv_dim:
                raise ValueError("The saved online replay does not match the configuration")
            staging.check_buffer_weights(args.run_dir / "online", weights, "online", targets, zone_path, zone_slow)
        def evaluation(step, *, realign=False, policy=None):
            """Deterministic drives with the weights just saved; True when the run is to end here."""
            from rlpd_core.feedback import yaw_rate_gain
            t = stage.transition
            shots = getattr(args, "eval_shots", None)
            picture = evaluation_picture(shots, step) if shots else None
            if shots:
                shots.mkdir(parents=True, exist_ok=True)
            episodes = t.eval_episodes if anchor is None else anchor.phase_b["eval_episodes"]
            summary = staging.evaluate(learner.policy if policy is None else policy, env, scale, episodes, args.device,
                                       seed=args.seed + 100000 + step, yaw_rate_gain=yaw_rate_gain, after_drive=picture,
                                       min_mean_speed=stage.min_mean_speed, setup=in_turn)
            summary.update(run=args.run_dir.name, actor=(anchor.upgrade["realign_warmup"]["save_ckpt_path"]
                                                         if realign else "deploy_actor.pt"), at_step=step, lap_metres=track.length,
                           time=time.strftime("%Y-%m-%d %H:%M:%S"))
            folder = args.run_dir / "evaluations"
            folder.mkdir(exist_ok=True)
            artifact = f"post_lidar_realign_{step:06d}" if realign else f"evaluation_{step:06d}"
            _write_json(folder / f"{artifact}.json", summary)
            if picture is not None and picture.picture:
                _write_json(shots / f"evaluation_{step:06d}.json", dict(summary, picture=picture.picture))
            state["passes_in_a_row"] = state["passes_in_a_row"] + 1 if summary["passed"] else 0
            brief = {k: summary[k] for k in ("at_step", "laps", "crashes", "stalls", "step_limits", "lap_rate",
                                             "mean_speed", "mean_metres", "max_metres", "mean_K_omega", "checks",
                                             "passed", "time")}
            state["evaluations"].append(brief)
            finished = anchor is None and state["passes_in_a_row"] >= 2
            if finished:
                best = args.run_dir / "checkpoints"
                best.mkdir(exist_ok=True)
                shutil.copy2(args.run_dir / "training.pt", best / "best.pt")
                shutil.copy2(args.run_dir / "deploy_actor.pt", best / "best_deploy_actor.pt")
                state["finished"] = dict(reason="all four checks passed in two evaluations in a row", env_step=step)
            staging.write_state(args.run_dir, state)
            say(dict(evaluation_at_env_step=step, **{k: v for k, v in brief.items() if k not in ("at_step", "time")},
                     passes_in_a_row=state["passes_in_a_row"],
                     **({"by_kind": summary["by_kind"]} if "by_kind" in summary else {})))
            return finished

        if warm:
            # No simulator step here: the critic first learns the values of the new reward on the relabelled
            # replay; the actor, the temperature and the sensor encoders wait.
            t = stage.transition
            say(dict(stage2="critic warm-up", steps=t.critic_warmup_steps, weights_from=t.resume_ckpt_path,
                     optimizers="new" if t.reset_optimizers else "as saved"))
            last = staging.critic_warmup(learner, sample, t.critic_warmup_steps, say)
            learner.set_alpha(t.reset_alpha_after_warmup)
            checkpoint(start)
            state.update(warmup_done=True, warmup=dict(steps=learner.warmup_steps, critic_loss=last.get("critic_loss"),
                                                       alpha=t.reset_alpha_after_warmup,
                                                       time=time.strftime("%Y-%m-%d %H:%M:%S")))
            staging.write_state(args.run_dir, state)
            say(dict(stage2="warm-up done", alpha=learner.log_alpha.exp().item()))
        if anchor is not None and anchor.upgrade:
            upgrade = anchor.upgrade
            warmup = upgrade["realign_warmup"]
            selected = dict(upgrade=upgrade, robustness=anchor.robustness)
            if anchor_state.get("lidar_transition", selected) != selected:
                raise ValueError("LiDAR transition configuration differs from the saved run")
            anchor_state["lidar_transition"] = selected
            marker = anchor_state.get("pre_phase_a_realign")
            desired = (upgrade["pool_type"], upgrade["pool_bins"])
            architecture = learner.policy.architecture
            if (architecture["pool_type"], architecture["pool_bins"]) != desired:
                if anchor_state["phase_a"]["done"]:
                    raise ValueError("This Phase A used the old pooling. Start a separate run from the pre-Phase-A backup.")
                migrated = dict(asdict(cfg), pretrained=False, pool_type=desired[0], pool_bins=desired[1])
                learner = RLPDLearner(migrated, args.device, action_scale=scale)
                if marker:
                    learner.load(args.run_dir / marker["checkpoint"])
                else:
                    source = args.run_dir / anchor.transition["backup_ckpt_path"]
                    learner.load(source, allow_lidar_upgrade=upgrade["allow_partial_load_on_lidar_mismatch"])
                    learner.anchor, learner.alpha_frozen = anchor.term_a, True
                    learner.set_alpha(anchor.phase_a["fixed_alpha"])
                    if anchor.robustness:
                        learner.configure_robustness(anchor.robustness)
                    say(dict(lidar_realign="before Phase A", pool_type=desired[0], pool_bins=desired[1],
                             source=str(source), env_step=start))
                    if warmup["enabled"]:
                        with learner.realign_lidar(warmup):
                            anchoring.offline_refine(learner, sample, warmup["steps"], say, args.log_every)
                    learner.save(args.run_dir / warmup["save_ckpt_path"])
                    marker = dict(checkpoint=warmup["save_ckpt_path"], utd_steps=learner.total_utd_steps,
                                  env_step=start, evaluation_pending=warmup["eval_after_realign"])
                    anchor_state["pre_phase_a_realign"] = marker
                    anchoring.write_state(args.run_dir, anchor_state)
            if anchor.robustness:
                learner.configure_robustness(anchor.robustness)
            if marker and marker["evaluation_pending"] and not phase_only:
                # Offline-only invocations defer the physical drives. Always evaluate the actual post-realign actor.
                from rlpd_core.learner import export_deploy_ckpt, load_deploy
                post = args.run_dir / marker["checkpoint"]
                exported = post.with_name(post.stem + "_deploy_actor.pt")
                export_deploy_ckpt(post, exported)
                evaluation(start, realign=True, policy=load_deploy(exported, args.device))
                marker["evaluation_pending"] = False
                anchoring.write_state(args.run_dir, anchor_state)
        if anchor is not None and not anchor_state["phase_a"]["done"]:
            # Phase A of the BC anchor. No simulator step: full updates on the two buffers with the imitation term
            # on the offline rows and the temperature held, so that the actor is pulled to the stored actions and the
            # critic follows it.
            a = anchor.phase_a
            if anchor.transition["reset_actor_optimizer"]:
                learner.reset_actor_optimizer()
            learner.anchor, learner.alpha_frozen = anchor.term_a, True
            learner.set_alpha(a["fixed_alpha"])
            say(dict(bc_anchor="phase A: offline refinement", steps=a["steps"], term=asdict(anchor.term_a),
                     alpha=a["fixed_alpha"], weights_from=anchor.transition["resume_ckpt_path"],
                     backup=anchor.transition["backup_ckpt_path"],
                     actor_optimizer="new" if anchor.transition["reset_actor_optimizer"] else "as saved"))
            if a["bc_unfreeze_encoder_in_phase_a"]:
                learner.bc_sensor_optimizer, learner.bc_train_fpv = learner.critic_optimizer, True
            try:
                last = anchoring.offline_refine(learner, sample, a["steps"], say, args.log_every)
            finally:
                learner.bc_sensor_optimizer, learner.bc_train_fpv = None, False
            learner.alpha_frozen = False
            refined = args.run_dir / "checkpoints" / "phase_a_refined.pt"
            learner.save(refined)
            learner.export(refined.with_name("phase_a_refined_deploy_actor.pt"))
            checkpoint(start)
            anchor_state["phase_a"] = dict(done=True, steps=a["steps"], checkpoint=str(refined), last=last,
                                           pool_type=learner.policy.architecture["pool_type"], pool_bins=learner.policy.architecture["pool_bins"],
                                           time=time.strftime("%Y-%m-%d %H:%M:%S"))
            anchoring.write_state(args.run_dir, anchor_state)
            say(dict(bc_anchor="phase A done", checkpoint=str(refined), **{k: last[k] for k in last if k.startswith("actor/")}))
        if anchor is not None and getattr(args, "stop_after_phase_a", False):
            say(dict(stopped_at_env_step=start, reason="--stop-after-phase-a: the refined weights are saved; the drives "
                                                       "through the zigzag and phase B need the simulator"))
            return
        obs = begin_drive(start, seed=args.seed + start) if anchor is None else None
        if resume:
            say(dict(resumed_at_env_step=start, utd_steps=learner.total_utd_steps, online_rows=len(online),
                     **({"spawns": [asdict(s) for s in spawner.spawns]} if spawner is not None else {})))
            if progress.get("offline_before") is not None:
                # --offline-changed: from here on the run's prior data is this buffer; later resumes compare with it.
                saved = json.loads((args.run_dir / "settings.json").read_text(encoding="utf-8"))
                change = dict(env_step=start, folder=str(args.offline), rows_before=progress["offline_before"].get("rows"),
                              rows=settings["offline"]["rows"], time=time.strftime("%Y-%m-%d %H:%M:%S"))
                saved["offline"] = settings["offline"]
                saved["offline_changes"] = [*saved.get("offline_changes", []), change]
                _write_json(args.run_dir / "settings.json", saved)
                say(dict(offline_changed=change))
        else:
            args.run_dir.mkdir(parents=True, exist_ok=False)
            online = ReplayBuffer.create(args.run_dir / "online", cfg.online_capacity, cfg.priv_dim,
                                         storage=cfg.buffer_storage_mode)
            (args.run_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        note_focus(start)
        if online.storage == "memmap":
            track_log = TrackLog(args.run_dir / "online", cfg.online_capacity)
        hidden = None

        def zigzag_gate(step, candidate=None):
            """Phase A's question: does the refined policy get through the zigzag? Drives without exploration from
            the spawn before it (spread over its place, the kinds of drive in turn); a drive passes when it reaches
            the zigzag's end."""
            a = anchor.phase_a
            if dressing is not None:
                dressing.use(None)
            poses = [dict(p, pass_route_s=a["zigzag_pass_route_s"])
                     for p in focusing.check_poses(gate_spawn, track, a["eval_episodes"])]
            result = focusing.spawn_check(learner.policy, env, scale, poses, args.device,
                                          seed=args.seed + 400000 + step, watch=watch, setup=in_turn)
            rate = result["passed"] / len(poses)
            # leaving the lane to the right is what the zigzag did to the car before: counted apart
            right = sum(d["ended_by"] == "crash" and d["d_lat"] < -0.3 for d in result["drives"])
            result.update(run=args.run_dir.name, actor=str(candidate) if candidate else "checkpoints/phase_a_refined_deploy_actor.pt", at_step=step,
                          pass_rate=rate, pass_rate_needed=a["pass_rate"], left_the_lane_to_the_right=right,
                          time=time.strftime("%Y-%m-%d %H:%M:%S"))
            folder = args.run_dir / "evaluations"
            folder.mkdir(exist_ok=True)
            name = "phase_a_gate" if candidate is None else "fallback_gate_" + file_sha256(candidate)[:12]
            _write_json(folder / f"{name}_{step:06d}.json", result)
            say(dict(bc_anchor=name, passed=result["passed"], of=len(poses), pass_rate=rate,
                     needed=a["pass_rate"], left_the_lane_to_the_right=right,
                     **{k: result[k] for k in ("crashes", "stalls", "mean_reached_route_s", "mean_speed")},
                     **({"in_zone": result["in_zone"]} if "in_zone" in result else {}),
                     **({"by_kind": result["by_kind"]} if "by_kind" in result else {})))
            return result

        eval_from = state["stage1_env_step"] if stage is not None else 0
        eval_every = stage.transition.eval_interval_steps if stage is not None else 0
        if anchor is not None:
            b = anchor.phase_b
            if not user_advanced and (anchor_state["gate"] is None or
                    (not anchor_state["gate"]["passed"] and "fallback" not in anchor_state["gate"])):
                if anchor_state["gate"] is None:
                    gate = dict(at_step=start, skipped=True, passed=True)
                    if anchor.phase_a["eval_after_refine"]:
                        # one deterministic evaluation from the scene's start (as every evaluation of the run), and
                        # the drives through the zigzag that decide
                        result = zigzag_gate(start)
                        gate = dict(at_step=start, pass_rate=result["pass_rate"], passed_drives=result["passed"],
                                    drives=len(result["drives"]), by_kind=result.get("by_kind"),
                                    left_the_lane_to_the_right=result["left_the_lane_to_the_right"],
                                    time=result["time"])
                    anchor_state["gate"] = gate
                gate = anchor_state["gate"]
                gate.update(needed=anchor.phase_a["pass_rate"],
                            passed=bool(gate.get("skipped") or gate["pass_rate"] >= anchor.phase_a["pass_rate"]))
                anchoring.write_state(args.run_dir, anchor_state)
                if not gate["passed"]:
                    fallback = anchor.transition["fallback_bc_ckpt_path"]
                    if fallback is None:
                        say(dict(stopped_at_env_step=start,
                                 reason=f"BC anchor, phase A: {gate['passed_drives']} of {gate['drives']} drives got through "
                                        f"the zigzag ({gate['pass_rate']:.0%}, {anchor.phase_a['pass_rate']:.0%} needed) and "
                                        "no fallback_bc_ckpt_path is given: phase B not begun"))
                        return
                    # the spec's fallback: the actor's modules from the checkpoint that drives the lap, the critic
                    # warmed up alone on the buffers that are kept
                    # Retry from the refined actor/critic pair if a previous fallback warm-up was interrupted.
                    learner.load(args.run_dir / "checkpoints/phase_a_refined.pt")
                    taken = anchoring.load_actor_from(learner, fallback)
                    if getattr(args, "evaluate_fallback", False) or getattr(learner, "fallback_requires_gate", False):
                        digest = file_sha256(fallback)
                        prior = gate.get("fallback_evaluation", {})
                        if prior.get("sha256") != digest or prior.get("at_step") != start:
                            result = zigzag_gate(start, candidate=fallback)
                            prior = dict(at_step=start, sha256=digest, checkpoint=str(fallback),
                                         passed_drives=result["passed"], drives=len(result["drives"]),
                                         pass_rate=result["pass_rate"], time=result["time"])
                            gate["fallback_evaluation"] = prior
                            anchoring.write_state(args.run_dir, anchor_state)
                        if prior["pass_rate"] < anchor.phase_a["pass_rate"]:
                            say(dict(stopped_at_env_step=start, reason="Fallback actor failed the zigzag gate",
                                     fallback_evaluation=prior))
                            return
                        if anchor.transition["reset_actor_optimizer"]:
                            learner.reset_actor_optimizer()
                    steps = anchor.transition["fallback_critic_warmup_steps"]
                    say(dict(bc_anchor="fallback", actor_from=fallback, modules=taken, critic_warmup_steps=steps))
                    last = staging.critic_warmup(learner, sample, steps, say) if steps else {}
                    gate["fallback"] = dict(checkpoint=fallback, modules=taken, critic_warmup_steps=steps,
                                            critic_loss=last.get("critic_loss"), time=time.strftime("%Y-%m-%d %H:%M:%S"))
                    checkpoint(start)
                    anchoring.write_state(args.run_dir, anchor_state)
            if anchor_state["phase_b"] is None:
                # phase B begins: the temperature free again from alpha_init (and cut off at alpha_max below)
                learner.set_alpha(b["alpha_init"])
                anchor_state["phase_b"] = dict(began_at_step=start, total_env_steps=start + b["additional_env_steps"],
                                               time=time.strftime("%Y-%m-%d %H:%M:%S"))
                checkpoint(start)
                anchoring.write_state(args.run_dir, anchor_state)
            learner.anchor, learner.alpha_frozen, learner.alpha_max = anchor.term_b, False, b["alpha_max"]
            if anchor.robustness:
                learner.configure_robustness(anchor.robustness)
            if not steps_given:
                args.steps = anchor_state["phase_b"]["total_env_steps"]
            if args.steps <= start:
                say(dict(env_step=start, reason="Phase B already reached the requested step"))
                return
            eval_from, eval_every = anchor_state["phase_b"]["began_at_step"], b["eval_interval_steps"]
            say(dict(bc_anchor="phase B: online", term=asdict(anchor.term_b), alpha=learner.log_alpha.exp().item(),
                     alpha_max=b["alpha_max"], began_at_step=anchor_state["phase_b"]["began_at_step"], to_step=args.steps,
                     randomization=({k: v for k, v in anchor.randomization.items() if k != "enabled"}
                                    if actuators is not None else None)))
            note_anchor(start)
            # the car is wherever the last drive of phase A's evaluation ended, and the first drive of this call was
            # begun before phase B's actuator was there: begin the drive anew
            obs, hidden = begin_drive(start, seed=args.seed + start + 1), None

        done = saved = start
        checks_passed = 0
        in_env = False
        try:
            for step in range(start + 1, args.steps + 1):
                action, hidden = select_action(learner.policy, obs, hidden, args.device)
                in_env = True
                after, reward, terminated, truncated, info = env.step(scale.physical(action))
                if cone_segment_length is not None and not (terminated or truncated) and env.progress_m>=cone_segment_length:
                    truncated=True
                in_env = False
                if info["include_in_replay"]:
                    if track_log is not None:
                        track_log.write(online.total % online.capacity, info)
                    row = {k: v for k, v in obs.items() if k != "bev_img"}
                    online.append(dict(row, bev_emb=teacher.encode([obs["bev_img"]])[0],
                                       action=after["prev_action"], reward=reward, episode_id=episode,
                                       terminated=terminated, truncated=truncated))
                metrics = {}
                if len(online) >= cfg.min_online_steps:
                    try:
                        metrics = learner.update(sample)
                    except NoValidSequence:
                        # Repeated early crashes can leave only short episodes.
                        metrics["waiting_for_sequence"] = True
                done = step
                if step % args.log_every == 0 or step == args.steps:
                    say(dict(env_step=step, utd_steps=learner.total_utd_steps, online_rows=len(online), **metrics))
                stop = (args.run_dir / STOP).exists()
                if step % args.save_every == 0 or step == args.steps or stop:
                    checkpoint(step)
                    saved = step
                if stop:
                    (args.run_dir / STOP).unlink()
                    print(json.dumps(dict(stopped_at_env_step=step, reason=f"{STOP} file")), flush=True)
                    break
                evaluated = False
                if stage is not None and (step == args.steps or (step - eval_from) % eval_every == 0):
                    if saved != step:
                        checkpoint(step)
                        saved = step
                    in_env = True
                    if dressing is not None:
                        dressing.use(None)
                    finished = evaluation(step)
                    in_env = False
                    evaluated = True
                    if finished:
                        say(dict(stopped_at_env_step=step, reason=state["finished"]["reason"]))
                        break
                if checked is not None and step % focus.check_every == 0:
                    if saved != step:
                        checkpoint(step)
                        saved = step
                    in_env = True
                    if dressing is not None:
                        dressing.use(None)
                    passed = spawn_check(step)
                    if looks is not None and step % looks["every"] == 0:
                        look_tests(step)
                    in_env = False
                    evaluated = True
                    checks_passed = checks_passed + 1 if focus.stop_when_passed and passed >= focus.stop_when_passed else 0
                    if checks_passed >= focus.stop_after_checks:
                        say(dict(stopped_at_env_step=step, reason=f"demo focus: {passed} of {focus.check_drives} drives "
                                                                  "without exploration passed the section from its spawn"
                                                                  f", in {checks_passed} checks in a row"))
                        break
                    if passed < focus.stop_when_passed_below:
                        say(dict(stopped_at_env_step=step, reason=f"demo focus: only {passed} of {focus.check_drives} "
                                                                  "drives without exploration passed the section"))
                        break
                if terminated or truncated or evaluated:
                    episode += 1
                    hidden = None
                    if step < args.steps:
                        in_env = True
                        # after an evaluation the car is wherever its last drive ended: start the drive anew
                        obs = begin_drive(step, seed=args.seed + step if evaluated else None)
                        in_env = False
                else:
                    obs = after
        except BaseException as error:
            # A stop by the user or a lost simulator leaves the learner intact: keep what it learned since the
            # last save. After any other error the last regular save stays as it is.
            if (isinstance(error, KeyboardInterrupt) or in_env) and done > saved:
                checkpoint(done)
                print(json.dumps(dict(saved_at_env_step=done, reason=type(error).__name__)), flush=True)
            raise
    finally:
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
        if online is not None:
            online.flush()
        try:
            if dressing is not None:
                dressing.strict = False
                dressing.use(None)
        finally:
            if worlds is not None and worlds.layouts is not None:
                worlds.layouts.strict = False
                worlds.layouts.use(False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--offline", type=Path, required=True)
    p.add_argument("--bev-checkpoint", type=Path, required=True)
    p.add_argument("--scenario", required=True, help="Scene/track ID, e.g. Data--FullLap_Empty")
    p.add_argument("--centerline", type=Path, help="Override bundled scenario CSV")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true",
                   help="Continue the run in --run-dir from its last save, up to --steps in total")
    p.add_argument("--steps", type=int, help="Collection steps in total, including warm-up (with --stage2: "
                                             "default the stage 1 steps plus additional_env_steps)")
    p.add_argument("--stage2", type=Path, help="Stage file (config/rlpd_stage2_speed.yaml): continue a run that "
                                               "scripts/stage2_transition.py changed to the new reward")
    p.add_argument("--eval-shots", type=Path, help="With --stage2: folder for a picture of the Unity window and the "
                                                   "numbers of every evaluation (the board reads them from there)")
    p.add_argument("--spawns", type=Path, help="Spawn file (config/spawn_zigzag.yaml): part of the new training "
                                               "drives begin at another place of the track, not at the scene's start")
    p.add_argument("--episode-steps", type=int, default=1000)
    p.add_argument("--offtrack-m", type=float, default=0.55)
    p.add_argument("--offline-changed", action="store_true",
                   help="With --resume: --offline is another buffer than the run was trained with so far, on purpose "
                        "(scripts/add_offline_drives.py). It is noted in settings.json and used from here on")
    p.add_argument("--demo-focus", type=Path,
                   help="YAML (rlpd_core/focus.py): for this call a fixed share of the offline batch comes from the "
                        "drives added to the offline buffer, the actor imitates them on those rows, and the run "
                        "ends when the policy passes the section from its spawn. Leave it out to turn it off")
    p.add_argument("--looks", type=Path,
                   help="YAML (rlpd_core/look.py, training_looks): a share of the new training drives is driven with "
                        "another look of the simulator (road colour, exposure limits). Evaluations and checks keep "
                        "the look of the settings file")
    p.add_argument("--mirror", type=Path,
                   help="YAML (rlpd_core/mirror.py): a share of the new drives is given to the learner with left and "
                        "right exchanged (the offline sequences likewise; needs bev_emb_mirror.npy in --offline, "
                        "scripts/add_mirror_embeddings.py), and / or is driven with the zigzag's cones mirrored. "
                        "Evaluations and checks go through the kinds of drive in turn")
    p.add_argument("--bc-anchor", type=Path,
                   help="YAML (rlpd_core/anchor.py): the actor gets an imitation term on the offline half of every batch. "
                        "On the first call phase A (offline refinement without the simulator, then drives through the "
                        "zigzag), from then on phase B (online, Q-filtered, with the drawn actuator and spawn jitter). "
                        "With --resume and --stage2; the reward stays the stage's")
    p.add_argument("--stop-after-phase-a", action="store_true",
                   help="With --bc-anchor: save the refined weights of phase A and end (the simulator is not needed for it)")
    p.add_argument("--tensorboard", action="store_true", help="Also write the BC anchor metrics to TensorBoard")
    p.add_argument("--bright-widths",action="store_true",help="Train on both saved cone widths using the run's expert references")
    p.add_argument("--evaluate-fallback", action="store_true",
                   help="Require the replacement actor to pass the same deterministic gate before critic warm-up")
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9876)
    try:
        run(p.parse_args())
    except KeyboardInterrupt:
        sys.exit("Stopped. Continue with the same command plus --resume.")


if __name__ == "__main__":
    main()
