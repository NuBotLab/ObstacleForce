"""v2 benchmark tasks P3v2-<Task>-<robot>: the earlier real-robot courses task setup on the dataset benchmark.

Decision: the ObstacleForce simulation must match the earlier real-robot courses -- no force plates, 3PR/5PR on 0.30 x 0.10 m stakes,
CT under the earlier stake and bridge courses deployed bridge, GJV-L/S with the the earlier gap-jump-vault course course; success = the task (no fall + completed +
task condition), not "no tracking termination".  The old recipe let the robot drift metres off the reference path
(only heights / orientation terminate), so it walked beside the bridge, missed the plates, ran around the window.

On top of the mjlab tracking recipe (observations unchanged, so the v1 policies can be fine-tuned):
  all tasks   global root path: motion_global_root_pos weight 2.0, std 0.2 (the earlier real-robot courses); termination when the anchor
              drifts horizontally more than 0.50 m x s / 0.77 (0.40 for the stake tasks; the earlier real-robot courses G1 values scaled
              with the robot) from the reference; bad-physics-state termination (the earlier real-robot courses)
  3PR / 5PR   world-frame foot placement reward (w 3, std 0.10); contact-based stake objective of the earlier stake and bridge courses success v2:
              one payout per stake at its window end + 0.2 s (fully on +2, edge +0.5, missed -2) and termination when a
              stake passes without being stepped on (tf_v2.sh)
  CT          graded beam / post contact penalty (the earlier stake and bridge courses tf_v2: weight -5, 0.2 + 0.8 min(F / body weight, 1));
              contact itself is allowed by the success criterion
  GJV-L/S     no-step mat: any robot contact ends the episode (the earlier gap-jump-vault course mat_touch); graded obstacle contact penalty of
              every body except the hands (the earlier gap-jump-vault course obstacle_hit, weight -1)
Sensors used by rollout_v2.py (success): feet / body vs floor, stakes, obstacles, mat.

Robot names come from p3_tasks.ROBOT (G1: mjlab's G1).  Motions: P3V2_MOTIONS/<robot>/<Task>/*_motion.npz + _scene.json.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import os

import numpy as np
import torch

from mjlab.entity import EntityCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

G1_SCALE = 0.77
MOTIONS = os.environ.get("P3V2_MOTIONS", os.path.expanduser("~/obstacleforce_work/motions_v2"))
STAKE_TASKS = ("ThreeStepPoleRun", "FiveStepPoleRun")
STK_MARGIN = 10              # 0.2 s around the reference stance window (the earlier stake and bridge courses)
XY_THR = dict(stake=0.40, other=0.50)
W = dict(groot=2.0, groot_std=0.2, feet=3.0, feet_std=0.10, stake_foot=5.0, stake_foot_std=0.08, stk_full=2.0, stk_edge=0.5, stk_miss=-2.0, bridge=-5.0, gv_hit=-1.0)
for _k in list(W):           # env overrides for ablations, e.g. P3V2_W_bridge=-2
    if os.environ.get(f"P3V2_W_{_k}"):
        W[_k] = float(os.environ[f"P3V2_W_{_k}"])
XY_SCALE = float(os.environ.get("P3V2_XY_SCALE", "1"))   # multiplies the drift thresholds (curriculum / ablation)


def robot_names(rb: str) -> dict:
    """pelvis (subtree root), ankles (L, R), wrists (L, R) of a benchmark robot."""
    import p3_tasks as PT
    if rb in getattr(PT, "ROBOT", {}):
        c = PT.ROBOT[rb]
        ee = c["ee"]
        return dict(pelvis=c["pelvis"], ankles=(ee[0], ee[1]), wrists=(ee[2], ee[3]))
    return dict(pelvis="pelvis", ankles=("left_ankle_roll_link", "right_ankle_roll_link"),
                wrists=("left_wrist_yaw_link", "right_wrist_yaw_link"))


def body_weight(env) -> float:
    w = getattr(env, "_p3v2_bw", None)
    if w is None:
        ent = env.scene["robot"]
        ids = ent.indexing.body_ids.cpu().numpy()
        w = env._p3v2_bw = float(np.asarray(env.sim.mj_model.body_mass)[ids].sum() * 9.81)
    return w


# ----------------------------------------------------------------------------- per-clip task tables on the command

def attach_task_tables(cmd, env):
    """called once by MultiClipCommand (v2): stake windows per clip and the per-env stake state."""
    m = cmd.motion
    sc = m.scenes
    ns = max([len(s["stakes"]) for s in sc] + [0])
    C = m.num_clips
    foot = torch.full((C, max(ns, 1)), -1, dtype=torch.long)
    f0 = torch.zeros((C, max(ns, 1)), dtype=torch.long); f1 = torch.full((C, max(ns, 1)), -1, dtype=torch.long)
    for c, s in enumerate(sc):
        for i, k in enumerate(s["stakes"]):
            foot[c, i] = int(k["foot"]); f0[c, i] = int(k["f0"]); f1[c, i] = int(k["f1"])
    dev = cmd.device
    cmd.v2_ns = ns
    cmd.v2_stakes = (foot.to(dev), f0.to(dev), f1.to(dev))
    names = list(cmd.cfg.body_names)
    ank = [i for i, n in enumerate(names) if "ankle" in n.lower()]
    assert len(ank) == 2, names
    cmd.v2_ank = ank
    # bug fix: the 2-foot contact sensors (feet_floor, foot_stake<i>) report their columns in MODEL BODY
    # order; ZhiXinger / ZhiXingerLite define the right leg first (R before L) while v2_ank is (L, R) -> the stake
    # contact of one foot was paired with the other foot's height / position.  v2_fperm maps sensor columns to v2_ank.
    import mujoco as _mj
    _mm = env.sim.mj_model
    _bn = [_mj.mj_id2name(_mm, _mj.mjtObj.mjOBJ_BODY, b) or "" for b in range(_mm.nbody)]
    _gid = [next(b for b, s in enumerate(_bn) if s == names[i] or s.endswith("/" + names[i])) for i in ank]
    _srt = sorted(_gid)
    cmd.v2_fperm = torch.tensor([_srt.index(g) for g in _gid], dtype=torch.long, device=dev)
    # ankle height when standing on the floor (reference, first frame of each clip)
    cmd.v2_ank_stand = m.body_pos_w[m.clip_start][:, ank, 2].mean(-1)        # [C]
    B = env.num_envs
    cmd.v2_level = torch.zeros((B, max(ns, 1)), dtype=torch.long, device=dev)
    cmd.v2_start = torch.zeros(B, dtype=torch.long, device=dev)
    cmd.v2_step = -1


def on_resample(cmd, env_ids):
    cmd.v2_level[env_ids] = 0
    cmd.v2_start[env_ids] = cmd.time_steps[env_ids] - cmd.motion.clip_start[cmd.clip_id[env_ids]]


def _frame(c):
    return c.time_steps - c.motion.clip_start[c.clip_id]


def _scale(c):
    return c.motion.clip_scale[c.clip_id]


# ----------------------------------------------------------------------------- terms

def anchor_xy_far(env, command_name: str, threshold: float) -> torch.Tensor:
    """horizontal anchor drift from the reference above threshold x s / 0.77 (the earlier real-robot courses value at G1 scale)."""
    c = env.command_manager.get_term(command_name)
    thr = threshold * XY_SCALE * _scale(c) / G1_SCALE
    return torch.norm(c.anchor_pos_w[:, :2] - c.robot_anchor_pos_w[:, :2], dim=-1) > thr


def bad_physics_state(env) -> torch.Tensor:
    """the earlier real-robot courses: diverged state (e.g. a foot initialised inside an obstacle) ends the episode before NaNs."""
    d = env.scene["robot"].data
    v, w, q = d.root_link_lin_vel_w, d.root_link_ang_vel_w, d.joint_vel
    fin = torch.isfinite(v).all(-1) & torch.isfinite(w).all(-1) & torch.isfinite(q).all(-1)
    return ~fin | (v.norm(dim=-1) > 30.0) | (w.norm(dim=-1) > 60.0) | (q.abs().max(dim=-1).values > 200.0)


def feet_global_pos_exp(env, command_name: str, std: float) -> torch.Tensor:
    """the earlier stake and bridge courses footstep reward: feet in the WORLD frame, exp(-mean ||p - p_ref||^2 / std^2)."""
    c = env.command_manager.get_term(command_name)
    idx = c.v2_ank
    err = torch.sum(torch.square(c.body_pos_w[:, idx] - c.robot_body_pos_w[:, idx]), dim=-1).mean(-1)
    return torch.exp(-err / std ** 2)


def stake_foot_exp(env, command_name: str, std: float) -> torch.Tensor:
    """the earlier stake and bridge courses footstep objective (HNU_STAKE_RW=5, std 0.08; added after the 5PR mid-evaluations): while the
    reference stands on stake i (middle 50 % of its stance), exp(-d^2 / std^2) of the horizontal distance d between the
    robot's stance foot and the reference stance foot (which stands centred on the stake top)."""
    c = env.command_manager.get_term(command_name)
    r = torch.zeros(env.num_envs, device=env.device)
    if c.v2_ns == 0:
        return r
    foot, f0, f1 = c.v2_stakes
    fr = _frame(c)
    rows = torch.arange(env.num_envs, device=env.device)
    for i in range(c.v2_ns):
        k = foot[c.clip_id, i]
        a, b = f0[c.clip_id, i], f1[c.clip_id, i]
        q = (b - a) // 4
        active = (k >= 0) & (fr >= a + q) & (fr <= b - q)
        idx = torch.tensor(c.v2_ank, device=env.device)[k.clamp(min=0)]
        d2 = torch.sum(torch.square(c.body_pos_w[rows, idx, :2] - c.robot_body_pos_w[rows, idx, :2]), dim=-1)
        r += active.float() * torch.exp(-d2 / std ** 2)
    return r


def _found(env, name: str) -> torch.Tensor:
    return env.scene.sensors[name].data.found.reshape(env.num_envs, -1) > 0


def _force(env, name: str) -> torch.Tensor:
    return env.scene.sensors[name].data.force.reshape(env.num_envs, -1, 3).norm(dim=-1).sum(-1)


def _stake_update(env, command_name: str):
    """idempotent per step: raise the per-stake contact level (2 full / 1 edge-straddle / 0) inside each stake's
    window +- STK_MARGIN (the earlier stake and bridge courses stakes.py)."""
    c = env.command_manager.get_term(command_name)
    stepc = int(getattr(env, "common_step_counter", 0))
    if c.v2_step == stepc:
        return c
    c.v2_step = stepc
    foot, f0, f1 = c.v2_stakes
    fr = _frame(c)
    z_ank = c.robot_body_pos_w[:, c.v2_ank, 2] - env.scene.env_origins[:, None, 2]
    raised = z_ank >= (c.v2_ank_stand[c.clip_id][:, None] + 0.04)
    gnd = _found(env, "feet_floor")[:, :2][:, c.v2_fperm]
    for i in range(c.v2_ns):
        on = _found(env, f"foot_stake{i}")[:, :2][:, c.v2_fperm] & raised
        lv = torch.where((on & ~gnd).any(1), 2, torch.where(on.any(1), 1, 0))
        k = foot[c.clip_id, i]
        win = (k >= 0) & (fr >= f0[c.clip_id, i] - STK_MARGIN) & (fr <= f1[c.clip_id, i] + STK_MARGIN)
        c.v2_level[:, i] = torch.where(win, torch.maximum(c.v2_level[:, i], lv), c.v2_level[:, i])
    return c


def _settling(c) -> torch.Tensor:
    foot, f0, f1 = c.v2_stakes
    fr = _frame(c)
    ok = foot[c.clip_id] >= 0
    begin = f0[c.clip_id] - STK_MARGIN
    return ok & (fr[:, None] == f1[c.clip_id] + STK_MARGIN) & (begin >= c.v2_start[:, None])


def stake_event(env, command_name: str, r_full: float, r_edge: float, r_miss: float) -> torch.Tensor:
    c = _stake_update(env, command_name)
    if c.v2_ns == 0:
        return torch.zeros(env.num_envs, device=env.device)
    s = _settling(c)[:, :c.v2_ns]
    lv = c.v2_level[:, :c.v2_ns]
    val = torch.where(lv == 2, r_full, torch.where(lv == 1, r_edge, r_miss))
    return (val * s.float()).sum(1)


def stake_missed(env, command_name: str) -> torch.Tensor:
    c = _stake_update(env, command_name)
    if c.v2_ns == 0:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return (_settling(c)[:, :c.v2_ns] & (c.v2_level[:, :c.v2_ns] == 0)).any(1)


STAKE_TOL = 0.17   # the earlier stake and bridge courses HNU_STAKE_TOL (stake radius 0.15 m)


def stake_pos_missed(env, command_name: str) -> torch.Tensor:
    """the earlier stake and bridge courses stake_missed (HNU_STAKE_MISS_TERM=1, default on there; omitted in the first v2 runs, added later):
    while the reference stands on stake i (middle 50 % of its stance), terminate if the robot's corresponding foot is
    more than 0.17 m (horizontal) from the reference stance foot (centred on the stake) or below the stake top
    (ankle more than 0.055 m under the reference ankle = the earlier stake and bridge courses 'ankle < stake height - 0.02' for the G1)."""
    c = env.command_manager.get_term(command_name)
    out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if c.v2_ns == 0:
        return out
    foot, f0, f1 = c.v2_stakes
    fr = _frame(c)
    rows = torch.arange(env.num_envs, device=env.device)
    ank = torch.tensor(c.v2_ank, device=env.device)
    for i in range(c.v2_ns):
        k = foot[c.clip_id, i]
        a, b = f0[c.clip_id, i], f1[c.clip_id, i]
        q = (b - a) // 4
        active = (k >= 0) & (fr >= a + q) & (fr <= b - q) & (a - STK_MARGIN >= c.v2_start)
        idx = ank[k.clamp(min=0)]
        ref, rob = c.body_pos_w[rows, idx], c.robot_body_pos_w[rows, idx]
        far = torch.norm(ref[:, :2] - rob[:, :2], dim=-1) > STAKE_TOL
        low = rob[:, 2] < ref[:, 2] - 0.055
        out |= active & (far | low)
    return out


def graded_contact(env, sensor: str) -> torch.Tensor:
    """0.2 for a touch, rising to 1.0 at one body weight (the earlier stake and bridge courses bridge_contact_force / the earlier gap-jump-vault course obstacle_hit)."""
    f = _force(env, sensor)
    touch = _found(env, sensor).any(-1).float()
    return touch * (0.2 + 0.8 * (f / body_weight(env)).clamp(max=1.0))


def mat_touch(env) -> torch.Tensor:
    return _found(env, "mat_touch").any(-1)


# ----------------------------------------------------------------------------- sensors

def _rx(names) -> str:
    return "^(" + "|".join(names) + ")$"


def sensors_for(rb: str, task: str, ns: int, robot_bodies: list[str]) -> tuple:
    rn = robot_names(rb)
    hand_like = ("wrist", "hand", "finger", "thumb", "index", "middle", "ring", "little", "pinky", "palm", "hook")
    foot_like = ("ankle", "foot", "toe")
    body_nf = [b for b in robot_bodies if not any(k in b.lower() for k in hand_like + foot_like)]
    body_nh = [b for b in robot_bodies if not any(k in b.lower() for k in hand_like)]
    out = [
        ContactSensorCfg(name="feet_floor", primary=ContactMatch(mode="subtree", pattern=_rx(rn["ankles"]), entity="robot"),
                         secondary=ContactMatch(mode="body", pattern="terrain"), fields=("found", "force"), reduce="netforce", num_slots=1),
        ContactSensorCfg(name="body_floor", primary=ContactMatch(mode="body", pattern=_rx(body_nf), entity="robot"),
                         secondary=ContactMatch(mode="body", pattern="terrain"), fields=("found",), reduce="netforce", num_slots=1),
        ContactSensorCfg(name="obst_any", primary=ContactMatch(mode="subtree", pattern=_rx([rn["pelvis"]]), entity="robot"),
                         secondary=ContactMatch(mode="body", pattern="^obstacles$", entity="obstacles"),
                         fields=("found", "force"), reduce="netforce", num_slots=1),
    ]
    if task.startswith(STAKE_TASKS):
        for i in range(ns):
            out.append(ContactSensorCfg(name=f"foot_stake{i}", primary=ContactMatch(mode="subtree", pattern=_rx(rn["ankles"]), entity="robot"),
                                        secondary=ContactMatch(mode="geom", pattern=f"^obst_stake{i}$", entity="obstacles"),
                                        fields=("found", "force"), reduce="netforce", num_slots=1))
    if task == "CrouchedTraverse":
        out.append(ContactSensorCfg(name="bridge_touch", primary=ContactMatch(mode="subtree", pattern=_rx([rn["pelvis"]]), entity="robot"),
                                    secondary=ContactMatch(mode="geom", pattern=r"^obst_(beam|post\d+)$", entity="obstacles"),
                                    fields=("found", "force"), reduce="netforce", num_slots=1))
    if task.startswith("GapJumpVault"):
        out.append(ContactSensorCfg(name="mat_touch", primary=ContactMatch(mode="subtree", pattern=_rx([rn["pelvis"]]), entity="robot"),
                                    secondary=ContactMatch(mode="geom", pattern=r"^obst_mat$", entity="obstacles"),
                                    fields=("found",), reduce="netforce", num_slots=1))
        out.append(ContactSensorCfg(name="gv_hit", primary=ContactMatch(mode="body", pattern=_rx(body_nh), entity="robot"),
                                    secondary=ContactMatch(mode="geom", pattern=r"^obst_obstacle$", entity="obstacles"),
                                    fields=("found", "force"), reduce="netforce", num_slots=1))
    return tuple(out)


def _robot_bodies(cfg) -> list[str]:
    import mujoco
    sp = cfg.scene.entities["robot"].spec_fn()
    m = sp.compile()
    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, m.nbody)]


# ----------------------------------------------------------------------------- env config

def v2_env_cfg(rb: str, task: str, play: bool = False):
    import p3_tasks as PT
    from p3_multiclip import scene_fields, scene_spec_fn
    rb_full, rb = rb, rb.split("@")[0]   # "<robot>@omni" = same robot, OmniRetarget references (motions_v2/<robot>@omni)
    cfg = PT.task_env_cfg(rb, task, play=play)
    d = os.path.join(MOTIONS, rb_full, task)
    files = sorted(glob.glob(os.path.join(d, "*_motion.npz")))
    allow = os.environ.get("P3_CLIPS", "")
    if allow:
        names = {ln.strip() for ln in open(allow) if ln.strip()}
        files = [f for f in files if os.path.basename(f).replace("_motion.npz", "") in names]
    assert files, f"no v2 motions in {d}"
    scenes = [json.load(open(f.replace("_motion.npz", "_scene.json"), encoding="utf-8")) for f in files]
    cfg.commands["motion"].motion_file = d
    ents = {k: v for k, v in cfg.scene.entities.items() if k != "obstacles"}
    # "<robot>@k": same motions (motions_v2/<robot>@k = copy of <robot>), stiff obstacle contacts (p3_multiclip)
    stiff = "@" in rb_full and rb_full.split("@", 1)[1].endswith("k")
    cfg.scene.entities = {**ents, "obstacles": EntityCfg(spec_fn=scene_spec_fn(scenes, stiff=stiff))}
    cfg.events = dict(cfg.events)
    cfg.events.pop("obstacle_fields", None)
    cfg.events["scene_fields"] = EventTermCfg(func=scene_fields, mode="startup", params={})
    ns = max(len(s["stakes"]) for s in scenes)
    cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + sensors_for(rb, task, ns, _robot_bodies(cfg))
    # contacts: stakes / bridge / course need more contact slots
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 192)
    # the earlier real-robot courses global path tracking + drift limit
    cfg.rewards["motion_global_root_pos"].weight = W["groot"]
    cfg.rewards["motion_global_root_pos"].params["std"] = W["groot_std"]
    cfg.terminations.pop("anchor_xy", None)
    cfg.terminations["anchor_xy_v2"] = TerminationTermCfg(func=anchor_xy_far, params={
        "command_name": "motion", "threshold": XY_THR["stake" if task.startswith(STAKE_TASKS) else "other"]})
    cfg.terminations["bad_state"] = TerminationTermCfg(func=bad_physics_state)
    if task.startswith(STAKE_TASKS):
        cfg.rewards["feet_global_pos"] = RewardTermCfg(func=feet_global_pos_exp, weight=W["feet"],
                                                       params={"command_name": "motion", "std": W["feet_std"]})
        cfg.rewards["stake_foot"] = RewardTermCfg(func=stake_foot_exp, weight=W["stake_foot"],
                                                  params={"command_name": "motion", "std": W["stake_foot_std"]})
        cfg.rewards["stake_event"] = RewardTermCfg(func=stake_event, weight=1.0, params={
            "command_name": "motion", "r_full": W["stk_full"], "r_edge": W["stk_edge"], "r_miss": W["stk_miss"]})
        cfg.terminations["stake_missed"] = TerminationTermCfg(func=stake_missed, params={"command_name": "motion"})
        if os.environ.get("P3_STAKE_POS_TERM", "1") == "1":
            cfg.terminations["stake_pos_missed"] = TerminationTermCfg(func=stake_pos_missed, params={"command_name": "motion"})
        # never initialise a foot inside a stake (the earlier stake and bridge courses): lift the reset pose slightly, smaller joint noise
        m = cfg.commands["motion"]
        if m.pose_range:
            m.pose_range = dict(m.pose_range) | {"z": (0.02, 0.04)}
        m.joint_position_range = (-0.05, 0.05)
    if task == "CrouchedTraverse":
        cfg.rewards["bridge_contact"] = RewardTermCfg(func=graded_contact, weight=W["bridge"], params={"sensor": "bridge_touch"})
    if task.startswith("GapJumpVault"):
        cfg.terminations["mat_touch"] = TerminationTermCfg(func=mat_touch)
        cfg.rewards["obstacle_hit"] = RewardTermCfg(func=graded_contact, weight=W["gv_hit"], params={"sensor": "gv_hit"})
    return cfg


def register(task_id: str):
    """P3v2-<Task>-<robot>"""
    body = task_id[len("P3v2-"):]
    task, rb = body.rsplit("-", 1)
    rl = unitree_g1_tracking_ppo_runner_cfg(); rl.experiment_name = f"p3v2_{task}_{rb}"
    register_mjlab_task(task_id=task_id, env_cfg=v2_env_cfg(rb, task), play_env_cfg=v2_env_cfg(rb, task, play=True),
                        rl_cfg=rl, runner_cls=MotionTrackingOnPolicyRunner)
    return task, rb
