"""Evaluate a v2 policy (P3v2-<Task>-<robot>) on every clip with the task success criteria.

Play settings (no pushes, no observation noise, every env plays one clip from its first frame).  The tracking
terminations are REMOVED: success is judged physically, as in the earlier stake and bridge courses success v2 / the earlier gap-jump-vault course HNU_GV_PHYS:
  fall        a robot body other than feet / hands touches the floor, or the pelvis drops below 0.35 x its standing
              height, or the physics state diverges
  completed   at the clip end the pelvis is within 1.0 m x s/0.77 of the reference end (the earlier stake and bridge courses: 1 m at G1 scale),
              upright (tilt < 45 deg) and not crouched (pelvis > 0.6 x standing height)
  path        the pelvis stays within 0.40 / 0.50 m x s/0.77 of the reference PATH (timing free): no going around
  task        3PR / 5PR  every stake stepped on (foot-stake contact, ankle at stake height and <= 0.17 m from the centre; edge counts,
                         timing free)                                                       (the earlier stake and bridge courses success v2)
              CT         the pelvis passes every post on the same side as the reference (weaves under the beam);
                         touching the beam / posts is allowed                               (the earlier stake and bridge courses)
              GJV-L/S    no body ever touches the no-step mat; the pelvis crosses the obstacle within its width
                         (over it, not beside it) and ends >= 0.2 m x s/0.77 behind its centre (the earlier gap-jump-vault course PHYS)
              BT-L/S     no foot touches the floor while the reference walks on the ramp / beam (no falling off);
                         a hand on the ramp is allowed
              WCO-S      the pelvis crosses the wall within its width, lands and stands on the far side

              PDC        onto the start block and onto the wall deck (pelvis >= 0.3 m x s/0.77 above each top)  (pilot)
              WPT        the pelvis passes through the window opening (between the posts); contact with the frame
                         is allowed
success = no fall AND completed AND path AND task.

  python rollout_v2.py P3v2-<Task>-<robot> <checkpoint.pt> <out dir> [--device cuda:0]
Writes <out>/<Task>/<robot>/<clip>_rollout.npz (root / joints for the video, per-step flags) and summary.json.
"""
import argparse
import json
import os
import sys
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_tasks  # noqa: E402,F401
import p3_v2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("task_id"); ap.add_argument("checkpoint"); ap.add_argument("out"); ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
task, robot = p3_v2.register(a.task_id)

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from p3_multiclip import motion_files  # noqa: E402

env_cfg = load_env_cfg(a.task_id, play=True)
mc = env_cfg.commands["motion"]
mc.sampling_mode = "start"; mc.eval_env_mod = True
for k in ("anchor_pos", "anchor_ori", "ee_body_pos", "anchor_xy_v2", "stake_missed", "stake_pos_missed", "mat_touch", "anchor_xy"):
    env_cfg.terminations.pop(k, None)
n_clips = len(motion_files(mc.motion_file))
env_cfg.scene.num_envs = n_clips
agent_cfg = load_rl_cfg(a.task_id)
env = ManagerBasedRlEnv(cfg=env_cfg, device=a.device)
wenv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(a.task_id) or MjlabOnPolicyRunner)(wenv, asdict(agent_cfg), device=a.device)
runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=a.device)
policy = runner.get_inference_policy(device=a.device)

cmd = env.command_manager.get_term("motion")
rob = env.scene["robot"]
m = cmd.motion
N = env.num_envs
clip_of_env = torch.arange(N, device=a.device) % m.num_clips
start = m.clip_start[clip_of_env]; length = m.clip_len[clip_of_env]
scale = m.clip_scale[clip_of_env]
ank = cmd.v2_ank
pel_stand = m.body_pos_w[start, 0, 2]                     # reference pelvis height at frame 0 (standing)
ank_stand = cmd.v2_ank_stand[clip_of_env]
ns = cmd.v2_ns
STK_TOP = torch.tensor([max([k["top"] for k in (s or {}).get("stakes", [])] or [0.0]) for s in m.scenes],
                       device=a.device)[clip_of_env][:, None]              # stake top height of each env's clip (0.10 m)
_sxy = np.full((m.num_clips, max(ns, 1), 2), 1e3, np.float32)                # stake centres (motion coordinates)
for _c, _s in enumerate(m.scenes):
    for _i, _k in enumerate(((_s or {}).get("stakes") or [])[:max(ns, 1)]):
        _sxy[_c, _i] = (_k["x"], _k["y"])
STK_XY = torch.tensor(_sxy, device=a.device)[clip_of_env]                    # [N, ns, 2]
STAKE_TOL = 0.17                                                             # the earlier stake and bridge courses HNU_STAKE_TOL
sens = env.scene.sensors
has = lambda k: k in sens  # noqa: E731

T_max = int(length.max().item()) + 5
rec = {k: [] for k in ("root_pos", "root_quat", "joint_pos", "ref_step", "pel_ref", "ank", "feet_floor", "body_floor",
                       "obst", "bridge", "mat", "gv_hit", "tilt", "err")}
stk_lv = torch.zeros((N, max(ns, 1)), dtype=torch.long, device=a.device)
alive = torch.ones(N, dtype=torch.bool, device=a.device)
end_step = torch.full((N,), -1, dtype=torch.long, device=a.device)
diverged = torch.zeros(N, dtype=torch.bool, device=a.device)
obs = wenv.get_observations()
with torch.inference_mode():
    for t in range(T_max):
        obs, rew, dones, extras = wenv.step(policy(obs))
        step = cmd.time_steps - start
        d = rob.data
        org = env.scene.env_origins
        q = d.root_link_quat_w
        up_z = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)          # z component of the body z axis
        tilt = torch.rad2deg(torch.arccos(up_z.clamp(-1, 1)))
        fnd = lambda k, n=None: (sens[k].data.found.reshape(N, -1) > 0) if has(k) else torch.zeros((N, n or 1), dtype=torch.bool, device=a.device)  # noqa: E731
        ff = fnd("feet_floor", 2)[:, :2][:, cmd.v2_fperm]          # sensor columns -> (L, R) of ank (bug fix)
        z_ank = cmd.robot_body_pos_w[:, ank, 2] - org[:, None, 2]
        # (as the earlier stake and bridge courses): a stake counts when a foot touches it with the ankle at stake height (ankle >=
        # standing ankle + stake top - 0.055 = the earlier stake and bridge courses 'ankle >= STAKE_H - 0.02' for the G1, ankle 0.035 m standing)
        # AND the ankle within 0.17 m (HNU_STAKE_TOL) of the stake centre (the earlier stake and bridge courses record_task.py).  Before: ankle
        # raised 4 cm only -> a raised foot kicking the stake's side counted.
        raised = z_ank >= ank_stand[:, None] + STK_TOP - 0.055
        xy_ank = cmd.robot_body_pos_w[:, ank, :2] - org[:, None, :2]          # [N, 2, 2]
        for i in range(ns):
            near = torch.norm(xy_ank - STK_XY[:, i, None, :], dim=-1) <= STAKE_TOL
            on = fnd(f"foot_stake{i}", 2)[:, :2][:, cmd.v2_fperm] & raised & near
            lv = torch.where((on & ~ff).any(1), 2, torch.where(on.any(1), 1, 0))
            stk_lv[:, i] = torch.where(alive, torch.maximum(stk_lv[:, i], lv), stk_lv[:, i])
        vals = dict(root_pos=d.root_link_pos_w - org, root_quat=q, joint_pos=d.joint_pos, ref_step=step,
                    pel_ref=cmd.body_pos_w[:, 0] - org, ank=cmd.robot_body_pos_w[:, ank] - org[:, None],
                    feet_floor=ff, body_floor=fnd("body_floor").any(-1), obst=fnd("obst_any").any(-1),
                    bridge=fnd("bridge_touch").any(-1), mat=fnd("mat_touch").any(-1), gv_hit=fnd("gv_hit").any(-1), tilt=tilt,
                    err=(cmd.body_pos_relative_w - cmd.robot_body_pos_w).norm(dim=-1).mean(-1))
        for k, v in vals.items():
            rec[k].append(v.detach().cpu().numpy().copy())
        done_now = dones.bool() & alive
        diverged |= done_now & (step < length - 2)
        fin = alive & ((step >= length - 2) | done_now)
        end_step[fin] = t
        alive &= ~fin
        if not alive.any():
            break

R = {k: np.stack(v, 1) for k, v in rec.items()}          # (N, T, ...)
# NOTE: m.body_pos_w (loader) is in motion coordinates; cmd.body_pos_w adds the env origin (fix)
od = os.path.join(a.out, task, robot); os.makedirs(od, exist_ok=True)
fps = 1.0 / env.step_dt
G1 = 0.77
rows = []
for e in range(N):
    c = int(clip_of_env[e]); name = m.names[c]; sc = m.scenes[c]; s = float(scale[e])
    k = s / G1
    end = int(end_step[e]) if end_step[e] >= 0 else R["ref_step"].shape[1] - 1
    sl = slice(0, end + 1)
    rp, rq = R["root_pos"][e, sl], R["root_quat"][e, sl]
    ref_steps = np.clip(R["ref_step"][e, sl], 0, int(length[e]) - 1)
    refm = m.body_pos_w[int(start[e]) + torch.as_tensor(ref_steps, device=a.device).long(), 0].cpu().numpy()
    ref_end = m.body_pos_w[int(start[e]) + int(length[e]) - 1, 0].cpu().numpy()
    ps = float(pel_stand[e])
    why = []
    # fall
    low = rp[:, 2] < 0.35 * ps
    fall_t = np.flatnonzero(R["body_floor"][e, sl] | low)
    fall = bool(len(fall_t)) or bool(diverged[e])
    if fall:
        why.append("fall" if len(fall_t) else "diverged")
    # completed + upright end
    dend = float(np.linalg.norm(rp[-1, :2] - ref_end[:2]))
    completed = (R["ref_step"][e, end] >= int(length[e]) - 2) and dend <= 1.0 * k and R["tilt"][e, end] < 45 and rp[-1, 2] > 0.6 * ps
    if not completed:
        why.append(f"not completed (end dist {dend:.2f} m, tilt {R['tilt'][e, end]:.0f})")
    # task condition
    prims = {p["name"]: p for p in sc["prims"]}
    trav = np.asarray(sc["info"]["travel"]); trav = trav / max(np.linalg.norm(trav), 1e-9)
    ok_task, info = True, {}
    if task.startswith(p3_v2.STAKE_TASKS):
        lv = stk_lv[e, :len(sc["stakes"])].cpu().numpy()
        info["stake_levels"] = lv.tolist()
        ok_task = bool(len(lv) == 0 or (lv >= 1).all())
        if not ok_task:
            why.append(f"stake missed {np.flatnonzero(lv == 0).tolist()}")
    elif task == "CrouchedTraverse":
        beam = prims["beam"]; bq = np.asarray(beam["quat"])
        import mujoco
        Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, bq); ax = Rm.reshape(3, 3)[:, 2]; ax = ax[:2] / np.linalg.norm(ax[:2])
        nrm = np.array([-ax[1], ax[0]]); bc = np.asarray(beam["pos"])[:2]
        posts = sorted([p for n, p in prims.items() if n.startswith("post")], key=lambda p: float(np.asarray(p["pos"][:2]) @ ax))
        sides_r, sides_h = [], []
        full_ref = m.body_pos_w[int(start[e]):int(start[e]) + int(length[e]), 0].cpu().numpy()
        for p in posts:
            u = float((np.asarray(p["pos"][:2]) - bc) @ ax)
            def side(path):
                uu = (path[:, :2] - bc) @ ax
                i = np.flatnonzero(np.diff(np.sign(uu - u)) != 0)
                if not len(i):
                    return 0
                return int(np.sign((path[i[0], :2] - np.asarray(p["pos"][:2])) @ nrm))
            sides_h.append(side(full_ref)); sides_r.append(side(rp))
        info["post_sides_ref"] = sides_h; info["post_sides_robot"] = sides_r
        info["bridge_touch_s"] = round(float(R["bridge"][e, sl].sum() / fps), 2)
        ok_task = all(h == 0 or h == r for h, r in zip(sides_h, sides_r))
        if not ok_task:
            why.append("did not weave under the bridge like the reference")
    elif task.startswith("GapJumpVault"):
        ob = prims["obstacle"]; oc = np.asarray(ob["pos"]); hw = float(ob["size"][1])
        mat = bool(R["mat"][e, sl].any())
        u = (rp[:, :2] - oc[:2]) @ trav
        i = np.flatnonzero((u[:-1] < 0) & (u[1:] >= 0))
        over = bool(len(i)) and abs(float((rp[i[0], :2] - oc[:2]) @ np.array([-trav[1], trav[0]]))) <= hw
        past = float(u[-1]) >= 0.2 * k
        info.update(mat_touch=mat, over_obstacle=over, past_m=round(float(u[-1]), 2), obstacle_hit_s=round(float(R["gv_hit"][e, sl].sum() / fps), 2))
        ok_task = (not mat) and over and past
        if mat: why.append("touched the no-step mat")
        if not over: why.append("did not cross over the obstacle")
        if not past: why.append("not past the obstacle")
    elif task.startswith("BeamTraverse"):
        ra = m.body_pos_w[int(start[e]) + torch.as_tensor(ref_steps, device=a.device).long()][:, ank, 2].cpu().numpy()
        elev = (ra.min(1) > float(ank_stand[e]) + 0.30 * k)
        idx = np.flatnonzero(elev)
        off = False
        if len(idx):
            w0, w1 = idx[0], idx[-1]
            off = bool(R["feet_floor"][e, w0:w1 + 1].any())
        info.update(elevated_steps=int(elev.sum()), foot_on_floor_while_elevated=off)
        ok_task = not off and len(idx) > 0
        if off: why.append("fell off the ramp / beam (foot on the floor)")
    elif task.startswith("WallClimbOver"):
        wall = prims["panel"]; wc = np.asarray(wall["pos"]); hw = float(wall["size"][1])
        u = (rp[:, :2] - wc[:2]) @ trav
        i = np.flatnonzero((u[:-1] < 0) & (u[1:] >= 0))
        over = bool(len(i)) and abs(float((rp[i[0], :2] - wc[:2]) @ np.array([-trav[1], trav[0]]))) <= hw
        past = float(u[-1]) >= 0.3 * k
        info.update(over_wall=over, past_m=round(float(u[-1]), 2))
        ok_task = over and past
        if not over: why.append("did not climb over the wall")
        if not past: why.append("did not land behind the wall")
    elif task.startswith("PitDropClimb"):
        # pilot: up onto the start block, drop into the pit, climb onto the wall deck (pelvis above each
        # platform top by >= 0.3 m x s/0.77 while over its footprint)
        def on_top(pr):
            c = np.asarray(pr["pos"]); h = np.asarray(pr["size"])
            over = (np.abs(rp[:, 0] - c[0]) <= h[0]) & (np.abs(rp[:, 1] - c[1]) <= h[1])
            return bool((over & (rp[:, 2] >= c[2] + h[2] + 0.3 * k)).any())
        up_start, up_deck = on_top(prims["start"]), on_top(prims["wall_deck"])
        info.update(on_start_block=up_start, on_wall_deck=up_deck)
        ok_task = up_start and up_deck
        if not up_start: why.append("did not get onto the start block")
        if not up_deck: why.append("did not climb onto the wall deck")
    elif task == "WindowPassThrough":
        pr, pl = prims["post_r"], prims["post_l"]
        wx = np.asarray(prims["sill"]["pos"]); nrm = np.array([-trav[1], trav[0]])
        lo = sorted([float(np.asarray(pr["pos"][:2]) @ nrm), float(np.asarray(pl["pos"][:2]) @ nrm)])
        inner = (lo[0] + float(pr["size"][1]), lo[1] - float(pl["size"][1]))
        u = (rp[:, :2] - wx[:2]) @ trav
        i = np.flatnonzero((u[:-1] < 0) & (u[1:] >= 0))
        through = bool(len(i)) and inner[0] - 0.05 <= float(rp[i[0], :2] @ nrm) <= inner[1] + 0.05
        past = float(u[-1]) >= 0.3 * k
        info.update(through_window=through, past_m=round(float(u[-1]), 2), frame_contact_s=round(float(R["obst"][e, sl].sum() / fps), 2))
        ok_task = through and past
        if not through: why.append("did not pass through the window opening")
        if not past: why.append("not past the window")
    # no going around the obstacles anywhere -> the pelvis must stay on the reference PATH: largest
    # distance of the robot pelvis (xy) to the nearest point of the reference pelvis path (timing free) <= the
    # training drift limit (0.40 m stake tasks / 0.50 m others, x s/0.77)
    full_path = m.body_pos_w[int(start[e]):int(start[e]) + int(length[e]), 0, :2].cpu().numpy()
    pdev = 0.0
    for i0 in range(0, len(rp), 256):
        dd = np.linalg.norm(rp[i0:i0 + 256, None, :2] - full_path[None], axis=-1).min(1)
        pdev = max(pdev, float(dd.max()))
    pdev_max = (p3_v2.XY_THR["stake"] if task.startswith(p3_v2.STAKE_TASKS) else p3_v2.XY_THR["other"]) * k
    on_path = pdev <= pdev_max
    if not on_path:
        why.append(f"left the reference path ({pdev:.2f} m > {pdev_max:.2f} m)")
    info["path_dev_m"] = round(pdev, 3)
    succ = (not fall) and completed and ok_task and on_path
    drift = float(np.linalg.norm(rp[:, :2] - refm[:, :2], axis=1).max())
    np.savez_compressed(os.path.join(od, f"{name}_rollout.npz"), success=np.array(succ), fps=np.array(fps), root_pos=rp, root_quat=rq,
                        joint_pos=R["joint_pos"][e, sl], ref_step=R["ref_step"][e, sl], feet_floor=R["feet_floor"][e, sl],
                        body_floor=R["body_floor"][e, sl], obst_contact=R["obst"][e, sl], err=R["err"][e, sl])
    rows.append(dict(clip=name, success=bool(succ), fall=fall, completed=bool(completed), task_ok=bool(ok_task), why=why,
                     max_drift_m=round(drift, 3), end_dist_m=round(dend, 3), mean_body_err_m=round(float(R["err"][e, sl].mean()), 4),
                     steps=end + 1, clip_steps=int(length[e]), **info))
summ = dict(task=task, robot=robot, checkpoint=os.path.abspath(a.checkpoint), criterion="v2 task success (rollout_v2.py)",
            n=len(rows), success_rate=round(float(np.mean([r["success"] for r in rows])), 4),
            fall_rate=round(float(np.mean([r["fall"] for r in rows])), 4),
            task_ok_rate=round(float(np.mean([r["task_ok"] for r in rows])), 4),
            median_max_drift_m=round(float(np.median([r["max_drift_m"] for r in rows])), 3),
            mean_body_err_m=round(float(np.mean([r["mean_body_err_m"] for r in rows])), 4), clips=rows)
json.dump(summ, open(os.path.join(od, "summary.json"), "w"), indent=1)
print(json.dumps({k: summ[k] for k in ("task", "robot", "n", "success_rate", "fall_rate", "task_ok_rate", "median_max_drift_m", "mean_body_err_m")}))
