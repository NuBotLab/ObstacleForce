"""Multi-clip motion command + per-clip scaled obstacles for the dataset benchmark (mjlab 1.6.0).

* MultiClipCommand: mjlab's MotionCommand for a directory of clips (*_motion.npz, prepare_motion.py).  Every env
  tracks one clip at a time; at a reset or at the end of its clip it draws a new (clip, start) with the
  BeyondMimic adaptive sampling over (clip, 1 s bin) cells (failure-weighted, same alpha / uniform ratio as mjlab).
  Everything else (observations, rewards, terminations, reference-state reset) is mjlab's.
* Obstacles: one fixed entity "obstacles" with the task's primitives (obstacles/<Task>/geometry.json, lab frame,
  human scale).  Each clip's reference is the lab frame scaled by its retargeting scale s, so at every resample the
  geom positions and sizes of that env are set to s x the human-scale geometry (per-world model fields).
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from mjlab.entity import EntityCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, sample_uniform

# start-state sampler (see MultiClipCommand._bin_probabilities); env overrides for A/B runs
SAMPLER = os.environ.get("P3_SAMPLER", "bounded")
UMIX = float(os.environ.get("P3_UMIX", "0.5"))
CAP = float(os.environ.get("P3_CAP", "10"))
KERNEL = int(os.environ.get("P3_KERNEL", "3"))
LAMBDA = 0.8

KEYS = ("joint_pos","joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")


# ----------------------------------------------------------------------------- obstacles

def obstacle_spec_fn(geometry_json: str):
    """spec of a fixed body holding the obstacle primitives at human scale (zones skipped)."""
    g = json.load(open(geometry_json, encoding="utf-8"))

    def fn() -> mujoco.MjSpec:
        sp = mujoco.MjSpec()
        b = sp.worldbody.add_body(); b.name = "obstacles"
        for p in g["primitives"]:
            if p.get("zone"):
                continue
            gg = b.add_geom(); gg.name = "obst_" + p["name"]; gg.contype = 1; gg.conaffinity = 1
            gg.rgba = [0.55, 0.45, 0.35, 1.0]
            if p["type"] == "box":
                gg.type = mujoco.mjtGeom.mjGEOM_BOX; gg.size = list(p["h"]); gg.pos = list(p["c"])
                q = np.zeros(4); mujoco.mju_euler2Quat(q, np.deg2rad([p.get("roll", 0.0), -p.get("pitch", 0.0), p.get("yaw", 0.0)]), "xyz")
                gg.quat = q
            else:
                gg.type = mujoco.mjtGeom.mjGEOM_CAPSULE; gg.fromto = list(p["a"]) + list(p["b"]); gg.size = [p["r"], 0, 0]
        return sp
    return fn


def obstacle_entity_cfg(geometry_json: str) -> EntityCfg:
    return EntityCfg(spec_fn=obstacle_spec_fn(geometry_json))


@requires_model_fields("geom_pos", "geom_size", "geom_rbound", "geom_aabb")
def obstacle_fields(env, env_ids, asset_name: str = "obstacles"):
    """startup event: makes the obstacle geom fields per-world (the values are written by the command)."""
    return None


class ObstaclePlacer:
    def __init__(self, env, name="obstacles"):
        self.env = env
        ent = env.scene[name]
        self.gids = ent.indexing.geom_ids.long()
        m = env.sim.model
        self.pos0 = m.geom_pos[0, self.gids].clone()
        self.size0 = m.geom_size[0, self.gids].clone()
        gt = torch.as_tensor(np.asarray(env.sim.mj_model.geom_type), device=env.device)[self.gids]
        self.is_box = gt == mujoco.mjtGeom.mjGEOM_BOX.value
        self.is_cap = gt == mujoco.mjtGeom.mjGEOM_CAPSULE.value

    def place(self, env_ids: torch.Tensor, scale: torch.Tensor):
        m = self.env.sim.model
        e = env_ids.long()[:, None]; g = self.gids[None, :]
        s = scale[:, None, None]
        size = s * self.size0[None]
        # the obstacle body sits at the world origin of every world; the references are shifted by the env origin
        m.geom_pos[e, g] = s * self.pos0[None] + self.env.scene.env_origins[env_ids.long()][:, None, :]
        m.geom_size[e, g] = size
        s0, s1, s2 = size[..., 0], size[..., 1], size[..., 2]
        rb = torch.where(self.is_box[None], torch.sqrt(s0 ** 2 + s1 ** 2 + s2 ** 2), s0 + s1)
        m.geom_rbound[e, g] = rb
        half = torch.where(self.is_box[None, :, None], size, torch.stack([s0, s0, s0 + s1], -1))
        m.geom_aabb[e, g, 1] = half


# ----------------------------------------------------------------------------- v2 per-clip scenes
# <clip>_scene.json next to every motion (benchmark/p3_scene.py, prepare_motion.py --scene v2): robot-scale primitives
# per clip (stakes on the footholds, the earlier stake and bridge courses bridge, the earlier gap-jump-vault course mat + cuboid, no plates).  The obstacle entity holds the
# union of the primitive names; each world gets the primitives of the clip it tracks (pos / quat / size per world,
# names missing in a clip are parked 10 m below the floor).  Stakes (cylinders) are convex 16-gon prisms as in
# the earlier stake and bridge courses (MuJoCo-Warp loses sphere-cylinder contacts deep inside a cylinder), fixed size, placed per world.
HIDDEN_Z = -10.0
PRISM_N = 16


def scene_prim_union(scenes):
    names, first = [], {}
    for sc in scenes:
        for q in sc["prims"]:
            if q["name"] not in first:
                first[q["name"]] = q; names.append(q["name"])
    return names, first


# stiff obstacle contacts.  MuJoCo's default soft contact (solref 0.02) let the
# heavy robots' feet sink 4-12 cm into the BT beam / ramp on hard landings.  With STIFF_OBST the obstacle geoms get
# priority 1 (= the feet) and solref STIFF_SOLREF with a dominant solmix, so every robot-obstacle contact uses the stiff
# time constant; friction = max(foot, obstacle) -> obstacle friction 0.6 (nominal foot friction).  Floor unchanged.
STIFF_SOLREF = float(os.environ.get("P3_STIFF_SOLREF", "0.01"))   # 2 x physics dt (0.005 s): stiffest stable value


def scene_spec_fn(scenes, stiff: bool = False):
    names, first = scene_prim_union(scenes)

    def fn() -> mujoco.MjSpec:
        sp = mujoco.MjSpec()
        b = sp.worldbody.add_body(); b.name = "obstacles"
        for nm in names:
            q = first[nm]
            gg = b.add_geom(); gg.name = "obst_" + nm; gg.contype = 1; gg.conaffinity = 1
            gg.rgba = [0.85, 0.85, 0.9, 1.0] if q.get("mat") else [0.55, 0.45, 0.35, 1.0]
            gg.pos = list(q["pos"]); gg.quat = list(q["quat"])
            if stiff:
                gg.priority = 1; gg.solref = [STIFF_SOLREF, 1.0]; gg.solmix = 1e3; gg.friction = [0.6, 0.005, 0.0001]
            if q["type"] == "box":
                gg.type = mujoco.mjtGeom.mjGEOM_BOX; gg.size = list(q["size"])
            elif q["type"] == "capsule":
                gg.type = mujoco.mjtGeom.mjGEOM_CAPSULE; gg.size = list(q["size"])
            elif q["type"] == "cylinder":   # stake prism
                r, hh = float(q["size"][0]), float(q["size"][1])
                ang = np.arange(PRISM_N) * 2 * np.pi / PRISM_N
                ring = np.stack([r * np.cos(ang), r * np.sin(ang)], -1)
                verts = np.concatenate([np.c_[ring, np.full(PRISM_N, -hh)], np.c_[ring, np.full(PRISM_N, hh)]])
                me = sp.add_mesh(); me.name = "prism_" + nm; me.uservert = verts.astype(np.float64).flatten().tolist()
                gg.type = mujoco.mjtGeom.mjGEOM_MESH; gg.meshname = "prism_" + nm
                gg.friction = [0.6 if stiff else 1.0, 0.005, 0.0001]; gg.condim = 3
            else:
                raise ValueError(q["type"])
        return sp
    return fn


@requires_model_fields("geom_pos", "geom_quat", "geom_size", "geom_rbound", "geom_aabb")
def scene_fields(env, env_ids, asset_name: str = "obstacles"):
    """startup event: makes the obstacle geom fields per-world (the values are written by the command)."""
    return None


class ScenePlacer:
    def __init__(self, env, scenes, name="obstacles"):
        self.env = env
        ent = env.scene[name]
        self.gids = ent.indexing.geom_ids.long()
        mj = env.sim.mj_model
        gnames = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or "" for g in self.gids.tolist()]
        short = [n.split("/")[-1].replace("obst_", "", 1) for n in gnames]
        C, G = len(scenes), len(short)
        pos = np.zeros((C, G, 3)); pos[..., 2] = HIDDEN_Z
        quat = np.zeros((C, G, 4)); quat[..., 0] = 1.0
        size = np.tile(np.asarray(mj.geom_size)[self.gids.cpu().numpy()][None], (C, 1, 1))
        # FIX: MuJoCo compiles a mesh geom in the mesh's principal-axis frame (the stake prism's axis becomes
        # local x, compiled geom_quat = spec quat * [0.5, 0.5, -0.5, 0.5]).  Writing the scene quat alone laid every
        # stake on its side (an upright 0.30 m disc, 0.20 m high, 0.10 m thick along x).  Mesh geoms now get
        # scene quat * mesh-frame quat and the mesh-frame offset rotated into the scene frame.
        _, first = scene_prim_union(scenes)
        mframe = {}
        for g, nm in enumerate(short):
            gid = int(self.gids[g])
            if int(mj.geom_type[gid]) == mujoco.mjtGeom.mjGEOM_MESH and nm in first:
                q_spec = np.asarray(first[nm]["quat"], float); q_spec /= np.linalg.norm(q_spec)
                qc = np.zeros(4); mujoco.mju_negQuat(qc, q_spec)
                q_mesh = np.zeros(4); mujoco.mju_mulQuat(q_mesh, qc, np.asarray(mj.geom_quat[gid], float))
                off = np.zeros(3); mujoco.mju_rotVecQuat(off, np.asarray(mj.geom_pos[gid], float) - np.asarray(first[nm]["pos"], float), qc)
                mframe[g] = (q_mesh, off)
        for c, sc in enumerate(scenes):
            by = {q["name"]: q for q in sc["prims"]}
            for g, nm in enumerate(short):
                if nm in by:
                    pos[c, g] = by[nm]["pos"]; quat[c, g] = by[nm]["quat"]
                    if g in mframe:
                        q_s = np.asarray(by[nm]["quat"], float); q_s /= np.linalg.norm(q_s)
                        qq = np.zeros(4); mujoco.mju_mulQuat(qq, q_s, mframe[g][0]); quat[c, g] = qq
                        dp = np.zeros(3); mujoco.mju_rotVecQuat(dp, mframe[g][1], q_s); pos[c, g] = np.asarray(by[nm]["pos"]) + dp
                    if by[nm]["type"] != "cylinder":
                        size[c, g] = by[nm]["size"]
        dev = env.device
        self.pos = torch.tensor(pos, dtype=torch.float32, device=dev)
        self.quat = torch.tensor(quat, dtype=torch.float32, device=dev)
        self.size = torch.tensor(size, dtype=torch.float32, device=dev)
        gt = torch.as_tensor(np.asarray(mj.geom_type), device=dev)[self.gids]
        self.is_box = gt == mujoco.mjtGeom.mjGEOM_BOX.value
        self.is_cap = gt == mujoco.mjtGeom.mjGEOM_CAPSULE.value
        self.is_mesh = gt == mujoco.mjtGeom.mjGEOM_MESH.value
        self.names = short

    def place(self, env_ids: torch.Tensor, scale: torch.Tensor, clip_ids: torch.Tensor | None = None):
        m = self.env.sim.model
        e = env_ids.long()[:, None]; g = self.gids[None, :]
        c = clip_ids.long()
        m.geom_pos[e, g] = self.pos[c] + self.env.scene.env_origins[env_ids.long()][:, None, :]
        m.geom_quat[e, g] = self.quat[c]
        nm = ~self.is_mesh
        if nm.any():
            gg = self.gids[nm][None, :]
            size = self.size[c][:, nm]
            m.geom_size[e, gg] = size
            s0, s1, s2 = size[..., 0], size[..., 1], size[..., 2]
            box = self.is_box[nm][None]
            m.geom_rbound[e, gg] = torch.where(box, torch.sqrt(s0 ** 2 + s1 ** 2 + s2 ** 2), s0 + s1)
            m.geom_aabb[e, gg, 1] = torch.where(box[..., None], size, torch.stack([s0, s0, s0 + s1], -1))


# ----------------------------------------------------------------------------- multi-clip command

class MultiClipLoader:
    def __init__(self, files, body_indexes, device):
        parts = {k: [] for k in KEYS}
        self.names, starts, lens, scales = [], [], [], []
        self.scenes = []
        n = 0
        for f in files:
            d = np.load(f)
            T = d["joint_pos"].shape[0]
            for k in KEYS:
                parts[k].append(d[k])
            self.names.append(os.path.basename(f).replace("_motion.npz", ""))
            starts.append(n); lens.append(T); scales.append(float(d["scale"]) if "scale" in d else 1.0)
            j = f.replace("_motion.npz", "_scene.json")
            self.scenes.append(json.load(open(j, encoding="utf-8")) if os.path.exists(j) else None)
            n += T
        cat = {k: torch.tensor(np.concatenate(v), dtype=torch.float32, device=device) for k, v in parts.items()}
        self.joint_pos, self.joint_vel = cat["joint_pos"], cat["joint_vel"]
        self.body_pos_w = cat["body_pos_w"][:, body_indexes]
        self.body_quat_w = cat["body_quat_w"][:, body_indexes]
        self.body_lin_vel_w = cat["body_lin_vel_w"][:, body_indexes]
        self.body_ang_vel_w = cat["body_ang_vel_w"][:, body_indexes]
        self.time_step_total = n
        self.num_clips = len(files)
        self.clip_start = torch.tensor(starts, dtype=torch.long, device=device)
        self.clip_len = torch.tensor(lens, dtype=torch.long, device=device)
        self.clip_end = self.clip_start + self.clip_len
        self.clip_scale = torch.tensor(scales, dtype=torch.float32, device=device)
        self.frame_clip = torch.repeat_interleave(torch.arange(self.num_clips, device=device), self.clip_len)


def motion_files(spec: str):
    out = []
    for part in [s for s in spec.split(",") if s]:
        out += sorted(glob.glob(os.path.join(part, "*_motion.npz"))) if os.path.isdir(part) else [part]
    allow = os.environ.get("P3_CLIPS", "")     # optional list file of clip names (held-out protocols)
    if allow:
        names = {ln.strip() for ln in open(allow) if ln.strip()}
        out = [f for f in out if os.path.basename(f).replace("_motion.npz", "") in names]
    assert out, f"no motion files in {spec}"
    return out


class MultiClipCommand(MotionCommand):
    cfg: "MultiClipCommandCfg"

    def __init__(self, cfg: "MultiClipCommandCfg", env):
        files = motion_files(cfg.motion_file)
        spec = cfg.motion_file
        cfg.motion_file = files[0]
        super().__init__(cfg, env)
        cfg.motion_file = spec
        self.motion = MultiClipLoader(files, self.body_indexes, self.device)
        m = self.motion
        bins = torch.clamp((m.clip_len.float() * env.step_dt).ceil().long(), min=1)
        self.bins_per_clip = bins
        self.first_bin = torch.cumsum(bins, 0) - bins
        self.bin_clip = torch.repeat_interleave(torch.arange(m.num_clips, device=self.device), bins)
        self.bin_index_in_clip = torch.arange(len(self.bin_clip), device=self.device) - self.first_bin[self.bin_clip]
        self.bin_count = int(bins.sum())
        self.bin_failed_count = torch.zeros(self.bin_count, device=self.device)
        self._current_bin_failed = torch.zeros(self.bin_count, device=self.device)
        self.clip_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.metrics["clip_id"] = torch.zeros(self.num_envs, device=self.device)
        self.v2 = all(sc is not None for sc in m.scenes) and "obstacles" in env.scene.entities
        if self.v2:
            self.placer = ScenePlacer(env, m.scenes)
        else:
            self.placer = ObstaclePlacer(env) if "obstacles" in env.scene.entities else None
        print(f"[p3] {m.num_clips} clips, {m.time_step_total} frames, {self.bin_count} bins, obstacles: {self.placer is not None}"
              f"{' (v2 per-clip scenes)' if self.v2 else ''}", flush=True)
        if self.v2:
            import p3_v2
            p3_v2.attach_task_tables(self, env)

    def _bin_probabilities(self):
        """Failure-weighted bin distribution, bounded for many clips (P3_SAMPLER=mjlab restores mjlab's rule):
        failures also count for the K-1 preceding bins of the same clip (weights lambda^k, the approach to a hard
        part), the failure part is capped at CAP x the uniform probability per bin and mixed with UMIX uniform."""
        n = self.bin_count
        if SAMPLER == "mjlab":
            p = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(n)
            return p / p.sum()
        f = self.bin_failed_count.clone()
        acc = f.clone()
        for k in range(1, KERNEL):
            sh = torch.zeros_like(f); sh[:-k] = f[k:]
            same = torch.zeros(n, dtype=torch.bool, device=f.device); same[:-k] = self.bin_clip[k:] == self.bin_clip[:-k]
            acc += (LAMBDA ** k) * torch.where(same, sh, torch.zeros_like(sh))
        if acc.sum() <= 0:
            return torch.full((n,), 1.0 / n, device=f.device)
        q = acc / acc.sum()
        for _ in range(3):                                    # cap, renormalise (a few passes converge)
            q = torch.clamp(q, max=CAP / n); q = q / q.sum()
        return (1.0 - UMIX) * q + UMIX / n

    def _frame_bin(self, frames):
        m = self.motion
        c = m.frame_clip[frames]
        b = ((frames - m.clip_start[c]) * self.bins_per_clip[c]) // m.clip_len[c]
        return self.first_bin[c] + torch.clamp(b, max=self.bins_per_clip[c] - 1)

    def _bins_to_frames(self, bins):
        m = self.motion
        c = self.bin_clip[bins]
        u = self.bin_index_in_clip[bins].float() + sample_uniform(0.0, 1.0, (len(bins),), device=self.device)
        return m.clip_start[c] + (u / self.bins_per_clip[c].float() * (m.clip_len[c] - 1).float()).long()

    def _adaptive_sampling(self, env_ids):
        failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(failed):
            fb = self._frame_bin(self.time_steps[env_ids][failed])
            self._current_bin_failed[:] = torch.bincount(fb, minlength=self.bin_count).float()
        p = self._bin_probabilities()
        self.time_steps[env_ids] = self._bins_to_frames(torch.multinomial(p, len(env_ids), replacement=True))
        H = -(p * (p + 1e-12).log()).sum()
        self.metrics["sampling_entropy"][:] = H / np.log(self.bin_count) if self.bin_count > 1 else 1.0
        self.metrics["sampling_top1_prob"][:] = p.max()
        self.metrics["sampling_top1_bin"][:] = p.argmax().float() / self.bin_count

    def _resample_command(self, env_ids):
        m = self.motion
        if self.cfg.sampling_mode == "start":     # evaluation: env i plays clip i % num_clips from its first frame
            clips = (env_ids.long() % m.num_clips) if self.cfg.eval_env_mod else torch.randint(0, m.num_clips, (len(env_ids),), device=self.device)
            self.time_steps[env_ids] = m.clip_start[clips]
        elif self.cfg.sampling_mode == "uniform":
            self.time_steps[env_ids] = self._bins_to_frames(torch.randint(0, self.bin_count, (len(env_ids),), device=self.device))
        else:
            self._adaptive_sampling(env_ids)
        self.clip_id[env_ids] = m.frame_clip[self.time_steps[env_ids]]
        self.metrics["clip_id"][env_ids] = self.clip_id[env_ids].float()
        if self.placer is not None:
            if self.v2:
                self.placer.place(env_ids, m.clip_scale[self.clip_id[env_ids]], self.clip_id[env_ids])
                import p3_v2
                p3_v2.on_resample(self, env_ids)
            else:
                self.placer.place(env_ids, m.clip_scale[self.clip_id[env_ids]])
        n = len(env_ids)
        keys = ["x", "y", "z", "roll", "pitch", "yaw"]
        root_pos = self.body_pos_w[env_ids, 0].clone(); root_ori = self.body_quat_w[env_ids, 0].clone()
        root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone(); root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()
        r = torch.tensor([self.cfg.pose_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
        s = sample_uniform(r[:, 0], r[:, 1], (n, 6), device=self.device)
        root_pos += s[:, :3]; root_ori = quat_mul(quat_from_euler_xyz(s[:, 3], s[:, 4], s[:, 5]), root_ori)
        r = torch.tensor([self.cfg.velocity_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
        s = sample_uniform(r[:, 0], r[:, 1], (n, 6), device=self.device)
        root_lin_vel += s[:, :3]; root_ang_vel += s[:, 3:]
        joint_pos = self.joint_pos[env_ids].clone()
        joint_pos += sample_uniform(self.cfg.joint_position_range[0], self.cfg.joint_position_range[1], joint_pos.shape, device=self.device)
        self._write_reference_state_to_sim(env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, self.joint_vel[env_ids])
        self._pending_forward = True

    def _update_command(self, env_ids=None):
        if env_ids is None:
            self.time_steps += 1
        else:
            self.time_steps[env_ids] += 1
        end = self.motion.clip_end[self.clip_id]
        wrap = torch.where(self.time_steps >= end)[0]
        if wrap.numel() > 0:
            self.time_steps[wrap] = end[wrap] - 1
            self._resample_command(wrap)
        if self._pending_forward:
            self._pending_forward = False
            self._env.sim.forward()
        self.update_relative_body_poses()
        if env_ids is None and self.cfg.sampling_mode == "adaptive":
            self.bin_failed_count = self.cfg.adaptive_alpha * self._current_bin_failed + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
            self._current_bin_failed.zero_()

    @property
    def clip_progress(self):
        m = self.motion
        return (self.time_steps - m.clip_start[self.clip_id]).float() / (m.clip_len[self.clip_id] - 1).clamp(min=1).float()


@dataclass(kw_only=True)
class MultiClipCommandCfg(MotionCommandCfg):
    eval_env_mod: bool = True

    def build(self, env) -> MultiClipCommand:
        return MultiClipCommand(self, env)
