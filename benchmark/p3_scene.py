"""v2 benchmark scenes: robot-scale obstacle primitives, per-clip scenes and task data.

Decisions: no force plates in the simulation; ThreeStepPoleRun / FiveStepPoleRun on stakes of 0.30 m
diameter x 0.10 m height as in the earlier stake and bridge courses (one stake per plate stance of the capture, centred on the robot foothold);
CrouchedTraverse with the bridge as deployed in the earlier stake and bridge courses (real beam height, cut floor bars 0.30 / 0.40 m with short
braces); GapJumpVault-L/S as in the earlier gap-jump-vault course (5 cm no-step mat over the pit, cuboid obstacle 0.306 x 1.4 m at G1 scale,
top at the captured height); the other tasks keep their geometry without plates.

Geometry files (obstacles/<Task>/geometry_v2.json, human scale, lab frame of the references) may use, per primitive:
  zreal: true    z coordinates (c / a / b) and the vertical box half size are real metres (not scaled by s)
  sreal: true    all sizes (h, r, hw, ht) are real metres
  a_off / b_off / c_off: real offsets added after scaling
  type "seg":    box from a to b, half width hw (horizontal), half thickness ht
  mat: true      no-step zone (simulated as a thin box; ending the episode on contact), not an obstacle for retargeting
Robot scale of a point p: (s p_x, s p_y, p_z if zreal else s p_z) + off.

Per-clip scene (<motion dir>/<clip>_scene.json, written by prepare_motion.py --scene v2), robot scale, motion frame:
  prims: [{name, type box|capsule|cylinder, pos, size (MuJoCo geom size), quat (wxyz), mat?}]
  stakes: [{x, y, top, r, foot (0 L / 1 R), f0, f1 (50 Hz frames of the stance), plate}]
  info: task data for the success check (see rollout_v2.py)
"""
from __future__ import annotations

import json
import os

import numpy as np

STAKE_D, STAKE_H = 0.30, 0.10          # the earlier stake and bridge courses stakes (real size)
STAKE_TASKS = ("ThreeStepPoleRun", "FiveStepPoleRun")
MAT_TOP = 0.05                         # the earlier gap-jump-vault course no-step mat (real thickness)


def _quat_euler(roll, pitch, yaw):
    """same convention as p3_multiclip.obstacle_spec_fn: mju_euler2Quat([roll, -pitch, yaw], 'xyz') (degrees)."""
    import mujoco
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.deg2rad([roll, -pitch, yaw]), "xyz")
    return q


def _quat_from_xz(x, z_hint=(0.0, 0.0, 1.0)):
    """rotation whose x axis is x (unit) and whose z axis is as close to z_hint as possible -> wxyz"""
    import mujoco
    x = np.asarray(x, float) / np.linalg.norm(x)
    zh = np.asarray(z_hint, float)
    y = np.cross(zh, x)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross([0.0, 1.0, 0.0], x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).flatten())
    return q


def _quat_z_to(v):
    """rotation taking +z to v -> wxyz"""
    import mujoco
    v = np.asarray(v, float) / np.linalg.norm(v)
    q = np.zeros(4)
    mujoco.mju_quatZ2Vec(q, v)
    return q


def _pt(p, s, zreal, off):
    p = np.asarray(p, float)
    out = np.array([s * p[0], s * p[1], p[2] if zreal else s * p[2]])
    return out + (np.asarray(off, float) if off is not None else 0.0)


def robot_prims(geo: dict, s: float, keep_plates: bool = False) -> list[dict]:
    """robot-scale primitives of a geometry dict (v1 or v2 fields)."""
    out = []
    for p in geo["primitives"]:
        if p.get("zone") and not p.get("mat"):
            continue
        if p["name"].startswith("plate") and not keep_plates:
            continue
        zr, sr = bool(p.get("zreal")), bool(p.get("sreal"))
        k = 1.0 if sr else s
        q = dict(name=p["name"], mat=bool(p.get("mat")))
        if p["type"] == "box":
            h = np.asarray(p["h"], float)
            q.update(type="box", pos=_pt(p["c"], s, zr, p.get("c_off")).tolist(),
                     size=[k * h[0], k * h[1], h[2] if (zr or sr) else s * h[2]],
                     quat=_quat_euler(p.get("roll", 0.0), p.get("pitch", 0.0), p.get("yaw", 0.0)).tolist())
        elif p["type"] == "cap":
            a, b = _pt(p["a"], s, zr, p.get("a_off")), _pt(p["b"], s, zr, p.get("b_off"))
            q.update(type="capsule", pos=(0.5 * (a + b)).tolist(), size=[k * p["r"], 0.5 * float(np.linalg.norm(b - a)), 0.0],
                     quat=_quat_z_to(b - a).tolist())
        elif p["type"] == "seg":
            a, b = _pt(p["a"], s, zr, p.get("a_off")), _pt(p["b"], s, zr, p.get("b_off"))
            q.update(type="box", pos=(0.5 * (a + b)).tolist(), size=[0.5 * float(np.linalg.norm(b - a)), k * p["hw"], k * p["ht"]],
                     quat=_quat_from_xz(b - a).tolist())
        elif p["type"] == "cyl":
            c = _pt(p["c"], s, zr, p.get("c_off"))
            q.update(type="cylinder", pos=c.tolist(), size=[k * p["r"], (p["hh"] if (zr or sr) else s * p["hh"]), 0.0], quat=[1.0, 0.0, 0.0, 0.0])
        else:
            raise ValueError(p["type"])
        out.append(q)
    return out


def geometry_path(root: str, task: str, variant: str | None = None) -> str:
    v = variant or os.environ.get("P3_GEO_V2", "geometry_v2.json")
    return os.path.join(root, "obstacles", task, v)


# ----------------------------------------------------------------------------- per-clip scene from a prepared motion

def _foot_geoms(m, bname: str):
    import mujoco
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g] + m.geom_conaffinity[g] > 0] or          [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
    loc = np.mean([m.geom_pos[g] for g in gs], 0)
    low = min(m.geom_pos[g][2] - (m.geom_size[g][2] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else m.geom_size[g][0]) for g in gs)
    return b, loc, float(loc[2] - low)


def sole_points(m, body_pos, body_quat, robot_feet: tuple[str, str]):
    """-> ([T, 2, 3] centre of each foot's collision geoms (world), [T, 2] sole bottom height (flat-foot estimate)).
    body_pos / body_quat: motion arrays (mjlab layout, body id - 1)."""
    import mujoco
    T = body_pos.shape[0]
    out = np.zeros((T, 2, 3)); bott = np.zeros((T, 2))
    for k, bname in enumerate(robot_feet):
        b, loc, above = _foot_geoms(m, bname)
        R = np.zeros(9)
        for t in range(T):
            mujoco.mju_quat2Mat(R, body_quat[t, b - 1])
            out[t, k] = body_pos[t, b - 1] + R.reshape(3, 3) @ loc
        bott[:, k] = out[:, k, 2] - above
    return out, bott


def _runs(mask):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(idx) > 1)
    st = np.r_[idx[0], idx[cut + 1]]
    en = np.r_[idx[cut], idx[-1]]
    return list(zip(st.tolist(), en.tolist()))


def stakes_from_motion(foot_plate_50: np.ndarray, soles: np.ndarray, merge_d: float = 0.20) -> list[dict]:
    """One stake per plate stance (runs of foot_plate >= 0 per foot), centred on the mean sole centre of the stance;
    stances closer than merge_d share one stake."""
    cand = []
    for k in range(2):
        for a, b in _runs(foot_plate_50[:, k] >= 0):
            if b - a < 2:
                continue
            xy = soles[a:b + 1, k, :2].mean(0)
            cand.append(dict(x=float(xy[0]), y=float(xy[1]), foot=k, f0=int(a), f1=int(b), plate=int(np.bincount(foot_plate_50[a:b + 1, k]).argmax())))
    cand.sort(key=lambda c: c["f0"])
    out = []
    for c in cand:
        for o in out:
            if np.hypot(o["x"] - c["x"], o["y"] - c["y"]) < merge_d:
                n = o.setdefault("_n", 1)
                o["x"] = (o["x"] * n + c["x"]) / (n + 1); o["y"] = (o["y"] * n + c["y"]) / (n + 1); o["_n"] = n + 1
                o["f1"] = max(o["f1"], c["f1"]); o.setdefault("also", []).append(dict(foot=c["foot"], f0=c["f0"], f1=c["f1"]))
                break
        else:
            out.append(dict(c))
    for o in out:
        o.pop("_n", None)
        o.update(top=STAKE_H, r=STAKE_D / 2)
    return out


def cut_mat(mat: dict, soles: np.ndarray, below_ok: float = 0.02, margin: float = 0.03, travel_sign: float = -1.0) -> dict:
    """the earlier gap-jump-vault course rule: the mat (no-step zone over the pit) is cut back where a reference sole would be more than
    below_ok under its top (take-off / landing feet).  mat: robot-scale box prim (axis-aligned); soles [T, 2, 3]
    (sole centres; z = sole height is taken as centre z - offset by the caller)."""
    c = np.asarray(mat["pos"], float); h = np.asarray(mat["size"], float)
    x0, x1 = c[0] - h[0], c[0] + h[0]
    top = c[2] + h[2]
    for t in range(soles.shape[0]):
        for k in range(2):
            p = soles[t, k]
            if p[2] < top - below_ok and abs(p[1] - c[1]) < h[1] and x0 - 0.10 < p[0] < x1 + 0.10:
                # which side of the pit centre: shrink that edge to beyond the foot (+ margin + half foot ~0.10 m)
                if p[0] > c[0]:
                    x1 = min(x1, p[0] - 0.10 - margin)
                else:
                    x0 = max(x0, p[0] + 0.10 + margin)
    if x1 - x0 < 0.2:
        x0, x1 = c[0] - 0.1, c[0] + 0.1
    out = dict(mat)
    out["pos"] = [0.5 * (x0 + x1), float(c[1]), float(c[2])]
    out["size"] = [0.5 * (x1 - x0), float(h[1]), float(h[2])]
    out["cut_m"] = round(float(2 * h[0] - (x1 - x0)), 3)
    return out


def build_clip_scene(task: str, geo: dict, s: float, m, motion: dict, foot_plate_50: np.ndarray | None,
                     robot_feet: tuple[str, str]) -> dict:
    """per-clip scene dict (robot scale, motion frame) from the prepared 50 Hz motion."""
    prims = robot_prims(geo, s)
    soles, bott = sole_points(m, motion["body_pos_w"], motion["body_quat_w"], robot_feet)
    out = dict(task=task, scale=float(s), prims=prims, stakes=[], info={})
    root = motion["body_pos_w"][:, 0]
    out["info"]["travel"] = (root[-1, :2] - root[0, :2]).tolist()
    if task.startswith(STAKE_TASKS) and foot_plate_50 is not None:
        st = stakes_from_motion(foot_plate_50, soles)
        out["stakes"] = st
        for i, k in enumerate(st):
            out["prims"].append(dict(name=f"stake{i}", type="cylinder", pos=[k["x"], k["y"], STAKE_H / 2],
                                     size=[STAKE_D / 2, STAKE_H / 2, 0.0], quat=[1.0, 0.0, 0.0, 0.0], mat=False))
    for i, p in enumerate(prims):
        if p.get("mat"):
            sb = soles.copy(); sb[..., 2] = bott          # sole centre xy, sole bottom z
            out["prims"][i] = cut_mat(p, sb)
    return out


def load_scene(motion_file: str) -> dict | None:
    j = motion_file.replace("_motion.npz", "_scene.json")
    return json.load(open(j, encoding="utf-8")) if os.path.exists(j) else None
