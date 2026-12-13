"""B3 (lite): GroundLinkNet (Han et al., SIGGRAPH Asia 2023; MIT code, external/GroundLink) on our motions.

Input conversion BVH -> GroundLink "poses" (F, 23, 3) at 250 Hz:
  * The BVH rest pose of all three FZMotion skeleton exports is a T-pose in the SMPL-X canonical axes (y up, subject's
    left +x, facing +z), so SMPL-X joint rotations = BVH global joint rotations; local = parent^T child on the
    SMPL-X tree (no SMPL-X body model needed).  Map: pelvis Hips; spine1..3 the spine chain (repeated when shorter);
    neck Neck; head Head; collar *Shoulder; shoulder *Arm; elbow *ForeArm; wrist *Hand; hip *UpLeg; knee *Leg;
    ankle *Foot; foot *ToeBase / *Toe (else = ankle).
  * World: GroundLink is z up and its subjects face -x (sample trial: root forward (-0.99, -0.07, 0.03)); every trial
    is rotated about the vertical so that its mean heading is -x.  pelvis input = (0, 0, pelvis height above the
    floor), exactly what GroundLink's preprocess produces (it removes the horizontal pelvis position).
  * 120 -> 250 Hz: slerp of every rotation, linear pelvis height; predictions sampled back at the mocap frames.
Model: checkpoint pretrained_s7_noshape (the authors' demo model; no body-shape input).  Output per foot (L, R):
CoP (3) + GRF (3, kN, z vertical).  GroundLinkNet has no mass input -> stored raw (pred_gl) and scaled by
m_subject / 66.8 kg (mean mass of its six training subjects; pred_glm).
Adds pred_gl, pred_glm (T, 2) vertical N to Results_IJRR/b3/clips/<clip>.npz (written by b3_physics.py).

  uv run --no-project --python 3.11 --with "numpy<2" --with scipy --with torch --index-url https://download.pytorch.org/whl/cpu
     --extra-index-url https://pypi.org/simple python -I tools/b3_groundlink.py [--clips ...]
"""
from __future__ import annotations

import argparse, glob, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.dirname(HERE)
GL = os.path.join(P3, "external", "GroundLink")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(GL, "UnderPressure"))
from bvh_fk import load as bvh_load  # noqa: E402

CLIPS = os.path.join(P3, "Results_IJRR", "b3", "clips")
CKPT = os.path.join(GL, "GRF", "checkpoint", "pretrained_s7_noshape.tar")
GL_TRAIN_MASS = float(np.mean([69.81, 66.68, 53.07, 71.67, 90.7, 48.99]))   # S1-S6 (Predict.ipynb), s7 held out
FPS_GL = 250.0
SMPLX = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
         "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
         "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"]
PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


def _rot(axis, deg):
    return Rot.from_euler(axis.lower(), np.deg2rad(deg)[:, None]).as_matrix()


def bvh_global(path):
    """-> names, global rotations (F, J, 3, 3) in BVH axes, joint positions (F, J, 3) m, dt"""
    J, D, dt = bvh_load(path)
    n = len(D)
    G, P = {}, {}
    col = 0
    for j, jj in enumerate(J):
        R = np.tile(np.eye(3), (n, 1, 1))
        pos = np.tile(jj.get("off", np.zeros(3)), (n, 1)).astype(float)
        for c in jj.get("ch", []):
            v = D[:, col]; col += 1
            if c.endswith("position"):
                pos[:, "XYZ".index(c[0])] = v
            else:
                R = R @ _rot(c[0], v)
        if jj["parent"] < 0:
            G[j], P[j] = R, pos
        else:
            p = jj["parent"]
            P[j] = P[p] + np.einsum("nij,nj->ni", G[p], pos)
            G[j] = G[p] @ R
    names = [jj["name"] for jj in J]
    return names, np.stack([G[j] for j in range(len(J))], 1), np.stack([P[j] for j in range(len(J))], 1) / 100.0, dt


def to_groundlink(path):
    names, G, P, dt = bvh_global(path)
    parents = _parents(path)
    idx = lambda *c: next(names.index(x) for x in c if x in names)
    neck, hips = idx("Neck"), idx("Hips")
    chain = []
    j = parents[neck]
    while j != hips and j >= 0:
        chain.append(j); j = parents[j]
    chain = chain[::-1] or [hips]                      # spine joints from the pelvis up
    sp = [chain[0], chain[min(1, len(chain) - 1)], chain[min(2, len(chain) - 1)]]
    m = {"pelvis": hips, "spine1": sp[0], "spine2": sp[1], "spine3": sp[2], "neck": neck, "head": idx("Head")}
    for s, S in (("left", "Left"), ("right", "Right")):
        m.update({f"{s}_hip": idx(S + "UpLeg"), f"{s}_knee": idx(S + "Leg"), f"{s}_ankle": idx(S + "Foot"),
                  f"{s}_foot": idx(S + "ToeBase", S + "Toe", S + "Foot"), f"{s}_collar": idx(S + "Shoulder"),
                  f"{s}_shoulder": idx(S + "Arm"), f"{s}_elbow": idx(S + "ForeArm"), f"{s}_wrist": idx(S + "Hand")})
    Gs = G[:, [m[k] for k in SMPLX]]                                    # (F, 22, 3, 3) BVH axes (y up)
    # world: BVH (x, y up, z) -> GroundLink z up: rotation about x by +90 deg, then heading so the subject faces -x
    Rx = Rot.from_euler("x", 90, degrees=True).as_matrix()
    root = Rx @ Gs[:, 0]
    fwd = root[:, :, 2]                                                 # body +z (forward) in the world
    yaw = np.arctan2(fwd[:, 1].mean(), fwd[:, 0].mean())
    Rh = Rot.from_euler("z", np.pi - yaw).as_matrix()                   # mean heading -> -x
    root = Rh @ root
    local = np.einsum("fjba,fjbc->fjac", Gs[:, PARENT[1:]], Gs[:, 1:])  # parent^T child
    pel = P[:, hips]
    height = pel[:, 1] - _floor(P, names)
    return root, local, height, dt


def _floor(P, names):
    feet = [i for i, n in enumerate(names) if "Foot" in n or "Toe" in n]
    return float(np.percentile(P[:, feet, 1].min(1), 5))


def _parents(path):
    return [jj["parent"] for jj in bvh_load(path)[0]]


def resample(root, local, height, dt):
    F = len(root)
    t0 = np.arange(F) * dt
    t1 = np.arange(0, t0[-1] + 1e-9, 1.0 / FPS_GL)
    out = np.zeros((len(t1), 23, 3))
    out[:, 0, 2] = np.interp(t1, t0, height)
    out[:, 1] = Slerp(t0, Rot.from_matrix(root))(t1).as_rotvec()
    for j in range(local.shape[1]):
        out[:, 2 + j] = Slerp(t0, Rot.from_matrix(local[:, j]))(t1).as_rotvec()
    return out, t0, t1


def main():
    import torch
    import models  # external/GroundLink/UnderPressure
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    a = ap.parse_args()
    with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype]):
        ck = torch.load(CKPT, weights_only=True, map_location="cpu")
    net = models.DeepNetwork(state_dict=ck["model"]).eval()
    files = sorted(glob.glob(os.path.join(CLIPS, "*.npz")))
    if a.clips:
        files = [f for f in files if os.path.basename(f)[:-4] in a.clips]
    for f in files:
        clip = os.path.basename(f)[:-4]
        task = clip.rsplit("_", 2)[0]
        bvh = os.path.join(P3, "Human metrics", "Data", task, "BVH", clip + ".bvh")
        root, local, height, dt = to_groundlink(bvh)
        poses, t0, t1 = resample(root, local, height, dt)
        with torch.no_grad():
            y = net.GRFs(torch.tensor(poses, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()   # (F250, 2, 6)
        fz = 1000.0 * y[:, :, 5]                                        # kN -> N, vertical
        pred = np.stack([np.interp(t0, t1, fz[:, k]) for k in range(2)], 1)
        d = dict(np.load(f))
        d["pred_gl"] = np.maximum(pred, 0.0)
        d["pred_glm"] = d["pred_gl"] * float(d["mass"]) / GL_TRAIN_MASS
        np.savez_compressed(f, **d)
    print(len(files), "clips")


if __name__ == "__main__":
    main()
