"""In-house retargeting of the human BVH to G1, ZhiXinger (Z2_pro), ZhiXingerLite (Z2 Lite) and T800, force-plate informed (v2).

Mapping: uniform scale s = robot leg / human leg; the robot hip centres sit on the scaled human hip joints; one
  vertical reference (human ankle over a flat stance -> robot ankle height above its sole); the feet are moved
  sideways by the hip-width difference so the legs stay as parallel as the human's.
Contacts: feet from the motion (planted / lenient), refined by the force plates: plate data from the joint csv
  (columns whose 3rd header row is 'ForcePlate'; the earlier stake and bridge courses rows repeat 'Frame, Time' -> 2-column shift), the
  1000 Hz plate file where the joint csv lost the plate; foot <-> plate from the Supplement table; BVH frame =
  mocap frame + align_k (QC).  Hands: wrist still while the hips move.
Targets: pelvis pose, torso orientation, thigh / shank / upper-arm / forearm DIRECTIONS (applied at the robot's own
  joints), rolling stance locks (heel or toe edge pinned, yaw / roll held; extended heel strike .. toe-off,
  0.15 s edge blends), hand holds.
Step 1 (Kinematic/): per-frame IK (mink) as initial guess, then a whole-trajectory Gauss-Newton optimisation over
  all frames (banded Cholesky): tracking + posture + smoothness (2nd differences; legs and arms weaker so fast human
  motion stays) + active-set joint limits (human-like retargeting ranges inside the hardware ranges, which exclude the
  second hip / shoulder solution) + every sole corner above the floor.
Step 2 (Dynamic/): the same optimisation plus COM dynamics: the COM acceleration is pulled onto what the contacts
  can produce (ballistic in flight; unilateral + friction pyramid on the feet; <= 0.5 BW per holding hand) and,
  where every supporting foot stands on a plate, onto the measured GRF / human mass (x s on the human clock).

  uv run --no-project --python 3.11 --with numpy --with scipy --with mujoco --with mink --with "qpsolvers[daqp]"
     python -I tools/retarget.py <workspace root> --robots G1 ZhiXinger T800 [--clips ...] [--workers N] [--force]
Outputs: Retargeted_<robot>/{Kinematic,Dynamic}/<Task>/<clip>.npz (+ Dynamic/..._report.json), retarget_summary.csv
"""
from __future__ import annotations

import argparse, glob, json, os, sys, xml.etree.ElementTree as ET
import numpy as np
import mujoco
import mink
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bvh_fk import load as bvh_load, fk as bvh_fk  # noqa: E402

G = 9.81
MU = 0.6
P3 = os.path.dirname(HERE)
ROBOTS = {
    "G1": dict(
        xml=os.path.join(P3, "..", "the earlier stake and bridge courses", "Supplement", "g1_new_1102", "g1_mjlab_1.6.0", "g1_mjlab_full.xml"),
        pelvis="pelvis", torso="torso_link", hip=("left_hip_pitch_link", "right_hip_pitch_link"), hiproll=("left_hip_roll_link", "right_hip_roll_link"),
        knee=("left_knee_link", "right_knee_link"), ankle=("left_ankle_roll_link", "right_ankle_roll_link"),
        elbow=("left_elbow_link", "right_elbow_link"), hand=("left_wrist_yaw_link", "right_wrist_yaw_link"),
        wrist=("left_wrist_roll_link", "right_wrist_roll_link"),
        thigh=("left_hip_yaw_link", "right_hip_yaw_link"), uarm=("left_shoulder_yaw_link", "right_shoulder_yaw_link"),
        sole=np.array([[0.13, 0.028, -0.035], [0.13, -0.028, -0.035], [-0.055, 0.022, -0.035], [-0.055, -0.022, -0.035]]),
        palm=(np.array([0.11, -0.01, 0.0]), np.array([0.11, 0.01, 0.0])), urdf=None, mount="G1"),
    "ZhiXinger": dict(
        xml=os.path.join(P3, "robots", "z2_pro", "z2_pro.xml"),
        pelvis="base_link", torso="waist_roll_link", hip=("L_hip_pitch_link", "R_hip_pitch_link"), hiproll=("L_hip_roll_link", "R_hip_roll_link"),
        knee=("L_knee_link", "R_knee_link"), ankle=("L_ankle_roll_link", "R_ankle_roll_link"),
        elbow=("L_elbow_link", "R_elbow_link"), hand=("L_wrist_yaw_link", "R_wrist_yaw_link"),
        wrist=("L_wrist_roll_link", "R_wrist_roll_link"),
        thigh=("L_hip_yaw_link", "R_hip_yaw_link"), uarm=("L_shoulder_yaw_link", "R_shoulder_yaw_link"),
        sole=np.array([[0.155, 0.05, -0.048], [0.155, -0.05, -0.048], [-0.08, 0.05, -0.048], [-0.08, -0.05, -0.048]]),
        palm=(np.array([0.08, 0.0, 0.0]), np.array([0.08, 0.0, 0.0])),
        urdf=os.path.join(P3, "robots", "z2_pro", "z2_pro_float.urdf"),
        coll=os.path.join(P3, "robots", "z2_pro", "z2_pro_mjlab.xml"), mount="ZhiXinger"),
    "ZhiXingerLite": dict(        # in-house Z2 Lite (29 DOF, same link names as Z2_pro; Revo2 hands fixed, tools/make_z2_lite_model.py)
        xml=os.path.join(P3, "robots", "z2_lite", "z2_lite.xml"),
        pelvis="base_link", torso="waist_roll_link", hip=("L_hip_pitch_link", "R_hip_pitch_link"), hiproll=("L_hip_roll_link", "R_hip_roll_link"),
        knee=("L_knee_link", "R_knee_link"), ankle=("L_ankle_roll_link", "R_ankle_roll_link"),
        elbow=("L_elbow_link", "R_elbow_link"), hand=("L_wrist_yaw_link", "R_wrist_yaw_link"),
        wrist=("L_wrist_roll_link", "R_wrist_roll_link"),
        thigh=("L_hip_yaw_link", "R_hip_yaw_link"), uarm=("L_shoulder_yaw_link", "R_shoulder_yaw_link"),
        sole=np.array([[0.13, 0.035, -0.045], [0.13, -0.035, -0.045], [-0.05, 0.035, -0.045], [-0.05, -0.035, -0.045]]),
        palm=(np.array([0.12, 0.0, 0.0]), np.array([0.12, 0.0, 0.0])),
        urdf=os.path.join(P3, "robots", "z2_lite", "z2_lite_float.urdf"),
        coll=os.path.join(P3, "robots", "z2_lite", "z2_lite_mjlab.xml"), mount="ZhiXingerLite"),
    "T800": dict(
        xml=os.path.join(P3, "robots", "t800", "t800.xml"),
        pelvis="LINK_BASE", torso="LINK_WAIST_YAW", hip=("LINK_HIP_PITCH_L", "LINK_HIP_PITCH_R"), hiproll=("LINK_HIP_ROLL_L", "LINK_HIP_ROLL_R"),
        knee=("LINK_KNEE_PITCH_L", "LINK_KNEE_PITCH_R"), ankle=("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R"),
        elbow=("LINK_ELBOW_PITCH_L", "LINK_ELBOW_PITCH_R"), hand=("LINK_WRIST_END_L", "LINK_WRIST_END_R"),
        wrist=("LINK_WRIST_END_L", "LINK_WRIST_END_R"),
        thigh=("LINK_HIP_YAW_L", "LINK_HIP_YAW_R"), uarm=("LINK_SHOULDER_YAW_L", "LINK_SHOULDER_YAW_R"),
        sole=np.array([[0.15, 0.05, -0.067], [0.15, -0.05, -0.067], [-0.105, 0.05, -0.067], [-0.105, -0.05, -0.067]]),
        palm=(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])), torso_cost=0.3,
        urdf=os.path.join(P3, "robots", "t800", "t800_float.urdf"),
        coll=os.path.join(P3, "robots", "t800", "t800_mjlab.xml")),   # training model (same tree), for RT_COLL_TRAIN
}
IKP = dict(n_iter=8, prev=0.3, damp=0.05, pel_pos=8.0, smooth=2.0, hip_yaw=0.1, swing_ori=2.0, st_speed=0.35, knee_pos=0.0, seg_ori=10.0, elb_pos=2.0, arm_ori=0.0, wri_pos=2.0, hold_cost=10.0, pel_z=8.0, root_damp=0.4, blend_s=0.15, foot_shift=True, lock_ext=True, ext_pre_s=0.25, ext_post_s=0.30)  # tunables
RAYS = np.array([[MU, MU, 1.0], [MU, -MU, 1.0], [-MU, MU, 1.0], [-MU, -MU, 1.0]])
ID_TAU_W = 0.05  # inverse dynamics: weight of the joint torques (/ effort limit) in the contact-force split, x body weight


# ----------------------------------------------------------------------------- robot

# shoulder: extension <= 1.75 rad still reaches a horizontal arm behind the body (pitch ~ pi/2 in the pitch-roll
# chain) but excludes reaching overhead "from behind" (the far side of the overhead singularity, 13-32 deg arm errors
# and ~6 rad switches); adduction across the body > 0.4 rad occurs in 0.002 % of the human frames
RANGE = dict(hip_pitch=(-2.6, 0.7), hip_abd=1.2, hip_add=0.5, hip_yaw=1.1, waist_yaw=1.0, shoulder_yaw=2.0,
             shoulder_ext=1.75, shoulder_add=0.5)


def retarget_range(name):
    """Human-like joint range for retargeting (left side; mirrored for the right)."""
    n = name.lower()
    left = n.startswith(("left", "l_")) or n.endswith("_l")
    if "hip_pitch" in n:
        return RANGE["hip_pitch"]
    if "hip_roll" in n:
        return (-RANGE["hip_add"], RANGE["hip_abd"]) if left else (-RANGE["hip_abd"], RANGE["hip_add"])
    if "hip_yaw" in n:
        return (-RANGE["hip_yaw"], RANGE["hip_yaw"])
    if "waist_yaw" in n:
        return (-RANGE["waist_yaw"], RANGE["waist_yaw"])
    if "shoulder_pitch" in n:                     # + = extension on all three robots
        return (-np.inf, RANGE["shoulder_ext"])
    if "shoulder_roll" in n:                      # left + = abduction
        return (-RANGE["shoulder_add"], np.inf) if left else (-np.inf, RANGE["shoulder_add"])
    if "shoulder_yaw" in n:
        return (-RANGE["shoulder_yaw"], RANGE["shoulder_yaw"])
    return (-np.inf, np.inf)


class Robot:
    def __init__(self, name):
        c = ROBOTS[name]
        self.name, self.c = name, c
        self.m = mujoco.MjModel.from_xml_path(c["xml"])
        self.d = mujoco.MjData(self.m)
        self.bid = lambda b: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, b)
        self.jnames = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, self.m.njnt)]
        self.hw_lo, self.hw_hi = self.m.jnt_range[1:, 0].copy(), self.m.jnt_range[1:, 1].copy()
        # retargeting ranges (inside the hardware ranges): the hip / shoulder yaw-roll-pitch chains have a second
        # solution for the same link pose (yaw +- pi, roll pi - r, pitch +- pi) inside the wide hardware ranges; IK
        # falls into it and the switches back are joint jumps of 2-3 rad.  Human-like ranges exclude it
        # (sign conventions shared by the three robots: hip pitch - = flexion, left roll + = abduction)
        for i, n in enumerate(self.jnames):
            lo, hi = retarget_range(n)
            self.m.jnt_range[i + 1] = [max(self.hw_lo[i], lo), min(self.hw_hi[i], hi)]
        self.lo, self.hi = self.m.jnt_range[1:, 0].copy(), self.m.jnt_range[1:, 1].copy()
        self.hip_yaw = [i for i, n in enumerate(self.jnames) if "hip_yaw" in n.lower()]
        self.effort = np.zeros(len(self.jnames))
        if c["urdf"]:
            lim = {j.get("name"): float(j.find("limit").get("effort")) for j in ET.parse(c["urdf"]).getroot().findall("joint")
                   if j.find("limit") is not None and j.find("limit").get("effort")}
            self.effort = np.array([lim[n] for n in self.jnames])
            vl = {j.get("name"): float(j.find("limit").get("velocity")) for j in ET.parse(c["urdf"]).getroot().findall("joint")
                  if j.find("limit") is not None and j.find("limit").get("velocity")}
            self.vlim = np.array([vl[n] for n in self.jnames])
        else:
            for a in range(self.m.nu):
                self.effort[self.m.actuator_trnid[a, 0] - 1] = self.m.actuator_forcerange[a, 1]
            # G1 (mjlab actuator classes by effort limit): 5020 37, 7520-14 32, 7520-22 20, 4010 22 rad/s; 2x5020 37
            vmap = {25.0: 37.0, 88.0: 32.0, 139.0: 20.0, 5.0: 22.0, 50.0: 37.0}
            self.vlim = np.array([vmap.get(round(float(e), 1), 30.0) for e in self.effort])
        self.mass = float(self.m.body_subtreemass[1])
        self.foot = tuple(self.bid(b) for b in c["ankle"])
        self.handb = tuple(self.bid(b) for b in c["hand"])
        mi = mujoco.MjModel.from_xml_path(c["xml"])
        for flag in ("mjDSBL_CONSTRAINT", "mjDSBL_PASSIVE", "mjDSBL_SPRING", "mjDSBL_DAMPER"):
            if hasattr(mujoco.mjtDisableBit, flag):
                mi.opt.disableflags |= int(getattr(mujoco.mjtDisableBit, flag))
        self.mi, self.di = mi, mujoco.MjData(mi)
        # geometry at the zero pose.  Hip centre: on the thigh line (hip-roll origin -> knee) at the height of the
        # hip-pitch axis (the sagittal pivot); the pelvis origin is placed relative to the hip centres (pel_off)
        q = np.zeros(self.m.nq); q[3] = 1; q[2] = 1.0
        self.fk(q)
        P = lambda b: self.d.xpos[self.bid(b)].copy()
        hc = []
        for k in range(2):
            ro, kn, pz = P(c["hiproll"][k]), P(c["knee"][k]), P(c["hip"][k])[2]
            u = (pz - ro[2]) / (kn[2] - ro[2])
            hc.append(ro + u * (kn - ro))
        self.hipc_local = [h - P(c["pelvis"]) for h in hc]   # pelvis frame = world at the zero pose
        self.hip_half = float(0.5 * np.linalg.norm(hc[0] - hc[1]))
        self.pel_off = P(c["pelvis"]) - 0.5 * (hc[0] + hc[1])
        self.leg = float(np.linalg.norm(hc[0] - P(c["knee"][0])) + np.linalg.norm(P(c["knee"][0]) - P(c["ankle"][0])))
        self.ankle_above_sole = float(-c["sole"][:, 2].min())
        self.th_len = [float(np.linalg.norm(hc[k] - P(c["knee"][k]))) for k in range(2)]
        self.sh_len = [float(np.linalg.norm(P(c["knee"][k]) - P(c["ankle"][k]))) for k in range(2)]
        self.ua_len = [float(np.linalg.norm(P(c["elbow"][k]) - P(c["uarm"][k]))) for k in range(2)]
        self.fa_len = [float(np.linalg.norm(P(c["wrist"][k]) - P(c["elbow"][k]))) for k in range(2)]

    def fk(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def com(self):
        return self.d.subtree_com[1].copy()

    def soles(self, k, d=None):
        d = self.d if d is None else d
        f = self.foot[k]
        return d.xpos[f] + self.c["sole"] @ d.xmat[f].reshape(3, 3).T


# ----------------------------------------------------------------------------- human

def pick(names, *cands):
    for c in cands:
        if c in names:
            return names.index(c)
    raise KeyError(cands)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frame_from(x_hint, z_hint):
    """Rotation matrices (T,3,3) with columns x, y, z: x ~ x_hint, z ~ z_hint (orthogonalised, z kept)."""
    z = unit(z_hint)
    y = unit(np.cross(z, x_hint))
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=-1)


def human_keys(bvh_path):
    J, D, dt = bvh_load(bvh_path)
    names, X = bvh_fk(J, D)
    X = X / 100.0
    X = X[:, :, [2, 0, 1]]  # lab (X lateral, Y up, Z along) -> robot world (x, y, z up); proper rotation
    g = lambda *c: X[:, pick(names, *c)]
    H = dict(
        hips=g("Hips"), lhip=g("LeftUpLeg"), rhip=g("RightUpLeg"), lknee=g("LeftLeg"), rknee=g("RightLeg"),
        lank=g("LeftFoot"), rank=g("RightFoot"), ltoe=g("LeftToe", "LeftToeBase"), rtoe=g("RightToe", "RightToeBase"),
        chest=g("Chest", "Spine2", "Spine1"), neck=g("Neck"), larm=g("LeftArm"), rarm=g("RightArm"),
        lelb=g("LeftForeArm"), relb=g("RightForeArm"), lwri=g("LeftHand"), rwri=g("RightHand"),
        lhtip=g("FZLeftMiddle1", "LeftHand_end", "LHandEnd_end", "LHandEnd", "LeftHand"),
        rhtip=g("FZRightMiddle1", "RightHand_end", "RHandEnd_end", "RHandEnd", "RightHand"),
    )
    foot_pts = {k: np.stack([g(*n) for n in names_l if any(x in names for x in n)], 1) for k, names_l in
                (("L", [("LeftFoot",), ("LeftToe", "LeftToeBase"), ("LToeEnd",)]), ("R", [("RightFoot",), ("RightToe", "RightToeBase"), ("RToeEnd",)]))}
    return H, foot_pts, dt


def runs(mask):
    out, t, T = [], 0, len(mask)
    while t < T:
        if mask[t]:
            s = t
            while t < T and mask[t]:
                t += 1
            out.append((s, t - 1))
        else:
            t += 1
    return out


def clean(mask, n):
    m = mask.copy()
    for s, e in runs(m):
        if e - s + 1 < n:
            m[s:e + 1] = False
    for s, e in runs(~m):
        if 0 < s and e < len(m) - 1 and e - s + 1 < 3:
            m[s:e + 1] = True
    return m


def human_leg(H):
    return float(np.median(np.linalg.norm(H["lhip"] - H["lknee"], axis=1) + np.linalg.norm(H["lknee"] - H["lank"], axis=1)))


def human_floor(FP):
    return float(np.percentile(np.minimum(FP["L"][:, :, 2].min(1), FP["R"][:, :, 2].min(1)), 2))


def human_stances(H, FP, dt, plates=(), want_pid=False):
    """Per foot: stance mask and support height (human scale, m).  plates: [(cx, cy, hx, hy, top)] of the raised force
    plates (obstacle geometry, --obstacles): a low stance on one of them gets the plate top, every other low stance
    (< 0.12 m) the floor."""
    T = len(H["hips"])
    st = np.zeros((T, 2), bool)
    sup = np.full((T, 2), np.nan)
    pid = np.full((T, 2), -1, int)
    floor = human_floor(FP)
    for k, s in enumerate("LR"):
        low = FP[s][:, :, 2].min(1)
        ank = H["lank" if s == "L" else "rank"]
        sp_ = gaussian_filter1d(np.linalg.norm(np.gradient(ank, axis=0), axis=1) / dt, 1.0)
        vz = gaussian_filter1d(np.gradient(low) / dt, 1.0)
        sxy = gaussian_filter1d(np.linalg.norm(np.gradient(ank[:, :2], axis=0), axis=1) / dt, 1.0)
        loc_min = np.array([low[max(t - 12, 0):t + 13].min() for t in range(T)])
        # planted (used for the locks): the ankle stands still, or - fast running / hopping on stakes - the foot is
        # at a local height minimum, vertically still and hardly moving horizontally (any support height)
        m = clean(sp_ < IKP["st_speed"], 4) | clean((low - loc_min < 0.02) & (np.abs(vz) < 0.3) & (sxy < 0.8), 4)
        st[:, k] = m
        for a, b in runs(m):
            h = float(np.median(low[a:b + 1])) - floor  # support height above the floor (same foot points)
            sup[a:b + 1, k] = 0.0 if h < 0.12 else h  # floor and (flush) plates -> flat floor
            if h < 0.12 and plates:
                xy = np.median(ank[a:b + 1, :2], axis=0)
                for ip, (cx, cy, hx, hy, top) in enumerate(plates):
                    if abs(xy[0] - cx) < hx + 0.03 and abs(xy[1] - cy) < hy + 0.03:
                        sup[a:b + 1, k] = top
                        pid[a:b + 1, k] = ip
                        break
    return (st, sup, pid) if want_pid else (st, sup)


def human_contacts(H, FP, dt, st, sup):
    """Lenient ground contact for the dynamics (heel strike and push-off included, any support height): the
    lowest foot point is at a local height minimum (within 3 cm), not moving fast vertically or horizontally."""
    T = len(H["hips"])
    ct = np.zeros((T, 2), bool)
    for k, s_ in enumerate("LR"):
        low = FP[s_][:, :, 2].min(1)
        ank = H["lank" if s_ == "L" else "rank"]
        vz = gaussian_filter1d(np.gradient(low) / dt, 1.0)
        sxy = gaussian_filter1d(np.linalg.norm(np.gradient(ank[:, :2], axis=0), axis=1) / dt, 1.0)
        loc_min = np.array([low[max(t - 15, 0):t + 16].min() for t in range(T)])
        ct[:, k] = clean((low - loc_min < 0.03) & (np.abs(vz) < 0.6) & (sxy < 1.5), 3) | st[:, k]
    return ct


NO_HANDS = ("BeamTraverse", "ThreeStepPoleRun", "FiveStepPoleRun")


def human_hands(H, FP, dt, task):
    """Hand support (climbing, vaulting, window): the wrist stands still for >= 8 frames while the hips move,
    above knee height, not in a T-pose."""
    T = len(H["hips"])
    hd = np.zeros((T, 2), bool)
    if task.startswith(NO_HANDS):
        return hd
    floor = float(np.percentile(np.minimum(FP["L"][:, :, 2].min(1), FP["R"][:, :, 2].min(1)), 2))
    hs = gaussian_filter1d(np.linalg.norm(np.gradient(H["hips"], axis=0), axis=1) / dt, 2.0)
    tpose = np.linalg.norm(H["lwri"] - H["rwri"], axis=1) > 1.3
    for k, w in enumerate(("lwri", "rwri")):
        sp_ = gaussian_filter1d(np.linalg.norm(np.gradient(H[w], axis=0), axis=1) / dt, 1.0)
        hd[:, k] = clean((sp_ < 0.3) & (hs > 0.2) & (H[w][:, 2] - floor > 0.4) & ~tpose, 8)
    return hd


# ----------------------------------------------------------------------------- force plates

PLATE_ON = 50.0   # N: plate loaded


def _read_rows(p):
    import csv as _csv
    raw = open(p, "rb").read()
    for enc in ("utf-8-sig", "gbk"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return list(_csv.reader(txt.splitlines()))


# release v2 (decision after the V1 validation): 1000 Hz frame offset fixed, foot <-> plate from the
# CoP, subject masses A = B = 72 kg.  RT_LEGACY=1 rebuilds the first release (Retargeted_Final v1) exactly.
LEGACY = os.environ.get("RT_LEGACY", "0") == "1"
COP_FEET = os.environ.get("RT_COP_FEET", "0" if LEGACY else "1") == "1"
TRIM_LIFT = os.environ.get("RT_TRIM_LIFT", "0" if LEGACY else "1") == "1"   # trim plate contact runs where the foot is up


def stream_offset(root, clip):
    """Frames the 1000 Hz MocapFrameID runs ahead of the joint-csv Frame.  Shortened exports (csv rows < take frame
    count) restart the csv Frame at 1 while the plate file keeps the take numbering (45 trials; checked by
    cross-correlating the two streams: offset = force_mocap_first - 1, +-3 frames).  Off with RT_LEGACY=1 or
    RT_STREAM_FIX=0 (the first release was built without it)."""
    if os.environ.get("RT_STREAM_FIX", "0" if LEGACY else "1") != "1":
        return 0
    q = qc_row(root, clip)
    try:
        rows, fc, first = int(float(q["csv_rows"])), int(float(q["csv_framecount"])), int(float(q["force_mocap_first"]))
    except (KeyError, ValueError):
        return 0
    return first - 1 if (rows < fc - 2 and first > 2) else 0


def plate_map(root, clip):
    """1000 Hz / event-table plate id -> id of the mocap export (QC/plate_map_1000hz.json: OHL-S sessions
    102-140, whose export omits plate 3 and renumbers 4-8 as 3-7).  Identity for every other trial."""
    p = os.path.join(root, "QC", "plate_map_1000hz.json")
    if not os.path.exists(p):
        return {}
    m = json.load(open(p, encoding="utf-8"))["map"].get(clip, {})
    return {int(k): int(v) for k, v in m.items()}


def read_plates(root, task, clip):
    """1000 Hz plate file -> per mocap frame (= joint-csv Frame) mean vertical force of every plate: {plate: Fz[frame]}"""
    trial = clip.rsplit("_", 1)[0]
    p = os.path.join(root, "Human metrics", "Data", task, "CSV", trial + "_ForcePlate_CleanUp.csv")
    if not os.path.exists(p):
        return {}
    R_ = _read_rows(p)
    W = len(R_[0])
    rows = []
    for r in R_[1:]:
        if len(r) < W - 1 or not r[0]:
            continue
        try:
            rows.append([float(x) if x != "" else np.nan for x in r[:W - 1]])
        except ValueError:
            continue
    A = np.array(rows)
    mf = A[:, 2].astype(int) - stream_offset(root, clip)
    keep = mf >= 0
    A, mf = A[keep], mf[keep]
    n = int(mf.max()) + 1
    cnt = np.maximum(np.bincount(mf, minlength=n), 1)
    out = {}
    for j in range(3, A.shape[1] - 8, 9):
        did = int(np.nanmedian(A[:, j]))
        fz = np.nan_to_num(A[:, j + 3])
        f = np.bincount(mf, weights=fz, minlength=n) / cnt
        miss = np.bincount(mf, minlength=n) == 0
        f[miss] = np.nan
        # short dropouts of the plate stream (<= 6 mocap frames) are interpolated
        idx = np.arange(n)
        okf = ~miss
        if okf.sum() > 2:
            for a, b in runs(miss):
                if a > 0 and b < n - 1 and b - a + 1 <= 6:
                    f[a:b + 1] = np.interp(idx[a:b + 1], [a - 1, b + 1], [f[a - 1], f[b + 1]])
        out[did] = f
    pm = plate_map(root, clip)
    return {pm.get(k, k): v for k, v in out.items()}


def read_joint_plates(root, task, clip):
    """Plate data from the joint csv (mocap export, 120 Hz, lab coordinates): columns whose 3rd header row is
    'ForcePlate', one block (Fx Fy Fz Mx My Mz CopX CopY CopZ) per plate 'ForcePlateN'.  Fy = vertical (lab Y up).
    the earlier stake and bridge courses exports repeat 'Frame, Time' at the start of every data row (data 2 columns right of the header);
    rows without the plate block are dropped plate frames (nan).  -> {plate: dict(F (n,3) N, cop (n,3) m)},
    frame numbers (n,)"""
    trial = clip.rsplit("_", 1)[0]
    p = os.path.join(root, "Human metrics", "Data", task, "CSV", trial + ".csv")
    if not os.path.exists(p):
        return {}, None
    R_ = _read_rows(p)
    li = next(i for i, r_ in enumerate(R_[:15]) if r_ and r_[0] == "Frame")
    typ, names, lab = R_[2], R_[3], R_[li]
    data = [r_ for r_ in R_[li + 1:] if r_ and r_[0] != ""]
    if data and len(data[0]) >= 4 and data[0][0] == data[0][2] and data[0][1] == data[0][3]:
        data = [r_[2:] for r_ in data]
    full = max(len(r_) for r_ in data)
    n = len(data)
    fr = np.array([float(r_[0]) for r_ in data]).astype(int)
    cols = {}
    for j in range(min(len(typ), len(names), len(lab))):
        if typ[j].strip() == "ForcePlate" and names[j].startswith("ForcePlate"):
            cols.setdefault(int(names[j][10:]), {})[lab[j]] = j
    out = {}
    for pid, cj in cols.items():
        if not all(k_ in cj for k_ in ("Fx", "Fy", "Fz", "CopX", "CopY", "CopZ")):
            continue
        A = np.full((n, 6), np.nan)
        for i, r_ in enumerate(data):
            if len(r_) < full:
                continue
            for c_, k_ in enumerate(("Fx", "Fy", "Fz", "CopX", "CopY", "CopZ")):
                v = r_[cj[k_]] if cj[k_] < len(r_) else ""
                if v != "":
                    try:
                        A[i, c_] = float(v)
                    except ValueError:
                        pass
        out[pid] = dict(F=A[:, :3], cop=A[:, 3:] / 1000.0)
    return out, fr


def parse_supplement(root, task, clip):
    """Supplement event table row of this trial -> [(foot 'L'/'R', plate id, event frame or None)].
    (The raw event tables use Chinese column labels: 力台 = force plate, 左/右脚 = left/right foot.)
    Events start at a marker cell '<subject>:<L|R>...'; the plate id is in the event label ('力台ID3', '力台_ID6'),
    or in the following '力台ID' columns (side from '左脚' / '右脚' in the header, else the marker's side; '4+6' =
    one foot across two plates); then the event frame.  '力台ID' columns outside an event (ladder start / landing)
    are taken with their own side."""
    import re
    pth = os.path.join(root, "Supplement", task + ".csv")
    if not os.path.exists(pth):
        return []
    R_ = _read_rows(pth)
    hdr = R_[0]
    trial = clip.rsplit("_", 1)[0]
    row = next((r_ for r_ in R_[1:] if r_ and r_[0] == trial), None)
    if row is None:
        return []
    mk = re.compile(r"^[A-Z]:(L|R)[A-Za-z]+$")
    pidre = re.compile(r"力台_?ID(\d+)")
    used = set()
    ev = []

    def ids(v):
        out_ = []
        for t_ in str(v).replace("＋", "+").split("+"):
            t_ = t_.strip()
            if t_.isdigit():
                out_.append(int(t_))
        return out_
    for j, v in enumerate(row):
        m = mk.match(v.strip()) if v else None
        if not m:
            continue
        side = m.group(1)
        if "Hand" in v:
            continue
        h = hdr[j] if j < len(hdr) else ""
        got = []
        mm = pidre.search(h)
        if mm:
            got.append((side, [int(mm.group(1))]))
        k = j + 1
        while k < len(hdr) and "力台ID" in hdr[k] and not pidre.search(hdr[k]):
            ft = "L" if "左" in hdr[k] else ("R" if "右" in hdr[k] else side)
            got.append((ft, ids(row[k]) if k < len(row) else []))
            used.add(k)
            k += 1
        frame = None
        if k < len(row):
            try:
                frame = int(float(row[k]))
            except ValueError:
                frame = None
        for ft, pl in got:
            for pid in pl:
                ev.append((ft, pid, frame))
    for k, h in enumerate(hdr):  # stand-alone plate-id columns (ladder start / landing)
        if k in used or "力台ID" not in h or pidre.search(h) or k >= len(row):
            continue
        if k > 0 and mk.match((row[k - 1] or "").strip() or "x"):
            continue
        ft = "L" if "左" in h else ("R" if "右" in h else None)
        if ft:
            for pid in ids(row[k]):
                ev.append((ft, pid, None))
    pm = plate_map(root, clip)
    return [(ft, pm.get(pid, pid), fr) for ft, pid, fr in ev]

_QC = {}


def qc_row(root, clip):
    if not _QC:
        import csv as _csv
        p = os.path.join(root, "QC", "qc_trials.csv")
        if os.path.exists(p):
            for r_ in _csv.DictReader(open(p, encoding="utf-8-sig")):
                _QC[r_["clip"]] = r_
    return _QC.get(clip, {})


# subject masses for the dynamics (kg).  C: given by the authors (CrouchedTraverse and BeamTraverse-Small were captured
# with a different, heavier subject C; so were the 3 BeamTraverse-Large C trials 004, 025, 028, kept).  B: 72 kg.
# A: 75.3 kg = quiet-standing plate load (158 trials, SD 1.0).
SUBJECT_MASS = {"A": 75.3, "B": 71.5, "C": 62.0} if LEGACY else {"A": 75.3, "B": 72.0, "C": 62.0}
SUBJECT_MASS_TASK = {("C", "CrouchedTraverse"): 101.5, ("C", "BeamTraverse-Small"): 101.5, ("C", "BeamTraverse-Large"): 101.5}


def human_mass(root, clip):
    """subject mass (kg) and its source"""
    task, sub = clip.rsplit("_", 2)[0], clip.rsplit("_", 1)[1]
    if (sub, task) in SUBJECT_MASS_TASK:
        return SUBJECT_MASS_TASK[(sub, task)], "reported (task)"
    if sub in SUBJECT_MASS:
        return SUBJECT_MASS[sub], ("plates (QC standing median)" if sub == "A" or (LEGACY and sub == "B") else "reported")
    return 70.0, "default"


def plate_runs(F, k, T, obstacle=()):
    """loaded runs of every plate on the BVH clock (frame = mocap frame + k); plates carrying an obstacle are
    static-load corrected, plates loaded through the obstacle (QC obstacle_plates) are skipped."""
    out = []
    for did, f in F.items():
        if str(did) in obstacle:
            continue
        have = np.isfinite(f)
        if have.sum() < 10:
            continue
        g = np.nan_to_num(f)
        ld = have & (g > PLATE_ON)
        if ld.sum() > 0.6 * have.sum():  # an obstacle stands on the plate: subtract its static load
            g = g - float(np.median(g[have])); ld = have & (g > PLATE_ON)
            if ld.sum() > 0.6 * have.sum():
                continue
        for a, b in runs(ld):
            a2, b2 = a + k, b + k
            if b2 < 0 or a2 >= T or b - a < 3:
                continue
            fz = np.zeros(T); fz[:] = np.nan
            idx = np.arange(max(a2, 0), min(b2, T - 1) + 1)
            fz[idx] = g[idx - k]
            out.append(dict(plate=did, a=max(a2, 0), b=min(b2, T - 1), fz=fz))
    return out


def align_events(F, ct, n_search=30):
    """BVH = mocap frame + k when QC has no alignment (search +-30 frames: stepping is periodic, a whole step off would also match): every loaded plate run must coincide with one foot's
    contact run (IoU, weighted by the run length)."""
    T = len(ct)
    best = (-1.0, 0)
    runs_ = []
    for did, f in F.items():
        g = np.nan_to_num(f)
        have = np.isfinite(f)
        ld = have & (g > PLATE_ON)
        if ld.sum() > 0.6 * have.sum():
            continue
        runs_ += [(a, b) for a, b in runs(ld) if b - a >= 5]
    if not runs_:
        return None, 0.0
    foot_runs = [runs(ct[:, kk]) for kk in range(2)]
    for k in range(-n_search, n_search + 1):
        sc, wsum = 0.0, 0.0
        for a, b in runs_:
            a2, b2 = a + k, b + k
            L = b - a + 1
            wsum += L
            if b2 < 0 or a2 >= T:
                continue
            bi = 0.0
            for fr_ in foot_runs:
                for c0, c1 in fr_:
                    inter = min(b2, c1) - max(a2, c0) + 1
                    if inter > 0:
                        bi = max(bi, inter / (max(b2, c1) - min(a2, c0) + 1))
            sc += bi * L
        sc /= max(wsum, 1)
        if sc > best[0]:
            best = (sc, k)
    return best[1], best[0]


def merged_plates(root, task, clip):
    """Per plate on the mocap clock (joint-csv frame numbers): vertical force (N) from the joint csv where that plate
    was exported (not constant, row not dropped), else from the 1000 Hz plate file; horizontal force and the world
    CoP only from the joint csv (lab axes, nan where missing).  -> {plate: dict(fz, fxyz_lab, cop_lab, src)}"""
    J, fr = read_joint_plates(root, task, clip)
    C = read_plates(root, task, clip)
    n = 0
    if fr is not None and len(fr):
        n = int(fr.max()) + 1
    for f in C.values():
        n = max(n, len(f))
    out = {}
    for pid in sorted(set(J) | set(C)):
        fz = np.full(n, np.nan); fx = np.full((n, 3), np.nan); cop = np.full((n, 3), np.nan)
        src = np.zeros(n, int)                     # 1 = joint csv, 2 = 1000 Hz file
        if pid in J:
            Fj, Cj = J[pid]["F"], J[pid]["cop"]
            fy = Fj[:, 1]
            ok = np.isfinite(fy)
            if ok.sum() and np.nanmax(fy[ok]) - np.nanmin(fy[ok]) >= 1.0:   # the plate was exported
                idx = fr[ok]
                fz[idx] = fy[ok]; fx[idx] = Fj[ok]; cop[idx] = Cj[ok]; src[idx] = 1
        if pid in C:
            f = C[pid]
            miss = ~np.isfinite(fz[:len(f)]) & np.isfinite(f)
            fz[:len(f)][miss] = f[miss]; src[:len(f)][miss] = 2
        out[pid] = dict(fz=fz, fxyz_lab=fx, cop_lab=cop, src=src)
    return out


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.sum((p - a) * ab, -1) / np.maximum(np.sum(ab * ab, -1), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def cop_foot(d, a0, b0, k, H, f_min=150.0, near=0.08, far=0.15):
    """Foot ('L'/'R') standing on one loaded plate run (mocap frames a0..b0) from the plate CoP (joint csv, robot
    axes), or None if the CoP does not single out one foot.  Foot = segment from 7 cm behind the ankle to the toe
    (horizontal); one foot must be <= 8 cm from the median CoP and the other > 15 cm (validated on 2154
    single-foot runs, tools/validate_human.py).  Plates carrying an obstacle: person CoP = (cop F - cop0 F0) / (F - F0)."""
    fz, cop, src = d["fz"], d["cop_lab"], d["src"]
    have = np.isfinite(fz) & (src == 1) & np.isfinite(cop).all(1)
    base_f, base_c = 0.0, np.zeros(3)
    nf = np.isfinite(fz).sum()
    if have.sum() > 10 and (np.nan_to_num(fz) > PLATE_ON).sum() > 0.6 * max(nf, 1):
        f0 = float(np.median(fz[have]))
        calm = have & (np.abs(fz - f0) < 0.02 * max(f0, 1.0))
        if calm.sum() < 30:
            return None
        base_f, base_c = f0, np.median(cop[calm], axis=0)
    T = len(H["lank"])
    dl, dr = [], []
    for i in range(a0, b0 + 1):
        t = i + k
        if i < 0 or i >= len(fz) or t < 0 or t >= T or not have[i]:
            continue
        fp = fz[i] - base_f
        if fp < f_min:
            continue
        c = ((cop[i] * fz[i] - base_c * base_f) / fp)[[2, 0]]          # lab (X, Y up, Z) -> robot (x, y)
        for out, an, to in ((dl, "lank", "ltoe"), (dr, "rank", "rtoe")):
            ank, toe = H[an][t, :2], H[to][t, :2]
            u = toe - ank
            u = u / max(np.linalg.norm(u), 1e-6)
            out.append(float(_seg_dist(c, ank - 0.07 * u, toe)))
    if len(dl) < 5:
        return None
    ml, mr = float(np.median(dl)), float(np.median(dr))
    if ml <= near and mr > far:
        return "L"
    if mr <= near and ml > far:
        return "R"
    return None


def plate_contacts(root, task, clip, ct, hd, fps, H=None):
    """-> refined foot contacts, measured human GRF on the BVH clock (T,3 robot world axes, N; nan where not fully
    measured), info.  Plates from merged_plates (joint csv first, 1000 Hz file where it is missing).  The foot on
    each loaded plate run comes from the Supplement table (checked against the kinematic contacts); that foot's
    contact timing then comes from the plate.  'Measured' = every supporting foot stands on a loaded plate and no
    hand holds."""
    T = len(ct)
    info = dict(align=None, align_src=None, plate_runs=0, assigned=0, by_supplement=0, conflicts=[], measured_frames=0,
                vertical_from_1000hz_pct=None)
    PL = merged_plates(root, task, clip)
    if not PL:
        return ct, np.full((T, 3), np.nan), info
    q = qc_row(root, clip)
    try:
        k = int(float(q.get("align_k", "")))
        info["align_src"] = "qc"
    except ValueError:
        k, sc = align_events({pid: d["fz"] for pid, d in PL.items()}, ct)
        info["align_src"] = f"events (IoU {sc:.2f})"
        if k is None or sc < 0.5:
            return ct, np.full((T, 3), np.nan), info
    info["align"] = k
    obstacle = tuple((q.get("obstacle_plates") or "").split())
    sup = parse_supplement(root, task, clip)
    sup = list(dict.fromkeys(sup))
    ct2 = ct.copy()
    owner = np.zeros((T, 2), bool)
    total = np.zeros((T, 3)); total_ok = np.ones(T, bool); covered = np.zeros(T, bool)
    n_src = [0, 0]
    for pid, d in PL.items():
        if str(pid) in obstacle:
            continue
        g = np.nan_to_num(d["fz"]); have = np.isfinite(d["fz"])
        if have.sum() < 10:
            continue
        ld = have & (g > PLATE_ON)
        if ld.sum() > 0.6 * have.sum():  # an obstacle stands on the plate: subtract its static load
            base = float(np.median(g[have])); g = g - base; ld = have & (g > PLATE_ON)
            if ld.sum() > 0.6 * have.sum():
                continue
            d = dict(d, fxyz_lab=d["fxyz_lab"] * np.nan)
        for a0, b0 in runs(ld):
            if b0 - a0 < 3:
                continue
            a, b = a0 + k, b0 + k
            if b < 0 or a >= T:
                continue
            a, b = max(a, 0), min(b, T - 1)
            info["plate_runs"] += 1
            ent = [e for e in sup if e[1] == pid]
            if len({e[0] for e in ent}) > 1 and any(e[2] is not None for e in ent):  # both feet listed: nearest event
                fr_mid = 0.5 * (a0 + b0)
                best = min((e for e in ent if e[2] is not None), key=lambda e: abs(e[2] - fr_mid))
                feet = sorted({e[0] for e in ent if e[2] == best[2]} or {best[0]})
            else:
                feet = sorted({e[0] for e in ent})
            ov = [ct[a:b + 1, kk].mean() for kk in range(2)]
            cf = cop_foot(d, a0, b0, k, H) if COP_FEET and H is not None else None
            if cf is not None and feet != [cf]:      # the CoP clearly stands under one foot: it wins over the table
                info.setdefault("cop_overrides", []).append(f"plate{pid}@{a}: table {''.join(feet) or '-'}, CoP {cf}")
                feet = [cf]
            if feet:
                info["by_supplement"] += 1
                fk_ = ["LR".index(f_) for f_ in feet]
                if cf is None and len(fk_) == 1 and ov[fk_[0]] < 0.1 and ov[1 - fk_[0]] >= 0.6:   # table and motion disagree
                    info["conflicts"].append(f"plate{pid}@{a}: table {feet[0]}, motion {'LR'[1 - fk_[0]]}")
                    fk_ = [1 - fk_[0]]
            else:
                fk_ = [kk for kk in range(2) if ov[kk] >= 0.3]
            if not fk_:
                continue
            info["assigned"] += 1
            info.setdefault("loaded_runs", []).append(dict(plate=int(pid), feet=[int(x) for x in fk_], a=int(a), b=int(b)))
            for kk in fk_:
                a_c, b_c = a, b
                if TRIM_LIFT and H is not None and len(fk_) == 1:
                    # v2: the plate run (> 50 N, +-1-3 frames of sync) may outlast the foot: drop the end
                    # frames where the lowest foot point (ankle / toe) is > 6 cm above its lowest point in the run
                    an_, to_ = ("lank", "ltoe") if kk == 0 else ("rank", "rtoe")
                    low = np.minimum(H[an_][a:b + 1, 2], H[to_][a:b + 1, 2])
                    on_ = low <= low.min() + 0.06
                    i_on = np.flatnonzero(on_)
                    a_c, b_c = a + int(i_on[0]), a + int(i_on[-1])
                    info["trimmed_frames"] = info.get("trimmed_frames", 0) + (b - a) - (b_c - a_c)
                if len(fk_) == 1:
                    for c0, c1 in runs(ct[:, kk]):
                        if c1 >= a - 3 and c0 <= b + 3:
                            ct2[c0:c1 + 1, kk] = False
                ct2[a_c:b_c + 1, kk] = True
                owner[a:b + 1, kk] = True
            seg = np.arange(a, b + 1) - k
            fl = d["fxyz_lab"][seg]
            f3 = np.c_[fl[:, 2], fl[:, 0], g[seg]]               # lab (X lateral, Y up, Z along) -> robot (x, y, z)
            hor_ok = np.isfinite(fl).all(1) & (d["src"][seg] == 1)
            f3[~hor_ok, :2] = np.nan
            total[a:b + 1] += np.nan_to_num(f3)
            total_ok[a:b + 1] &= hor_ok
            covered[a:b + 1] = True
            n_src[0] += int((d["src"][seg] == 1).sum()); n_src[1] += int((d["src"][seg] == 2).sum())
    hands = hd.any(1) if hd is not None else np.zeros(T, bool)
    meas = covered & ct2.any(1) & ~hands & np.all(~ct2 | owner, axis=1)
    grf = np.full((T, 3), np.nan)
    grf[meas, 2] = total[meas, 2]
    both = meas & total_ok
    grf[both, :2] = total[both, :2]
    info["measured_frames"] = int(meas.sum())
    info["measured_horizontal_frames"] = int(both.sum())
    info["vertical_from_1000hz_pct"] = round(100.0 * n_src[1] / max(sum(n_src), 1), 1)
    return ct2, grf, info

# ----------------------------------------------------------------------------- step 1: IK

def retarget_ik(R, H, FP, dt, st, sup, root_shift=None, lock=None, n_iter=None, ct=None, hd=None, hsup=None, sup_ank=None):
    n_iter = IKP["n_iter"] if n_iter is None else n_iter
    """-> qpos (T, nq) wxyz.  root_shift (T,3): added to the pelvis target (step 2).  lock: stance ankle targets."""
    c = R.c
    T = len(H["hips"])
    hum_leg = float(np.median(np.linalg.norm(H["lhip"] - H["lknee"], axis=1) + np.linalg.norm(H["lknee"] - H["lank"], axis=1)))
    s = R.leg / hum_leg * SCALE_MULT
    floor = human_floor(FP)
    # vertical reference: the human ankle over a flat stance maps to the robot ankle height above its sole
    sa_ = sup if sup_ank is None else sup_ank   # RT_PLATES=floor passes the plate-aware support here
    fl_ = np.r_[H["lank"][st[:, 0] & (sa_[:, 0] == 0), 2], H["rank"][st[:, 1] & (sa_[:, 1] == 0), 2]]
    h_ank = float(np.median(fl_)) - floor if len(fl_) else float(np.percentile(np.minimum(H["lank"][:, 2], H["rank"][:, 2]), 5)) - floor
    dz = R.ankle_above_sole - s * h_ank
    sh = np.zeros((T, 3)) if root_shift is None else root_shift
    off3 = np.array([0, 0, floor])
    P = lambda k: (H[k] - off3) * s + sh + np.array([0, 0, dz])
    # frames
    pel_R = frame_from(np.cross(H["lhip"] - H["rhip"], H["chest"] - H["hips"]), H["chest"] - H["hips"])
    if IKP["foot_shift"]:
        lat = pel_R[:, :, 1].copy(); lat[:, 2] = 0.0; lat = unit(lat)
        dw = R.hip_half - 0.5 * s * float(np.median(np.linalg.norm(H["lhip"] - H["rhip"], axis=1)))
        H = dict(H)
        for key, sg in (("lknee", 1), ("lank", 1), ("ltoe", 1), ("rknee", -1), ("rank", -1), ("rtoe", -1)):
            H[key] = H[key] + sg * (dw / s) * lat

    tor_R = frame_from(np.cross(H["larm"] - H["rarm"], H["neck"] - H["chest"]), H["neck"] - H["chest"])
    up = np.tile([0, 0, 1.0], (T, 1))
    seg_R = {}
    for side, (hp, kn, an) in (("l", ("lhip", "lknee", "lank")), ("r", ("rhip", "rknee", "rank"))):
        th = H[hp] - H[kn]; sh_ = H[kn] - H[an]
        n = np.cross(th, -sh_)                       # leg-plane normal (lateral when the knee bends forward)
        lat = pel_R[:, :, 1]
        bad = np.linalg.norm(n, axis=1) < 0.02 * np.linalg.norm(th, axis=1) * np.linalg.norm(sh_, axis=1)
        n = np.where(bad[:, None], lat, unit(n))
        n = np.where((np.sum(n * lat, axis=1) < 0)[:, None], -n, n)   # keep it pointing to the robot's left
        for name, axis in (("th", th), ("sh", sh_)):
            z = unit(axis); y = unit(n - np.sum(n * z, axis=1, keepdims=True) * z); x = np.cross(y, z)
            seg_R[side + name] = np.stack([x, y, z], axis=-1)
    tlat = tor_R[:, :, 1]
    for side, (shd, elb, wri) in (("l", ("larm", "lelb", "lwri")), ("r", ("rarm", "relb", "rwri"))):
        ua = H[shd] - H[elb]; fa = H[wri] - H[elb]
        n = np.cross(fa, ua)
        bad = np.linalg.norm(n, axis=1) < 0.05 * np.linalg.norm(ua, axis=1) * np.linalg.norm(fa, axis=1)
        n = np.where(bad[:, None], tlat, unit(n))
        n = np.where((np.sum(n * tlat, axis=1) < 0)[:, None], -n, n)
        z = unit(ua); y = unit(n - np.sum(n * z, axis=1, keepdims=True) * z); x = np.cross(y, z)
        seg_R[side + "ua"] = np.stack([x, y, z], axis=-1)            # upper arm: long axis = +z (towards the shoulder)
        x = unit(fa); y = unit(n - np.sum(n * x, axis=1, keepdims=True) * x); z = np.cross(x, y)
        seg_R[side + "fa"] = np.stack([x, y, z], axis=-1)            # forearm: long axis = +x (towards the wrist)
    foot_R, pitch_off, ang_all, yaw_all = [], [], [], []
    for k, (a_, t_) in enumerate((("lank", "ltoe"), ("rank", "rtoe"))):
        v = H[t_] - H[a_]
        # heading of the foot: from the ankle -> toe vector only where it is far from vertical; across push-offs with
        # the toe pointing (past) straight down the projection is noise or flips by pi (the hip yaw then swung to
        # its limit within a few frames), so the heading is interpolated there
        yraw = np.arctan2(v[:, 1], v[:, 0])
        good = np.linalg.norm(v[:, :2], axis=1) > 0.4 * np.linalg.norm(v, axis=1)     # pitch < ~66 deg
        if good.sum() >= 2:
            yaw = np.interp(np.arange(T), np.flatnonzero(good), np.unwrap(yraw[good]))
        else:
            yaw = np.unwrap(yraw)
        pitch = np.arctan2(-v[:, 2], np.cos(yaw) * v[:, 0] + np.sin(yaw) * v[:, 1])   # about that heading (> 90 deg: toe back)
        flat = st[:, k] & (sup[:, k] == 0)
        off = float(np.median(pitch[flat])) if flat.any() else float(np.median(pitch))
        pitch_off.append(off)
        ang = np.clip(pitch - off, -1.0, 1.0)            # + = toe down / heel up (push-off), - = toe up (heel strike)
        ang_all.append(ang); yaw_all.append(yaw)
        foot_R.append(np.stack([rotz(y_) @ roty(a2_) for y_, a2_ in zip(yaw, ang)]))
    fps = 1.0 / dt
    Bn = max(int(round(IKP["blend_s"] * fps)), 3)
    sole = c["sole"]
    toe_l = np.array([sole[:, 0].max(), 0.0, sole[:, 2].min()])
    heel_l = np.array([sole[:, 0].min(), 0.0, sole[:, 2].min()])
    ank_h = [P("lank").copy(), P("rank").copy()]
    ank_t = [x.copy() for x in ank_h]
    if lock is None:
        # one lock per planted run, extended over the lenient contact (heel strike .. toe-off) so that the blends
        # fall into the swing; windows of the same foot stay >= 2 blends apart
        lock = []
        for k in range(2):
            L = {}
            st_runs = runs(st[:, k])
            ct_k = ct[:, k] if ct is not None else st[:, k]
            for i, (a, b) in enumerate(st_runs):
                a2, b2 = a, b
                if IKP["lock_ext"]:
                    ca = a
                    while ca - 1 >= 0 and ct_k[ca - 1] and a - (ca - 1) <= int(IKP["ext_pre_s"] * fps):
                        ca -= 1
                    cb = b
                    while cb + 1 < T and ct_k[cb + 1] and (cb + 1) - b <= int(IKP["ext_post_s"] * fps):
                        cb += 1
                    lo_ = st_runs[i - 1][1] + 2 * Bn + 1 if i > 0 else 0
                    hi_ = st_runs[i + 1][0] - 2 * Bn - 1 if i + 1 < len(st_runs) else T - 1
                    a2, b2 = max(min(ca, a), min(lo_, a)), min(max(cb, b), max(hi_, b))
                ang = ang_all[k][a2:b2 + 1]
                fl = np.abs(ang) < np.radians(5)
                xy = (ank_h[k][a2:b2 + 1, :2][fl] if fl.sum() >= 3 else ank_h[k][a:b + 1, :2]).mean(0)
                z = s * float(sup[a, k]) + R.ankle_above_sole
                yw = float(np.arctan2(np.sin(yaw_all[k][a:b + 1]).mean(), np.cos(yaw_all[k][a:b + 1]).mean()))
                L[(a2, b2)] = (xy, z, yw)
            lock.append(L)
    wlock = np.zeros((T, 2))
    flat_lock = np.zeros((T, 2), bool)
    piv = np.zeros((T, 2, 2, 3))      # [t, foot, heel/toe] world target of the sole edge midpoint (inside lock windows)
    pivw = np.zeros((T, 2, 2))        # weights: heel edge (toe up / flat), toe edge (heel up / flat)
    lyaw = np.zeros((T, 2))
    a0 = np.radians(6.0)
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    for k in range(2):
        for (a, b), (xy, z, yw) in lock[k].items():
            Rfl = rotz(yw)
            A0 = np.array([xy[0], xy[1], z])
            Hw, Tw = A0 + Rfl @ heel_l, A0 + Rfl @ toe_l

            def pose(t):  # rolling foot: pivot about the toe edge (heel up) or the heel edge (toe up)
                Rt = Rfl @ roty(ang_all[k][t])
                return (Tw - Rt @ toe_l if ang_all[k][t] > 0 else Hw - Rt @ heel_l), Rt
            for t in range(a, b + 1):
                ank_t[k][t], foot_R[k][t] = pose(t)
                wlock[t, k] = 1.0
                piv[t, k, 0], piv[t, k, 1] = Hw, Tw
                wt = float(np.clip(0.5 + ang_all[k][t] / (2 * a0), 0.0, 1.0))
                pivw[t, k] = (1.0 - wt, wt)
                lyaw[t, k] = yw
            flat_lock[a:b + 1, k] = True
            (pa, _), (pb, _) = pose(a), pose(b)
            da, db = pa - ank_h[k][a], pb - ank_h[k][b]
            ya, yb = wrap(yw - yaw_all[k][a]), wrap(yw - yaw_all[k][b])
            for t in list(range(max(a - Bn, 0), a)) + list(range(b + 1, min(b + Bn, T - 1) + 1)):
                u = 1.0 - (a - t) / (Bn + 1) if t < a else 1.0 - (t - b) / (Bn + 1)
                u = u * u * (3 - 2 * u)
                if u <= wlock[t, k]:
                    continue
                wlock[t, k] = u
                ank_t[k][t] = ank_h[k][t] + u * (da if t < a else db)
                foot_R[k][t] = rotz(yaw_all[k][t] + u * (ya if t < a else yb)) @ roty(ang_all[k][t])
    pel_t = 0.5 * (P("lhip") + P("rhip")) + np.einsum("tij,j->ti", pel_R, R.pel_off)
    # arms: direction targets (human upper-arm / forearm directions applied at the robot's own shoulder / elbow, so
    # different arm lengths and shoulder widths do not bend the arms); hand holds: the wrist is held at the scaled
    # human hold point (mean over the hold), blended in / out like the foot locks
    ua_dir = [unit(H["lelb"] - H["larm"]), unit(H["relb"] - H["rarm"])]
    fa_dir = [unit(H["lwri"] - H["lelb"]), unit(H["rwri"] - H["relb"])]
    uab = [R.bid(c["uarm"][k]) for k in range(2)]
    elbb = [R.bid(c["elbow"][k]) for k in range(2)]
    hold_w = np.zeros((T, 2)); hold_p = [P("lwri").copy(), P("rwri").copy()]
    if hd is not None:
        for k in range(2):
            wp = P("lwri" if k == 0 else "rwri")
            for a, b in runs(hd[:, k]):
                m_ = wp[a:b + 1].mean(0)
                for t in range(max(a - Bn, 0), min(b + Bn, T - 1) + 1):
                    u = 1.0 if a <= t <= b else (1.0 - (a - t) / (Bn + 1) if t < a else 1.0 - (t - b) / (Bn + 1))
                    u = u * u * (3 - 2 * u)
                    if u > hold_w[t, k]:
                        hold_w[t, k] = u; hold_p[k][t] = m_
    SUP = hsup(P, s, hold_w, Bn) if hsup is not None else None
    if SUP is not None:      # v1h: the wrist starts where the hand sits on its support
        for k in range(2):
            for t in range(T):
                if SUP["kind"][t, k]:
                    hold_p[k][t] = SUP["wg"][t, k]
    # mink setup
    cfg = mink.Configuration(R.m)
    tasks = {
        "pel": mink.FrameTask(c["pelvis"], "body", position_cost=[IKP["pel_pos"], IKP["pel_pos"], IKP["pel_z"]], orientation_cost=4.0),
        "tor": mink.FrameTask(c["torso"], "body", position_cost=0.0, orientation_cost=c.get("torso_cost", 2.0)),
        "lk": mink.FrameTask(c["knee"][0], "body", position_cost=IKP["knee_pos"], orientation_cost=IKP["seg_ori"]),
        "rk": mink.FrameTask(c["knee"][1], "body", position_cost=IKP["knee_pos"], orientation_cost=IKP["seg_ori"]),
        "lt": mink.FrameTask(c["thigh"][0], "body", position_cost=0.0, orientation_cost=IKP["seg_ori"]),
        "rt": mink.FrameTask(c["thigh"][1], "body", position_cost=0.0, orientation_cost=IKP["seg_ori"]),
        "la": mink.FrameTask(c["ankle"][0], "body", position_cost=10.0, orientation_cost=2.0),
        "ra": mink.FrameTask(c["ankle"][1], "body", position_cost=10.0, orientation_cost=2.0),
        "le": mink.FrameTask(c["elbow"][0], "body", position_cost=IKP["elb_pos"], orientation_cost=IKP["arm_ori"]),
        "re": mink.FrameTask(c["elbow"][1], "body", position_cost=IKP["elb_pos"], orientation_cost=IKP["arm_ori"]),
        "lu": mink.FrameTask(c["uarm"][0], "body", position_cost=0.0, orientation_cost=IKP["arm_ori"]),
        "ru": mink.FrameTask(c["uarm"][1], "body", position_cost=0.0, orientation_cost=IKP["arm_ori"]),
        "lh": mink.FrameTask(c["wrist"][0], "body", position_cost=IKP["wri_pos"], orientation_cost=0.0),
        "rh": mink.FrameTask(c["wrist"][1], "body", position_cost=IKP["wri_pos"], orientation_cost=0.0),
    }
    # posture: weak everywhere, strong on the wrists (they only orient the hand, no task drives them)
    def jcost(n):
        n = n.lower()
        if "head" in n:
            return 2.0
        if "elbow_yaw" in n:
            return 0.5
        if "wrist" in n:
            return 2.0
        if "waist" in n or "torso" in n:
            return 0.2
        if "hip_yaw" in n:
            return IKP["hip_yaw"]
        if "shoulder_yaw" in n:
            return 0.1
        return 0.01
    pc = np.array([jcost(n) for n in R.jnames])

    def posture(cost):
        try:
            return mink.PostureTask(R.m, cost=cost)
        except Exception:  # noqa: BLE001  (cost over all dofs incl. the free joint)
            return mink.PostureTask(R.m, cost=np.r_[np.zeros(6), cost])
    post = posture(pc)                                   # towards the neutral pose
    prev = posture(np.full(len(R.jnames), IKP["prev"]))          # towards the previous frame (no branch flips)
    damp = mink.DampingTask(R.m, cost=np.r_[np.full(6, IKP["root_damp"] * IKP["damp"]), np.full(len(R.jnames), IKP["damp"])])
    limits = [mink.ConfigurationLimit(R.m)]
    q = np.zeros(R.m.nq); q[3] = 1.0
    q[:3] = pel_t[0]
    q[3:7] = mat2quat(pel_R[0])
    cfg.update(q)
    post.set_target(q.copy())
    prev.set_target(q.copy())
    SE3 = lambda Rm, p: mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(Rm), p)
    I3 = np.eye(3)
    Q = np.zeros((T, R.m.nq))
    for t in range(T if n_iter > 0 else 0):     # n_iter = 0: targets and locks only (re-evaluation)
        tasks["pel"].set_target(SE3(pel_R[t], pel_t[t]))
        tasks["tor"].set_target(SE3(tor_R[t], np.zeros(3)))
        tasks["lk"].set_target(SE3(seg_R["lsh"][t], P("lknee")[t])); tasks["rk"].set_target(SE3(seg_R["rsh"][t], P("rknee")[t]))
        tasks["lt"].set_target(SE3(seg_R["lth"][t], P("lhip")[t])); tasks["rt"].set_target(SE3(seg_R["rth"][t], P("rhip")[t]))
        for k, key in enumerate(("la", "ra")):
            tasks[key].set_target(SE3(foot_R[k][t], ank_t[k][t]))
            tasks[key].set_position_cost(10.0 + 50.0 * wlock[t, k])
            tasks[key].set_orientation_cost(IKP["swing_ori"] + (15.0 - IKP["swing_ori"]) * wlock[t, k])
        tasks["lu"].set_target(SE3(seg_R["lua"][t], P("larm")[t])); tasks["ru"].set_target(SE3(seg_R["rua"][t], P("rarm")[t]))

        def arm_targets():
            for k, (ke, kh) in enumerate((("le", "lh"), ("re", "rh"))):
                pu, pe = cfg.data.xpos[uab[k]], cfg.data.xpos[elbb[k]]
                tasks[ke].set_target(SE3(I3, pu + R.ua_len[k] * ua_dir[k][t]))
                w_ = hold_w[t, k]
                tasks[kh].set_target(SE3(I3, (1 - w_) * (pe + R.fa_len[k] * fa_dir[k][t]) + w_ * hold_p[k][t]))
                tasks[kh].set_position_cost(IKP["wri_pos"] + (IKP["hold_cost"] - IKP["wri_pos"]) * w_)
        if t == 0:  # settle the first frame
            for _ in range(60):
                arm_targets()
                v = mink.solve_ik(cfg, list(tasks.values()) + [post], 0.05, "daqp", 1e-3, limits=limits)
                cfg.integrate_inplace(v, 0.05)
        for _ in range(n_iter):
            arm_targets()
            v = mink.solve_ik(cfg, list(tasks.values()) + [post, prev, damp], 0.05, "daqp", 1e-3, limits=limits)
            cfg.integrate_inplace(v, 0.05)
        for _ in range(3):  # swing feet must stay above the floor (sole corners >= 0)
            pen = []
            for k, key in enumerate(("la", "ra")):
                if wlock[t, k] > 0.5:
                    continue
                zmin = float(R.soles(k, cfg.data)[:, 2].min())
                if zmin < 0.0:
                    pen.append((k, key, zmin))
            if not pen:
                break
            for k, key, zmin in pen:
                cur = cfg.data.xpos[R.foot[k]].copy()
                tgt = np.array([ank_t[k][t][0], ank_t[k][t][1], cur[2] - zmin + 0.005])
                tasks[key].set_target(SE3(foot_R[k][t], tgt))
                tasks[key].set_position_cost(40.0)
            for _ in range(4):
                arm_targets()
                v = mink.solve_ik(cfg, list(tasks.values()) + [post, prev, damp], 0.05, "daqp", 1e-3, limits=limits)
                cfg.integrate_inplace(v, 0.05)
        Q[t] = cfg.q.copy()
        prev.set_target(cfg.q.copy())
    TG = dict(pel_t=pel_t, pel_R=pel_R, tor_R=tor_R, seg_R=seg_R, ank_t=ank_t, foot_R=foot_R, wlock=wlock, ua_dir=ua_dir, fa_dir=fa_dir,
              hold_w=hold_w, hold_p=hold_p, pc=pc, piv=piv, sup=SUP,
              hand_dir=[unit(H["lhtip"] - H["lwri"]), unit(H["rhtip"] - H["rwri"])],
              th_dir=[unit(H["lknee"] - H["lhip"]), unit(H["rknee"] - H["rhip"])], sh_dir=[unit(H["lank"] - H["lknee"]), unit(H["rank"] - H["rknee"])], pivw=pivw, lyaw=lyaw, heel_l=heel_l, toe_l=toe_l)
    info = dict(scale=round(float(s), 4), human_leg_m=round(hum_leg, 3), robot_leg_m=round(R.leg, 3),
                foot_pitch_offset_deg=[round(float(np.degrees(o)), 1) for o in pitch_off])
    return Q, lock, info, s, TG


def smooth_traj(Qm, sigma=None):
    sigma = IKP["smooth"] if sigma is None else sigma
    """Gaussian low-pass as the earlier real-robot courses stage 1 (sigma in frames @120 Hz)."""
    Qm = Qm.copy()
    Qm[:, :3] = gaussian_filter1d(Qm[:, :3], sigma, axis=0, mode="nearest")
    Qm[:, 7:] = gaussian_filter1d(Qm[:, 7:], sigma, axis=0, mode="nearest")
    quat = Qm[:, 3:7].copy()
    for t in range(1, len(quat)):
        if np.dot(quat[t], quat[t - 1]) < 0:
            quat[t] *= -1
    quat = gaussian_filter1d(quat, sigma, axis=0, mode="nearest")
    Qm[:, 3:7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    return Qm


def rotz(a):
    c_, s_ = np.cos(a), np.sin(a)
    return np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]])


def roty(a):
    c_, s_ = np.cos(a), np.sin(a)
    return np.array([[c_, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c_]])


def mat2quat(Rm):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(Rm, float).reshape(9))
    return q


# ----------------------------------------------------------------------------- dynamics

def qvel_qacc(R, Q, fps):
    T, nv = len(Q), R.m.nv
    V = np.zeros((T, nv))
    for t in range(T):
        a, b = max(t - 1, 0), min(t + 1, T - 1)
        mujoco.mj_differentiatePos(R.m, V[t], (b - a) / fps, Q[a], Q[b])
    return V, np.gradient(V, 1.0 / fps, axis=0)


def frame_of(n):
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1)
    return np.column_stack([t1, np.cross(n, t1), n])


def inverse_dynamics(R, Q, V, A, contact, hand=None):
    """Contact-consistent ID per frame -> residual base wrench (T,6), joint torques (T,nu), foot forces (T,2,3)."""
    T = len(Q)
    m, d = R.mi, R.di
    res = np.zeros((T, 6)); tau = np.zeros((T, len(R.jnames))); ff = np.zeros((T, 2, 3))
    jp = np.zeros((3, m.nv))
    for t in range(T):
        d.qpos[:], d.qvel[:], d.qacc[:] = Q[t], V[t], A[t]
        mujoco.mj_inverse(m, d)
        full = d.qfrc_inverse.copy()
        Js, rays, own = [], [], []
        for k in range(2):
            if not contact[t, k]:
                continue
            f = R.foot[k]
            ray = (frame_of(d.xmat[f].reshape(3, 3)[:, 2]) @ RAYS.T).T
            for p in R.soles(k, d):
                mujoco.mj_jac(m, d, jp, None, p, f)
                Js.append(jp.copy()); rays.append(ray); own.append(k)
        if hand is not None:
            for k in range(2):
                if hand[t, k]:
                    h = R.handb[k]
                    p = d.xpos[h] + d.xmat[h].reshape(3, 3) @ R.c["palm"][k]
                    mujoco.mj_jac(m, d, jp, None, p, h)
                    Js.append(jp.copy()); rays.append(RAYS); own.append(2 + k)
        if not Js:
            res[t] = full[:6]; tau[t] = full[6:]
            continue
        Am = np.hstack([J[:, :6].T @ ry.T for J, ry in zip(Js, rays)])
        sc = np.array([1, 1, 1, 3, 3, 3.0])[:, None]
        ub = np.full(Am.shape[1], np.inf)
        for i, o in enumerate(own):
            if o >= 2:
                ub[4 * i:4 * i + 4] = 0.5 * R.mass * G / 4
        # with several contacts the base wrench does not fix the contact forces (internal squeeze between feet /
        # hands): among the forces that explain the base wrench, take the ones with the least joint torque relative
        # to the limits (weight: 1 x effort ~ 5 % body weight of base residual) instead of an arbitrary split
        Bm = np.hstack([J[:, 6:].T @ ry.T for J, ry in zip(Js, rays)]) / R.effort[:, None]
        wt = ID_TAU_W * R.mass * G
        lam = lsq_linear(np.vstack([Am * sc, wt * Bm, 1e-3 * np.eye(Am.shape[1])]),
                         np.concatenate([full[:6] * sc[:, 0], wt * full[6:] / R.effort, np.zeros(Am.shape[1])]),
                         bounds=(0, ub), max_iter=500).x
        gen = np.zeros(m.nv)
        for i, (J, ry) in enumerate(zip(Js, rays)):
            fi = ry.T @ lam[4 * i:4 * i + 4]
            gen += J.T @ fi
            if own[i] < 2:
                ff[t, own[i]] += fi
        res[t] = full[:6] - gen[:6]; tau[t] = full[6:] - gen[6:]
    return res, tau, ff


def com_traj(R, Q):
    C = np.zeros((len(Q), 3))
    for t in range(len(Q)):
        R.fk(Q[t]); C[t] = R.com()
    return C


# ----------------------------------------------------------------------------- trajectory optimisation

# scene-size test (env RT_SCALE_MULT, default 1 = unchanged): the scale s = robot leg / human leg is multiplied
# by this factor, so the human motion AND the obstacles are shrunk (< 1) relative to the robot
SCALE_MULT = float(os.environ.get("RT_SCALE_MULT", "1") or 1)


# ramp variant (env RT_RAMP_REMAP=1 together with P3_GEO=geometry_rampNN.json, tools/ramp_variants.py; default
# off = unchanged): the human motion is moved vertically onto the new (lower-slope) ramp.  Per frame the whole body is
# shifted by the change of the support height under the feet, d(x) = new surface - old surface (floor 0 outside a ramp),
# weighted towards the lower foot (height above the OLD surface, 5 cm decay) and smoothed over 0.2 s.
def _ramp_surface(geo_path):
    g = json.load(open(geo_path, encoding="utf-8"))
    rp = [p for p in g["primitives"] if p["name"] == "ramp"][0]
    P = np.radians(rp["pitch"]); cx, cz = rp["c"][0], rp["c"][2]; h0, h2 = rp["h"][0], rp["h"][2]
    tx, tz = cx - h2 * np.sin(P), cz + h2 * np.cos(P)
    lo, hi = tx - h0 * np.cos(P), tx + h0 * np.cos(P)
    return lambda x: np.where((x >= lo) & (x <= hi), np.maximum(tz + (x - tx) * np.tan(P), 0.0), 0.0)


def ramp_remap(root, task, H, FP, dt):
    d0 = os.path.join(root, "obstacles", task)
    s_old, s_new = _ramp_surface(os.path.join(d0, "geometry.json")), _ramp_surface(os.path.join(d0, os.environ["P3_GEO"]))
    fx = {k: FP[k][:, :, 0].mean(1) for k in "LR"}
    h = np.stack([FP[k][:, :, 2].min(1) - s_old(fx[k]) for k in "LR"], 1)
    w = np.exp(-np.clip(h, 0, None) / 0.05) + 1e-9
    dk = np.stack([s_new(fx[k]) - s_old(fx[k]) for k in "LR"], 1)
    dz = (w * dk).sum(1) / w.sum(1)
    n = max(1, int(round(0.2 / dt))) | 1
    dz = np.convolve(np.pad(dz, n // 2, mode="edge"), np.ones(n) / n, mode="valid")
    for k in H:
        H[k] = H[k].copy(); H[k][:, 2] += dz
    for k in FP:
        FP[k] = FP[k].copy(); FP[k][:, :, 2] += dz[:, None]
    return dz


TOP = dict(use_plates=True, acc_ref_sigma=0.0, acc_leg=0.005, tor_w=6.0, iters_kin=8, iters_dyn=10, acc_root=0.04, acc_rot=0.02, acc_joint=0.008, dyn_w=0.3, clock="same", floor_w=200.0, mu=1e-6,
           pel_pos=8.0, pel_z=8.0, pel_ori=6.0, ank_pos=10.0, ank_pos_lock=60.0, ank_pos_in=2.0, ank_ori=2.0, ank_ori_lock=15.0,
           arm_dir=5.0, hold=10.0, piv=60.0, ank_yr_lock=15.0, leg_dir=6.0,
           hand_dir=0.0, hand_dir_hold=0.0)   # hand (wrist -> palm) direction along the human hand: free / while holding


def _rotvec(Rm):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(Rm, float).reshape(9))
    v = np.zeros(3); mujoco.mju_quat2Vel(v, q, 1.0)
    return v


_BAND_IDX = {}


def _band_add(ab, nv, B, di):
    """add the lower blocks B[t] = A[(t+di)*nv:(t+di+1)*nv, t*nv:(t+1)*nv] to the lower banded matrix ab."""
    key = (nv, di)
    if key not in _BAND_IDX:
        rl, cl = np.meshgrid(np.arange(nv), np.arange(nv), indexing="ij")
        msk = (rl >= cl) if di == 0 else np.ones_like(rl, bool)
        _BAND_IDX[key] = (rl[msk], cl[msk], (di * nv + rl - cl)[msk])
    rl, cl, rr = _BAND_IDX[key]
    n = len(B)
    cols = np.arange(n)[:, None] * nv + cl[None, :]
    ab[np.broadcast_to(rr, cols.shape), cols] += B[:, rl, cl]


def project_com_acc(R, acc, feet, hands):
    """Feasible COM acceleration: only gravity in flight; on the feet the total force is unilateral and inside the
    friction pyramid; holding hands add up to 1 BW in any direction."""
    m = R.mass
    f = m * (acc + np.array([0.0, 0.0, G]))
    fp = np.zeros_like(f)
    for t in range(len(f)):
        if not (feet[t] or hands[t]):
            continue
        if hands[t] and not HF["on"]:          # v1h: hands like feet (unilateral, friction cone about +z)
            grip = m * G                      # all holding hands together at most 1 BW, in any direction
            fz_feet = max(f[t, 2], 0.0) if feet[t] else 0.0
            n = np.linalg.norm(f[t])
            fp[t] = f[t] if n <= grip + MU * fz_feet + fz_feet else f[t] * (grip + MU * fz_feet + fz_feet) / n
            continue
        fz = max(f[t, 2], 0.0)
        lim = MU * fz
        fxy = f[t, :2]; n = np.linalg.norm(fxy)
        fp[t, :2] = fxy if n <= lim else fxy * lim / max(n, 1e-9)
        fp[t, 2] = fz
    return fp / m - np.array([0.0, 0.0, G])


_CAT = ['other']


# obstacles (obstacles/<Task>/geometry.json, human lab frame, scaled by s like the references): every robot collision
# geom kept >= clear outside every obstacle primitive (active set, like the sole corners above the floor)
OBST = dict(on=False, w=200.0, clear=0.005, margin=0.03, beta=0.0,   # beta > 0: softplus barrier of that width (m)
            distal_only=False,   # True: only forearms / hands and shanks / feet are pushed out (trunk, thighs, upper arms free)
            free_holds=False)    # True: a holding hand may wrap its support (grip on a rung / edge), the rest stays out


# hand-support fix (v1h, decision after the hand tasks stayed at 0 %): during every hand hold the hand is
# put ON the support the human used: palm face down on the top face of a box / on top of a horizontal rung, or, in
# OverheadLadder (hook end effector, benchmark/hook_geom.py), the hook seat over the rung (closed side up, plate across
# the rung).  The hand forces become unilateral (friction cone about +z, no pulling) and the obstacle check uses the
# TRAINING collision model (mjlab xml, + hook) -- the Z2_pro retarget xml has no hand collision geoms at all.
HF = dict(on=False, clip_hook=False, ori=4.0, ori_hook=15.0, hold=30.0, arm_rel=0.7, clear=0.005, inset=0.03, band_lo=0.12, band_hi=0.25, reach=0.10, rung_d=0.15,
          hook_tasks=("OverheadLadder",) if os.environ.get("RT_HOOK", "1") == "1" else ())   # RT_HOOK=0: plain hands (dataset release v2)


def _hook_geom():
    sys.path.insert(0, os.path.join(P3, "benchmark"))
    import hook_geom
    return hook_geom


def hf_hook(R, task):
    """hook end effector: OverheadLadder clips of the hanging route only (HF['clip_hook'], set per clip by clip_hangs)."""
    return HF["on"] and HF["clip_hook"] and task.startswith(HF["hook_tasks"]) and R.c.get("mount") in ("G1", "ZhiXinger", "ZhiXingerLite")


def clip_hangs(root, task, H, FP, dt, hd):
    """OverheadLadder route of a clip: rung holds with the shoulders below the rung (hanging, hook) for longer than
    holds with the shoulders above it (crawling on top of the ladder, palms).  Clip series: OHL-L 1xx / 3xx and OHL-S
    2xx hang, the others go on top (survey)."""
    gp = os.path.join(root, "obstacles", task, os.environ.get("P3_GEO", "geometry.json"))  # env P3_GEO: geometry variant (default unchanged)
    if hd is None or not os.path.exists(gp):
        return False
    rungs = [p for p in json.load(open(gp, encoding="utf-8"))["primitives"]
             if p["type"] == "cap" and abs(p["a"][2] - p["b"][2]) < 0.05 and not p.get("zone")]
    floor = human_floor(FP); hang = top = 0.0
    for k, (w, sh) in enumerate((("lwri", "larm"), ("rwri", "rarm"))):
        for a, b in runs(hd[:, k]):
            hp = H[w][a:b + 1].mean(0) - np.array([0, 0, floor]); best = None
            for p in rungs:
                A, B = np.array(p["a"]), np.array(p["b"]); L = np.linalg.norm(B - A); ax = (B - A) / L
                q = A + np.clip((hp - A) @ ax, 0, L) * ax; dd = np.linalg.norm(hp - q) - p["r"]
                if dd < 0.2 and (best is None or dd < best[0]):
                    best = (dd, q[2])
            if best is not None:
                if H[sh][a:b + 1, 2].mean() - floor < best[1]:
                    hang += (b - a + 1) * dt
                else:
                    top += (b - a + 1) * dt
    return hang > top


def coll_spec(R, task):
    """MjSpec of the collision model used for the obstacle check: v1 = retarget xml; v1h = training xml (+ hook)."""
    # (env RT_COLL_TRAIN=1): obstacle check with the TRAINING collision geoms also without the hand fix -- the
    # WindowPassThrough v1 refs were clear in the retarget xml but 2-4 cm inside the frame with the training geoms
    if not HF["on"] and os.environ.get("RT_COLL_TRAIN", "0") != "1":
        return mujoco.MjSpec.from_file(R.c["xml"])
    if not HF["on"]:
        return mujoco.MjSpec.from_file(R.c.get("coll", R.c["xml"]))
    sp = mujoco.MjSpec.from_file(R.c.get("coll", R.c["xml"]))
    if hf_hook(R, task):
        _hook_geom().hook_spec(sp, R.c["mount"])
    return sp


def hand_frames(R):
    """Per hand (hand-body frame): palm contact point pc and palm normal n (palm side = hook curl side of
    hook_geom.MOUNT), from the training hand collision geoms; hook seat centre sc, closed-side direction ec, plate
    normal w."""
    H_ = _hook_geom()
    mt = H_.MOUNT[R.c["mount"]]
    sp = mujoco.MjSpec.from_file(R.c.get("coll", R.c["xml"]))
    m = sp.compile(); d = mujoco.MjData(m)
    d.qpos[3] = 1.0; mujoco.mj_kinematics(m, d)
    out = dict(pc=[], n=[], sc=[], ec=[], w=[])
    for k in range(2):
        hb = R.c["hand"][k]; b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, hb)
        n = np.array(mt["hands"][hb]["curl"], float)
        Rb = d.xmat[b].reshape(3, 3); pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g]):
                c_, h_ = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
                cor = np.array([[a, b_, c2] for a in (-1, 1) for b_ in (-1, 1) for c2 in (-1, 1)]) * h_ + c_
                pts.append((d.geom_xpos[g] + cor @ d.geom_xmat[g].reshape(3, 3).T - d.xpos[b]) @ Rb)
        pts = np.vstack(pts)
        xm = 0.5 * (pts[:, 0].min() + pts[:, 0].max())
        out["pc"].append(np.array([xm, 0.0, 0.0]) + float((pts @ n).max()) * n); out["n"].append(n)
        x = np.array([1.0, 0, 0]); v = n - (n @ x) * x; v /= np.linalg.norm(v); w = np.cross(x, v)
        B = np.stack([x, v, w], 1)
        uc, vc = H_._uv(mt["mount_x"], *H_.SEAT_YZ)
        ph = np.deg2rad(0.5 * (H_.ARC[0] + H_.ARC[1]))
        out["sc"].append(B @ np.array([uc, vc, 0.0])); out["ec"].append(B @ np.array([-np.cos(ph), -np.sin(ph), 0.0])); out["w"].append(w)
    return out


def _rot_from_pairs(a1, b1, a2, b2):
    """rotation with R a1 = b1, R a2 = b2 (a1 _|_ a2, b1 _|_ b2, unit)."""
    A = np.stack([a1, a2, np.cross(a1, a2)], 1); Bm = np.stack([b1, b2, np.cross(b1, b2)], 1)
    return Bm @ A.T


def hand_supports(R, root, task, s, P, hd, hold_w, Bn, HFr):
    """-> dict kind (T,2) 0 none / 1 palm down on a surface / 2 hook seat on a rung, tgt (T,2,3) target of the palm
    contact point (1) or hook seat centre (2), axis (T,2,3) rung axis, wg (T,2,3) wrist guess for the IK."""
    T = len(hold_w)
    out = dict(kind=np.zeros((T, 2), int), tgt=np.zeros((T, 2, 3)), axis=np.zeros((T, 2, 3)), wg=np.zeros((T, 2, 3)), runs=[])
    gp = os.path.join(root, "obstacles", task, os.environ.get("P3_GEO", "geometry.json"))  # env P3_GEO: geometry variant (default unchanged)
    if hd is None or not os.path.exists(gp):
        return out
    prims = [p for p in json.load(open(gp, encoding="utf-8"))["primitives"] if not p.get("zone")]
    hook = hf_hook(R, task)
    z = np.array([0.0, 0.0, 1.0])
    for k, (wk, tk, shk) in enumerate((("lwri", "lhtip", "larm"), ("rwri", "rhtip", "rarm"))):
        W, Tp, Sh = P(wk), P(tk), P(shk)
        for a, b in runs(hd[:, k]):
            hp = (W[a:b + 1] + 0.6 * (Tp[a:b + 1] - W[a:b + 1])).mean(0)          # human palm centre (robot scale)
            hdir = unit((Tp[a:b + 1] - W[a:b + 1]).mean(0))
            best = None
            for p in prims:
                if p["type"] == "box":
                    if hook or abs(p.get("roll", 0.0)) > 1 or abs(p.get("pitch", 0.0)) > 1:
                        continue                         # the hook has no palm: box holds keep the v1 hold
                    c_, h_ = s * np.array(p["c"]), s * np.array(p["h"]); yw = np.deg2rad(p.get("yaw", 0.0))
                    Rz = np.array([[np.cos(yw), -np.sin(yw), 0], [np.sin(yw), np.cos(yw), 0], [0, 0, 1.0]])
                    lp = Rz.T @ (hp - c_)
                    out_xy = np.maximum(np.abs(lp[:2]) - h_[:2], 0.0)
                    if out_xy.max() > HF["reach"] or not (h_[2] - HF["band_lo"] <= lp[2] <= h_[2] + HF["band_hi"]):
                        continue
                    sc_ = float(np.linalg.norm(out_xy) + abs(lp[2] - h_[2]))
                    ins = np.minimum(HF["inset"], 0.4 * h_[:2])
                    lx, ly = np.clip(lp[:2], -h_[:2] + ins, h_[:2] - ins)
                    cand = (sc_, 1, c_ + Rz @ np.array([lx, ly, h_[2]]) + z * HF["clear"], np.zeros(3), p["name"])
                else:
                    A_, B_ = s * np.array(p["a"]), s * np.array(p["b"]); L = np.linalg.norm(B_ - A_)
                    if L < 0.1:
                        continue
                    ax = (B_ - A_) / L
                    if abs(ax[2]) > 0.1:
                        continue                                                     # posts / braces: no support model
                    u = float(np.clip((hp - A_) @ ax, 0.05, L - 0.05)); q_ = A_ + u * ax; r_ = s * p["r"]
                    dd = float(np.linalg.norm(hp - q_)) - r_
                    if dd > HF["rung_d"]:
                        continue
                    hang = Sh[a:b + 1, 2].mean() < q_[2]          # shoulders below the rung: hanging (else on top of the ladder)
                    if hook and not hang:
                        continue                                  # hook robot crawling on top: v1 hold
                    if hook:
                        cand = (dd, 2, q_ - z * (_hook_geom().R_IN - r_), ax, p["name"])
                    else:
                        cand = (dd, 1, q_ + z * (r_ + HF["clear"]), np.zeros(3), p["name"])
                if best is None or cand[0] < best[0]:
                    best = cand
            if best is None:
                out["runs"].append((k, a, b, None))
                continue
            _, kind, tgt, ax, nm = best
            if kind == 1:
                dh = hdir.copy(); dh[2] = 0.0
                dh = unit(dh) if np.linalg.norm(dh) > 0.2 else np.array([1.0, 0, 0])
                Rh = _rot_from_pairs(np.array([1.0, 0, 0]), dh, HFr["n"][k], -z)      # hand x -> dh, palm normal -> -z
                wg = tgt - Rh @ HFr["pc"][k]
            else:
                opts = []
                for sg in (1.0, -1.0):
                    Rh = _rot_from_pairs(HFr["ec"][k], z, HFr["w"][k], sg * ax)
                    opts.append((float((Rh @ np.array([1.0, 0, 0])) @ hdir), sg, Rh))
                _, sg, Rh = max(opts, key=lambda o: o[0])
                ax = sg * ax
                wg = tgt - Rh @ HFr["sc"][k]
            out["runs"].append((k, a, b, nm))
            for t in range(max(a - Bn, 0), min(b + Bn, T - 1) + 1):
                if hold_w[t, k] > 0 and (out["kind"][t, k] == 0 or a <= t <= b):
                    out["kind"][t, k] = kind; out["tgt"][t, k] = tgt; out["axis"][t, k] = ax; out["wg"][t, k] = wg
    return out


# v2 benchmark scenes (no force plates in the simulation; stakes 0.30 m x 0.10 m as the earlier stake and bridge courses):
# RT_PLATES=floor moves every plate stance onto the floor and drops the plates from the obstacles; RT_STAKE_TOP=<m>
# puts the plate stances of the stake tasks onto a stake top of that robot-scale height instead.  Default: unchanged.
PLATES_MODE = os.environ.get("RT_PLATES", "keep")
STAKE_TOP = float(os.environ.get("RT_STAKE_TOP", "0") or 0)
STAKE_TASKS = ("ThreeStepPoleRun", "FiveStepPoleRun")


def raised_plates(root, task):
    """[(cx, cy, hx, hy, top)] of the force plates in obstacles/<Task>/geometry.json (human scale), only with --obstacles."""
    gp = os.path.join(root, "obstacles", task, os.environ.get("P3_GEO", "geometry.json"))  # env P3_GEO: geometry variant (default unchanged)
    if PLATES_MODE == "floor":   # the plates of the capture (detection of plate stances only)
        gp = os.path.join(root, "obstacles", task, "geometry.json")
    if not (OBST["on"] and os.path.exists(gp)):
        return ()
    return [(p["c"][0], p["c"][1], p["h"][0], p["h"][1], p["c"][2] + p["h"][2])
            for p in json.load(open(gp, encoding="utf-8"))["primitives"] if p["name"].startswith("plate") and p["type"] == "box"]


def obstacle_model(R, root, task, s):
    """(model, data, is_obstacle_geom) of the robot plus the task's obstacles scaled by s; None without geometry."""
    gp = os.path.join(root, "obstacles", task, os.environ.get("P3_GEO", "geometry.json"))  # env P3_GEO: geometry variant (default unchanged)
    if not (OBST["on"] and os.path.exists(gp)):
        return None
    g = json.load(open(gp, encoding="utf-8"))
    m0 = coll_spec(R, task).compile()
    sp = coll_spec(R, task)
    for i, gg in enumerate(sp.geoms):
        coll = m0.geom_contype[i] != 0 or m0.geom_conaffinity[i] != 0
        gg.contype, gg.conaffinity = (2, 0) if coll else (0, 0)
    n = 0
    if any(k in p for p in g["primitives"] for k in ("zreal", "sreal", "a_off", "b_off", "c_off")) or any(p["type"] == "seg" for p in g["primitives"]):
        # v2 geometry (benchmark/p3_scene.py): robot-scale primitives with real-size parts
        sys.path.insert(0, os.path.join(root, "benchmark"))
        import p3_scene
        for q in p3_scene.robot_prims(g, s):
            if q.get("mat") or (q["name"].startswith("plate") and PLATES_MODE == "floor"):
                continue
            gg = sp.worldbody.add_geom(); gg.name = "obst_" + q["name"]; gg.contype = 2; gg.conaffinity = 2; gg.margin = OBST["margin"]
            gg.type = mujoco.mjtGeom.mjGEOM_BOX if q["type"] == "box" else (mujoco.mjtGeom.mjGEOM_CAPSULE if q["type"] == "capsule" else mujoco.mjtGeom.mjGEOM_CYLINDER)
            gg.size = list(q["size"]); gg.pos = list(q["pos"]); gg.quat = list(q["quat"])
            n += 1
        g = dict(g, primitives=[])
    for p in g["primitives"]:
        if p.get("zone"):
            continue
        if p["name"].startswith("plate") and PLATES_MODE == "floor":
            continue
        gg = sp.worldbody.add_geom(); gg.name = "obst_" + p["name"]; gg.contype = 2; gg.conaffinity = 2; gg.margin = OBST["margin"]
        if p["type"] == "box":
            gg.type = mujoco.mjtGeom.mjGEOM_BOX; gg.size = [s * v for v in p["h"]]; gg.pos = [s * v for v in p["c"]]
            q4 = np.zeros(4); mujoco.mju_euler2Quat(q4, np.deg2rad([p.get("roll", 0.0), -p.get("pitch", 0.0), p.get("yaw", 0.0)]), "xyz"); gg.quat = q4
        else:
            gg.type = mujoco.mjtGeom.mjGEOM_CAPSULE; gg.fromto = [s * v for v in list(p["a"]) + list(p["b"])]; gg.size = [s * p["r"], 0, 0]
        n += 1
    if n == 0:
        return None
    m = sp.compile()
    og = np.array([(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("obst_") for i in range(m.ngeom)])
    roots = {R.bid(b) for b in list(R.c["elbow"]) + list(R.c["knee"])}
    distal = np.zeros(m.nbody, bool)
    for b in range(1, m.nbody):
        a = b
        while a > 0 and a not in roots:
            a = m.body_parentid[a]
        distal[b] = a in roots
    side = np.full(m.nbody, -1)          # bodies of the left / right hand (wrist subtree)
    for k in range(2):
        wb = R.bid(R.c["wrist"][k])
        for b in range(1, m.nbody):
            a = b
            while a > 0 and a != wb:
                a = m.body_parentid[a]
            if a == wb:
                side[b] = k
    return m, mujoco.MjData(m), og, distal, side


def obstacle_contacts(obst, q):
    """[(dist, normal pointing out of the obstacle, point, robot body)] for robot-obstacle pairs within the margin."""
    mo, do, og = obst[:3]
    do.qpos[:] = q
    mujoco.mj_kinematics(mo, do); mujoco.mj_comPos(mo, do); mujoco.mj_collision(mo, do)
    out = []
    for i in range(do.ncon):
        g1, g2 = do.contact.geom[i]
        if og[g1] == og[g2]:
            continue
        n = do.contact.frame[i, :3].copy()          # geom1 -> geom2
        rg = g2 if og[g1] else g1
        out.append((float(do.contact.dist[i]), n if og[g1] else -n, do.contact.pos[i].copy(), int(mo.geom_bodyid[rg])))
    return out


def traj_opt(R, Q0, TG, fps, ct, hd, dyn=True, log=None, breakdown=None, acc_meas=None, obst=None):
    """Whole-trajectory Gauss-Newton on all frames at once: tracking (pelvis, torso, thigh / shank, ankles with the
    rolling stance locks, arm directions, hand holds) + posture + smoothness (2nd differences of every dof) + swing
    soles above the floor; phase 2 adds COM dynamics (the COM acceleration is pulled onto what the contacts can
    produce: ballistic in flight, unilateral + friction on the feet).  Banded Cholesky solve, backtracking."""
    from scipy.linalg import solveh_banded
    m, c = R.m, R.c
    d = mujoco.MjData(m)
    nv, T = m.nv, len(Q0)
    h = 1.0 / fps
    Q = Q0.copy()
    P_ = TOP
    tor_w = c.get("torso_cost", 2.0) * TOP["tor_w"] / 2.0
    b_pel, b_tor = R.bid(c["pelvis"]), R.bid(c["torso"])
    b_th = [R.bid(x) for x in c["thigh"]]; b_kn = [R.bid(x) for x in c["knee"]]
    b_ua = [R.bid(x) for x in c["uarm"]]; b_el = [R.bid(x) for x in c["elbow"]]; b_wr = [R.bid(x) for x in c["wrist"]]
    # hand direction only where the hand has its own wrist joints (T800: the hand is fixed to the forearm)
    hand_on = (P_["hand_dir"] > 0 or P_["hand_dir_hold"] > 0) and c["hand"] != c["wrist"] and "hand_dir" in TG
    b_hd = [R.bid(x) for x in c["hand"]]
    a_hd = [np.asarray(c["palm"][k], float) / max(np.linalg.norm(c["palm"][k]), 1e-9) for k in range(2)]
    pc = TG["pc"]
    legj = np.array([any(x in n.lower() for x in ("hip", "knee", "ankle")) for n in R.jnames])
    wacc = np.r_[np.full(3, P_["acc_root"]), np.full(3, P_["acc_rot"]), np.where(legj, P_["acc_leg"], P_["acc_joint"])] / h ** 2
    kacc = wacc ** 2
    # optional reference acceleration: only the acceleration beyond that of a smoothed copy of the initial guess is
    # penalised (fast human motions such as the swing leg stay; spikes not present in the reference are removed)
    Aref = np.zeros((T - 2, nv))
    if P_["acc_ref_sigma"] > 0:
        Qr = smooth_traj(Q0, P_["acc_ref_sigma"])
        Vr = np.zeros((T - 1, nv))
        for t in range(T - 1):
            mujoco.mj_differentiatePos(m, Vr[t], 1.0, Qr[t], Qr[t + 1])
        Aref = Vr[1:] - Vr[:-1]
    feet = ct.any(1)
    hands = hd.any(1) if hd is not None else np.zeros(T, bool)
    SUP_ = TG.get("sup")
    jp = np.zeros((3, nv)); jr = np.zeros((3, nv)); jp2 = np.zeros((3, nv)); jc = np.zeros((3, nv))
    S = c["sole"]
    wp = np.array([P_["pel_pos"], P_["pel_pos"], P_["pel_z"]])
    Jpost = np.zeros((nv - 6, nv)); Jpost[:, 6:] = np.diag(pc)
    JpTJp = Jpost.T @ Jpost
    tr = lambda X: np.transpose(X, (0, 2, 1))

    def assemble(Q, with_dyn):
        Bd = np.zeros((T, nv, nv)); B1 = np.zeros((T - 1, nv, nv)); B2 = np.zeros((T - 2, nv, nv)); g = np.zeros((T, nv))
        cost = 0.0
        C = np.zeros((T, 3)); Jc = np.zeros((T, 3, nv))
        for t in range(T):
            d.qpos[:] = Q[t]
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            Js, es = [], []
            tags = []

            def pos(b, tgt, w):
                mujoco.mj_jacBody(m, d, jp, None, b)
                tags.append(_CAT[0]); Js.append(w * jp); es.append(w * (d.xpos[b] - tgt))

            def ori(b, Rt, w):
                mujoco.mj_jacBody(m, d, None, jr, b)
                tags.append(_CAT[0]); Js.append(w * jr); es.append(w * _rotvec(d.xmat[b].reshape(3, 3) @ Rt.T))

            def rel(b0, b1, L, dirv, w):  # segment b0 -> b1 along dirv
                mujoco.mj_jacBody(m, d, jp, None, b1); mujoco.mj_jacBody(m, d, jp2, None, b0)
                tags.append(_CAT[0]); Js.append(w * (jp - jp2)); es.append(w * (d.xpos[b1] - d.xpos[b0] - L * dirv))
            _CAT[0] = 'pelvis'
            mujoco.mj_jacBody(m, d, jp, None, b_pel)
            tags.append(_CAT[0]); Js.append(wp[:, None] * jp); es.append(wp * (d.xpos[b_pel] - TG["pel_t"][t]))
            ori(b_pel, TG["pel_R"][t], P_["pel_ori"])
            _CAT[0] = 'torso'
            ori(b_tor, TG["tor_R"][t], tor_w)
            for k, sd in enumerate("lr"):
                _CAT[0] = 'legseg'
                hcw = d.xpos[b_pel] + d.xmat[b_pel].reshape(3, 3) @ R.hipc_local[k]
                mujoco.mj_jac(m, d, jp2, None, hcw, b_pel)
                mujoco.mj_jacBody(m, d, jp, None, b_kn[k])
                w_ = P_["leg_dir"] / R.th_len[k]
                tags.append(_CAT[0]); Js.append(w_ * (jp - jp2)); es.append(w_ * (d.xpos[b_kn[k]] - hcw - R.th_len[k] * TG["th_dir"][k][t]))
                rel(b_kn[k], R.foot[k], R.sh_len[k], TG["sh_dir"][k][t], P_["leg_dir"] / R.sh_len[k])
                wl = TG["wlock"][t, k]
                _CAT[0] = 'foot'
                if wl >= 1.0:
                    # rolling contact: the loaded sole edge stays where it is; yaw and roll held, pitch follows the
                    # human weakly (the leg chooses its ankle angle)
                    Rf = d.xmat[R.foot[k]].reshape(3, 3)
                    for e_, loc in enumerate((TG["heel_l"], TG["toe_l"])):
                        we = TG["pivw"][t, k, e_]
                        if we <= 0.0:
                            continue
                        pw = d.xpos[R.foot[k]] + Rf @ loc
                        mujoco.mj_jac(m, d, jp, None, pw, R.foot[k])
                        w_ = P_["piv"] * np.sqrt(we)
                        tags.append(_CAT[0]); Js.append(w_ * jp); es.append(w_ * (pw - TG["piv"][t, k, e_]))
                    mujoco.mj_jacBody(m, d, None, jr, R.foot[k])
                    y = Rf[:, 1]
                    Pm = np.eye(3) - np.outer(y, y)
                    ev = _rotvec(Rf @ TG["foot_R"][k][t].T)
                    tags.append(_CAT[0]); Js.append(P_["ank_yr_lock"] * (Pm @ jr)); es.append(P_["ank_yr_lock"] * (Pm @ ev))
                    tags.append(_CAT[0]); Js.append(P_["ank_ori"] * jr); es.append(P_["ank_ori"] * ev)
                    pos(R.foot[k], TG["ank_t"][k][t], P_["ank_pos"])
                else:
                    pos(R.foot[k], TG["ank_t"][k][t], P_["ank_pos"] + (P_["ank_pos_lock"] - P_["ank_pos"]) * wl)
                    ori(R.foot[k], TG["foot_R"][k][t], P_["ank_ori"] + (P_["ank_ori_lock"] - P_["ank_ori"]) * wl)
                _CAT[0] = 'arms'
                hw = TG["hold_w"][t, k]
                kd = SUP_["kind"][t, k] if SUP_ is not None else 0
                # v1h: on a modelled support the hand placement wins over the human upper-arm direction
                rel(b_ua[k], b_el[k], R.ua_len[k], TG["ua_dir"][k][t], P_["arm_dir"] / R.ua_len[k] * (1 - HF["arm_rel"] * hw * (kd > 0)))
                if hw < 0.999:
                    rel(b_el[k], b_wr[k], R.fa_len[k], TG["fa_dir"][k][t], P_["arm_dir"] / R.fa_len[k] * (1 - hw))
                if hw > 0.0 and kd == 0:
                    pos(b_wr[k], TG["hold_p"][k][t], P_["hold"] * hw)
                elif hw > 0.0:          # v1h: palm contact point / hook seat on the support, hand oriented to it
                    hb = b_hd[k]; Rh = d.xmat[hb].reshape(3, 3)
                    pw = d.xpos[hb] + Rh @ (R.hf["sc"][k] if kd == 2 else R.hf["pc"][k])
                    mujoco.mj_jac(m, d, jp, None, pw, hb)
                    w_ = HF["hold"] * hw
                    tags.append('arms'); Js.append(w_ * jp); es.append(w_ * (pw - SUP_["tgt"][t, k]))
                    mujoco.mj_jacBody(m, d, None, jr, hb)
                    wo = (HF["ori_hook"] if kd == 2 else HF["ori"]) * hw
                    ax = Rh @ (R.hf["ec"][k] if kd == 2 else R.hf["n"][k])
                    sk = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                    tags.append('arms'); Js.append(wo * (-sk @ jr)); es.append(wo * (ax - np.array([0.0, 0.0, 1.0 if kd == 2 else -1.0])))
                    if kd == 2:         # hook plate across the rung: w x axis = 0
                        ww = Rh @ R.hf["w"][k]; a_ = SUP_["axis"][t, k]
                        sw = np.array([[0, -ww[2], ww[1]], [ww[2], 0, -ww[0]], [-ww[1], ww[0], 0]])
                        sa = np.array([[0, -a_[2], a_[1]], [a_[2], 0, -a_[0]], [-a_[1], a_[0], 0]])
                        tags.append('arms'); Js.append(wo * (sa @ sw @ jr)); es.append(wo * np.cross(ww, a_))
                if hand_on:   # palm axis of the robot hand along the human wrist -> knuckle direction
                    w_ = P_["hand_dir"] + (P_["hand_dir_hold"] - P_["hand_dir"]) * hw
                    if w_ > 0:
                        Rh = d.xmat[b_hd[k]].reshape(3, 3); ax = Rh @ a_hd[k]
                        mujoco.mj_jacBody(m, d, None, jr, b_hd[k])
                        sk = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                        tags.append('arms'); Js.append(w_ * (-sk @ jr)); es.append(w_ * (ax - TG["hand_dir"][k][t]))
                _CAT[0] = 'floor'
                if True:  # every sole corner above the floor (active set)
                    Rf = d.xmat[R.foot[k]].reshape(3, 3)
                    for p_ in S:
                        pw = d.xpos[R.foot[k]] + Rf @ p_
                        if pw[2] < 0.003:
                            mujoco.mj_jac(m, d, jp, None, pw, R.foot[k])
                            tags.append(_CAT[0]); Js.append(P_["floor_w"] * jp[2:3]); es.append(P_["floor_w"] * np.array([pw[2] - 0.003]))
            if obst is not None:
                bt = OBST["beta"]
                for dist, n_out, pnt, bb in obstacle_contacts(obst, Q[t]):
                    if (bt <= 0 and dist >= OBST["clear"]) or (OBST["distal_only"] and not obst[3][bb]):
                        continue
                    if OBST["free_holds"] and obst[4][bb] >= 0 and TG["hold_w"][t, obst[4][bb]] > 0:
                        continue
                    if SUP_ is not None and obst[4][bb] >= 0 and SUP_["kind"][t, obst[4][bb]] == 2 and TG["hold_w"][t, obst[4][bb]] > 0.3:
                        continue        # v1h: the hook wraps its rung
                    mujoco.mj_jac(obst[0], obst[1], jp, None, pnt, bb)     # same tree as R.m
                    if bt > 0:   # smooth barrier: e = w b softplus((clear - dist) / b), de/ddist = -w sigmoid(.)
                        u = (OBST["clear"] - dist) / bt
                        e_ = OBST["w"] * bt * (np.logaddexp(0.0, u)); de = -OBST["w"] / (1.0 + np.exp(-u))
                        tags.append('obst'); Js.append(de * (n_out @ jp)[None]); es.append(np.array([e_]))
                    else:
                        tags.append('obst'); Js.append(OBST["w"] * (n_out @ jp)[None]); es.append(OBST["w"] * np.array([dist - OBST["clear"]]))
            Jt = np.vstack(Js); et = np.concatenate(es)
            if breakdown is not None and bd_on[0]:
                for tg_, e_ in zip(tags, es):
                    breakdown[tg_] = breakdown.get(tg_, 0.0) + float(np.sum(e_ ** 2))
                breakdown['posture'] = breakdown.get('posture', 0.0) + float(np.sum((pc * Q[t, 7:]) ** 2))
            Bd[t] += Jt.T @ Jt + JpTJp
            g[t] += Jt.T @ et + Jpost.T @ (pc * Q[t, 7:])
            cost += float(et @ et) + float(np.sum((pc * Q[t, 7:]) ** 2))
            if with_dyn:
                mujoco.mj_jacSubtreeCom(m, d, jc, 1)
                C[t] = d.subtree_com[1]; Jc[t] = jc
        # smoothness: k * |second difference|^2 (per frame -> divided by h^2 in kacc)
        V = np.zeros((T - 1, nv))
        for t in range(T - 1):
            mujoco.mj_differentiatePos(m, V[t], 1.0, Q[t], Q[t + 1])
        A = V[1:] - V[:-1] - Aref
        cost += float(np.sum(kacc * A ** 2))
        if breakdown is not None and bd_on[0]:
            breakdown['smooth_root'] = breakdown.get('smooth_root', 0.0) + float(np.sum(kacc[:6] * A[:, :6] ** 2))
            breakdown['smooth_joint'] = breakdown.get('smooth_joint', 0.0) + float(np.sum(kacc[6:] * A[:, 6:] ** 2))
        Dk = np.diag(kacc)[None]
        Bd[:-2] += Dk; Bd[1:-1] += 4 * Dk; Bd[2:] += Dk
        B1[:-1] += -2 * Dk; B1[1:] += -2 * Dk
        B2 += Dk
        g[:-2] += kacc * A; g[1:-1] += -2 * kacc * A; g[2:] += kacc * A
        if with_dyn:
            acc = (C[:-2] - 2 * C[1:-1] + C[2:]) / h ** 2
            ast = project_com_acc(R, acc, feet[1:-1], hands[1:-1])
            wd = P_["dyn_w"]
            if acc_meas is not None:  # plates: the COM acceleration is measured (vertical always, horizontal if exported)
                am = acc_meas[1:-1]
                okm = np.isfinite(am)
                ast[okm] = am[okm]
            r0 = wd * (acc - ast)
            cost += float(np.sum(r0 ** 2))
            if breakdown is not None and bd_on[0]:
                breakdown['dyn'] = breakdown.get('dyn', 0.0) + float(np.sum(r0 ** 2))
            K0, K1, K2 = wd * Jc[:-2] / h ** 2, -2 * wd * Jc[1:-1] / h ** 2, wd * Jc[2:] / h ** 2
            Bd[:-2] += tr(K0) @ K0; Bd[1:-1] += tr(K1) @ K1; Bd[2:] += tr(K2) @ K2
            B1[:-1] += tr(K1) @ K0; B1[1:] += tr(K2) @ K1
            B2 += tr(K2) @ K0
            g[:-2] += np.einsum("tij,ti->tj", K0, r0); g[1:-1] += np.einsum("tij,ti->tj", K1, r0); g[2:] += np.einsum("tij,ti->tj", K2, r0)
        return Bd, B1, B2, g, cost

    def step(Q, dlt, alpha):
        Qn = Q.copy()
        for t in range(T):
            mujoco.mj_integratePos(m, Qn[t], dlt[t] * alpha, 1.0)
        Qn[:, 7:] = np.clip(Qn[:, 7:], R.lo, R.hi)
        return Qn

    hist = []
    bd_on = [False]
    for phase, iters in (("kin", P_["iters_kin"]), ("dyn", P_["iters_dyn"] if dyn else 0)):
        wd = phase == "dyn"
        if iters == 0:
            continue
        Bd, B1, B2, g, cost = assemble(Q, wd)
        for it in range(iters):
            n = T * nv
            dg = np.abs(np.diagonal(Bd, axis1=1, axis2=2)).mean()
            reg = P_["mu"] * (1.0 + dg)
            Wlim = 1e4 * (1.0 + dg)
            # joint limits as an active set: joints that the step would push out of range are pinned to the limit
            # (strong pull rows) and the step is solved again, so the other dofs compensate
            Bdx, gx = Bd + reg * np.eye(nv)[None], g.copy()
            act = np.zeros((T, nv - 6), bool)
            for _ls in range(4):
                ab = np.zeros((3 * nv, n))
                _band_add(ab, nv, Bdx, 0); _band_add(ab, nv, B1, 1); _band_add(ab, nv, B2, 2)
                dlt = solveh_banded(ab, -gx.reshape(-1), lower=True, check_finite=False).reshape(T, nv)
                qj = Q[:, 7:] + dlt[:, 6:]
                new_lo, new_hi = (qj < R.lo - 1e-6) & ~act, (qj > R.hi + 1e-6) & ~act
                if not (new_lo.any() or new_hi.any()):
                    break
                for msk, lim in ((new_lo, R.lo), (new_hi, R.hi)):
                    tt, jj = np.nonzero(msk)
                    Bdx[tt, 6 + jj, 6 + jj] += Wlim
                    gx[tt, 6 + jj] += Wlim * (Q[tt, 7 + jj] - lim[jj])
                act |= new_lo | new_hi
            alpha = 1.0
            while True:
                Qn = step(Q, dlt, alpha)
                Bdn, B1n, B2n, gn, cn = assemble(Qn, wd)
                if cn <= cost or alpha < 0.13:
                    break
                alpha *= 0.5
            hist.append((phase, it, round(cost, 2), round(cn, 2), alpha))
            Q, Bd, B1, B2, g, cost = Qn, Bdn, B1n, B2n, gn, cn
    if breakdown is not None:
        bd_on[0] = True
        assemble(Q, dyn)
    if log is not None:
        log.extend(hist)
    return Q

# ----------------------------------------------------------------------------- evaluation

def segment_dirs_robot(R, Q):
    """Unit directions of thigh, shank, upper arm, forearm (L, R) and the trunk axis of the robot (T, 9, 3)."""
    c = R.c
    ids = [(c["hip"][k], c["knee"][k]) for k in range(2)] + [(c["knee"][k], c["ankle"][k]) for k in range(2)] +           [(c["uarm"][k], c["elbow"][k]) for k in range(2)] + [(c["elbow"][k], c["wrist"][k]) for k in range(2)]
    ids = [(R.bid(a), R.bid(b)) for a, b in ids]
    tb = R.bid(c["torso"])
    out = np.zeros((len(Q), 9, 3))
    for t in range(len(Q)):
        R.fk(Q[t])
        pb = R.bid(c["pelvis"])
        for i, (a, b) in enumerate(ids):
            if i < 2:  # thigh: from the hip centre (the hip-pitch link origin is medial / above on these robots)
                out[t, i] = R.d.xpos[b] - (R.d.xpos[pb] + R.d.xmat[pb].reshape(3, 3) @ R.hipc_local[i])
            else:
                out[t, i] = R.d.xpos[b] - R.d.xpos[a]
        out[t, 8] = R.d.xmat[tb].reshape(3, 3)[:, 2]
    return unit(out)


def segment_dirs_human(H):
    segs = [("lhip", "lknee"), ("rhip", "rknee"), ("lknee", "lank"), ("rknee", "rank"), ("larm", "lelb"), ("rarm", "relb"),
            ("lelb", "lwri"), ("relb", "rwri"), ("chest", "neck")]
    return unit(np.stack([H[b] - H[a] for a, b in segs], 1))


def contact_slide(R, Q, lock, path=False):
    """Largest horizontal slide of the loaded sole edge within a lock window (rolling about the heel / toe edge
    is not a slide): per frame the lower of heel-pair / toe-pair midpoints (within 1 cm both = flat: the sole
    centre); slide = largest distance from where that edge was when it became the loaded one (net displacement;
    path=True: distance summed along the way, which also counts sub-mm jitter over long windows)."""
    worst = 0.0
    for k in range(2):
        for (a, b) in lock[k]:
            prev, tot, p0 = None, 0.0, None
            for t in range(a, b + 1):
                R.fk(Q[t]); S = R.soles(k)
                toe, heel = S[:2].mean(0), S[2:].mean(0)
                kind, p = (("flat", 0.5 * (toe + heel)) if abs(toe[2] - heel[2]) < 0.01 else
                           (("toe", toe) if toe[2] < heel[2] else ("heel", heel)))
                if prev is not None and prev[0] == kind:
                    tot += float(np.linalg.norm(p[:2] - prev[1][:2]))
                    worst = max(worst, tot if path else float(np.linalg.norm(p[:2] - p0[:2])))
                else:
                    p0, tot = p, 0.0 if not path else tot
                prev = (kind, p)
    return worst


def evaluate(R, Q, contact, fps, lock, hand=None, H=None, acc_meas=None, obst=None):
    V, A = qvel_qacc(R, Q, fps)
    res, tau, ff = inverse_dynamics(R, Q, V, A, contact, hand)
    w = R.mass * G
    rf = np.linalg.norm(res[:, :3], axis=1) / w
    T = len(Q)
    sole_low = np.zeros((T, 2)); ank = np.zeros((T, 2, 3))
    for t in range(T):
        R.fk(Q[t])
        for k in range(2):
            sole_low[t, k] = R.soles(k)[:, 2].min()
            ank[t, k] = R.d.xpos[R.foot[k]]
    skate = 0.0
    for k in range(2):
        for (a, b) in lock[k]:
            skate = max(skate, float(np.linalg.norm(ank[a:b + 1, k, :2] - ank[a:b + 1, k, :2].mean(0), axis=1).max()))
    C = com_traj(R, Q)
    acc3 = np.gradient(np.gradient(C, 1 / fps, axis=0), 1 / fps, axis=0)
    acc = acc3[:, 2]
    fl = ~contact.any(1) if hand is None else ~(contact.any(1) | hand.any(1))
    jq = Q[:, 7:]
    excess = np.maximum(jq - R.hw_hi, 0) + np.maximum(R.hw_lo - jq, 0)   # hardware range
    tr = np.abs(tau) / R.effort
    out = dict(
        residual_p95_bw=round(float(np.percentile(rf, 95)), 3), residual_over_0p3bw_pct=round(float((rf > 0.3).mean() * 100), 1),
        flight_com_acc_err_p95=round(float(np.percentile(np.abs(acc[fl] + G), 95)), 2) if fl.any() else 0.0,
        com_acc_p95=round(float(np.percentile(np.linalg.norm(acc3, axis=1), 95)), 2),
        stance_foot_skate_max_m=round(skate, 4), contact_slide_max_m=round(contact_slide(R, Q, lock), 4),
        contact_slide_path_max_m=round(contact_slide(R, Q, lock, path=True), 4),
        joint_speed_max_rad_s=round(float(np.abs(V[:, 6:]).max()), 1),
        joint_speed_over_limit_pct=round(float((np.abs(V[:, 6:]) > R.vlim).any(1).mean() * 100), 2),
        hip_yaw_at_limit_pct=round(float(((jq[:, R.hip_yaw] < R.lo[R.hip_yaw] + 0.05) | (jq[:, R.hip_yaw] > R.hi[R.hip_yaw] - 0.05)).any(1).mean() * 100), 2),
        sole_penetration_max_mm=round(float(max(-sole_low.min(), 0) * 1000), 1),
        joint_limit_excess_max_rad=round(float(excess.max()), 4),
        torque_ratio_p95=round(float(np.percentile(tr.max(1), 95)), 2), torque_ratio_max=round(float(tr.max()), 2),
        torque_worst=[(R.jnames[j], round(float(tr[:, j].max()), 2)) for j in np.argsort(-tr.max(0))[:3]],
    )
    if acc_meas is not None and np.isfinite(acc_meas[:, 2]).sum() > 10:
        okz = np.isfinite(acc_meas[:, 2])
        out["grf_err_bw_mean"] = round(float(np.mean(np.abs(acc3[okz, 2] - acc_meas[okz, 2]))) / G, 3)
        out["grf_measured_frames"] = int(okz.sum())
        okh = np.isfinite(acc_meas[:, :2]).all(1)
        if okh.sum() > 10:
            out["grf_h_err_bw_mean"] = round(float(np.mean(np.linalg.norm(acc3[okh, :2] - acc_meas[okh, :2], axis=1))) / G, 3)
    if obst is not None:  # penetration of the robot collision geoms into the obstacles
        pen = np.array([max([0.0] + [-d_ for d_, _, _, _ in obstacle_contacts(obst, Q[t])]) for t in range(len(Q))])
        out["obst_pen_max_mm"] = round(float(pen.max() * 1000), 1)
        out["obst_pen_over_20mm_pct"] = round(float((pen > 0.02).mean() * 100), 2)
    if H is not None:  # fidelity to the human motion: angle between robot and human segment directions
        dr, dh = segment_dirs_robot(R, Q), segment_dirs_human(H)
        ang = np.degrees(np.arccos(np.clip(np.sum(dr * dh, axis=2), -1, 1)))
        out["fid_legs_deg"] = round(float(ang[:, :4].mean()), 2)
        out["fid_arms_deg"] = round(float(ang[:, 4:8].mean()), 2)
        out["fid_trunk_deg"] = round(float(ang[:, 8].mean()), 2)
        if R.c["hand"] != R.c["wrist"] and "lhtip" in H:   # hand (wrist -> palm) direction vs the human wrist -> knuckle
            hh = []
            for t in range(len(Q)):
                R.fk(Q[t])
                for k, (tip, wri) in enumerate((("lhtip", "lwri"), ("rhtip", "rwri"))):
                    a = R.c["palm"][k] / max(np.linalg.norm(R.c["palm"][k]), 1e-9)
                    ax = R.d.xmat[R.handb[k]].reshape(3, 3) @ a
                    hd_ = H[tip][t] - H[wri][t]; hd_ = hd_ / max(np.linalg.norm(hd_), 1e-9)
                    hh.append(np.degrees(np.arccos(np.clip(ax @ hd_, -1, 1))))
            out["fid_hands_deg"] = round(float(np.mean(hh)), 2)
    return out


def vendor_reference(R, task, clip):
    """Vendor G1 retarget of the same clip (for comparison), wxyz."""
    import io, zipfile
    z = zipfile.ZipFile(os.path.join(P3, "Human metrics", "Data", task, "BVH", clip + "_jpos.zip"))
    d = np.load(io.BytesIO(z.read([n for n in z.namelist() if n.endswith(".npz")][0])))["data"].astype(float)
    q = d.copy(); q[:, 3], q[:, 4:7] = d[:, 6], d[:, 3:6]
    return q


def process_clip(R, root, clip, iters=1, out_root=None, reeval=False):
    """reeval=True: keep the saved Kinematic / Dynamic trajectories, redo only the contacts, locks and evaluation
    (new metrics / inverse-dynamics settings without re-optimising)."""
    task = clip.rsplit("_", 2)[0]
    out_root = out_root or os.path.join(root, f"Retargeted_{R.name}")
    bvh = os.path.join(root, "Human metrics", "Data", task, "BVH", clip + ".bvh")
    H, FP, dt = human_keys(bvh)
    H_cop = {k_: H[k_].copy() for k_ in ("lank", "rank", "ltoe", "rtoe")}   # unmapped feet for the plate CoP
    if os.environ.get("RT_RAMP_REMAP", "0") == "1" and task.startswith("BeamTraverse"):
        ramp_remap(root, task, H, FP, dt)
    fps = 1.0 / dt
    sup_ank = None
    pid = np.full((len(H["hips"]), 2), -1, int)
    if PLATES_MODE == "floor":
        st, sup, pid = human_stances(H, FP, dt, raised_plates(root, task), want_pid=True)
        sup_ank = sup.copy()
        s_pre = R.leg / human_leg(H) * SCALE_MULT
        onp = pid >= 0
        sup[onp] = (STAKE_TOP / s_pre) if (STAKE_TOP > 0 and task.startswith(STAKE_TASKS)) else 0.0
    else:
        st, sup = human_stances(H, FP, dt, raised_plates(root, task))
    ct = human_contacts(H, FP, dt, st, sup)
    hd = human_hands(H, FP, dt, task)
    fps0 = fps
    ct, grf, pinfo = plate_contacts(root, task, clip, ct, hd, fps, H_cop)
    if PLATES_MODE == "floor" and STAKE_TOP > 0 and task.startswith(STAKE_TASKS):
        # v2b: every loaded plate run = the assigned foot planted on its stake (force plates are the truth)
        gp_ = os.path.join(root, "obstacles", task, "geometry.json")
        pn_ = [q_["name"] for q_ in json.load(open(gp_, encoding="utf-8"))["primitives"] if q_["name"].startswith("plate") and q_["type"] == "box"]
        idx_ = {int(n_[5:]): i_ for i_, n_ in enumerate(pn_) if n_[5:].isdigit()}
        n_forced = 0
        for r_ in pinfo.get("loaded_runs", []):
            ip_ = idx_.get(r_["plate"])
            if ip_ is None:
                continue
            for kk in r_["feet"]:
                a_, b_ = r_["a"], r_["b"]
                n_forced += int((pid[a_:b_ + 1, kk] < 0).sum() > 0)
                st[a_:b_ + 1, kk] = True; pid[a_:b_ + 1, kk] = ip_; sup[a_:b_ + 1, kk] = STAKE_TOP / s_pre
        pinfo["stake_runs_from_plates"] = n_forced
    mh, msrc = human_mass(root, clip)
    s_ = R.leg / human_leg(H) * SCALE_MULT
    if TOP["clock"] == "froude":  # dynamic similarity: lengths x s, times x sqrt(s) -> accelerations (and GRF in BW) unchanged
        fps = fps / np.sqrt(float(np.clip(s_, 0.3, 3.0)))
    # measured human vertical COM acceleration -> robot (same clock: lengths x s at the same times; Froude: unchanged)
    acc_meas = grf / mh - np.array([0.0, 0.0, G])
    if TOP["clock"] != "froude":
        acc_meas = s_ * acc_meas
    acc_meas_same = s_ * (grf / mh - np.array([0.0, 0.0, G]))
    pinfo.update(human_mass_kg=round(mh, 1), mass_src=msrc)
    # step 1: kinematic.  Per-frame IK gives the initial guess, the whole-trajectory optimisation removes the
    # conflicts between locks and tracking smoothly (no jumps at the stance switches)
    hsup = None
    HF["clip_hook"] = HF["on"] and task.startswith(HF["hook_tasks"]) and clip_hangs(root, task, H, FP, dt, hd)
    if HF["on"]:
        if not hasattr(R, "hf"):
            R.hf = hand_frames(R)
        hsup = lambda P_, s__, hw_, Bn_: hand_supports(R, root, task, s__, P_, hd, hw_, Bn_, R.hf)
    Q0, lock, info, s, TG = retarget_ik(R, H, FP, dt, st, sup, ct=ct, hd=hd, n_iter=0 if reeval else None, hsup=hsup, sup_ank=sup_ank)
    info["plates_mode"] = PLATES_MODE
    if PLATES_MODE == "floor":
        info["stake_top"] = STAKE_TOP if task.startswith(STAKE_TASKS) else 0.0
    foot_support = np.where(np.isfinite(sup), s * np.nan_to_num(sup), np.nan)
    if HF["on"]:
        info["hand_end_effector"] = "hook" if hf_hook(R, task) else "hand"
    if TG.get("sup") is not None:
        info["hand_supports"] = [dict(hand="LR"[k], a=int(a), b=int(b), support=nm) for k, a, b, nm in TG["sup"]["runs"]]
    obst = obstacle_model(R, root, task, s)
    hist = []
    if reeval:
        old = json.load(open(os.path.join(out_root, "Dynamic", task, clip + "_report.json"), encoding="utf-8"))
        hist = [(None, None, None, old.get("opt_final_cost"))]
        Q1 = np.load(os.path.join(out_root, "Kinematic", task, clip + ".npz"))["qpos"]
    else:
        Q1 = traj_opt(R, smooth_traj(Q0), TG, fps, ct, hd, dyn=False, log=hist, obst=obst)
    ev1 = evaluate(R, Q1, ct, fps, lock, hd, H, acc_meas, obst=obst)
    if not reeval:
        os.makedirs(os.path.join(out_root, "Kinematic", task), exist_ok=True)
        np.savez_compressed(os.path.join(out_root, "Kinematic", task, clip + ".npz"), qpos=Q1, fps=np.array(fps), foot_contact=ct,
                            foot_planted=st, hand_contact=hd, joint_names=np.array(R.jnames), scale=np.array(s),
                            foot_support=foot_support, foot_plate=pid)
    # step 2: dynamic.  Same optimisation plus the COM-dynamics term (contacts must be able to produce the COM
    # acceleration: ballistic in flight, unilateral + friction on the feet, <= 0.5 BW per holding hand)
    if reeval:
        Q = np.load(os.path.join(out_root, "Dynamic", task, clip + ".npz"))["qpos"]
    else:
        kin_it = TOP["iters_kin"]
        TOP["iters_kin"] = 0
        try:
            Q = traj_opt(R, Q1, TG, fps, ct, hd, dyn=True, log=hist, acc_meas=acc_meas if TOP.get("use_plates", True) else None, obst=obst)
        finally:
            TOP["iters_kin"] = kin_it
    ev2 = evaluate(R, Q, ct, fps, lock, hd, H, acc_meas, obst=obst)
    if not reeval:
        os.makedirs(os.path.join(out_root, "Dynamic", task), exist_ok=True)
        np.savez_compressed(os.path.join(out_root, "Dynamic", task, clip + ".npz"), qpos=Q, fps=np.array(fps), foot_contact=ct,
                            foot_planted=st, hand_contact=hd, joint_names=np.array(R.jnames), scale=np.array(s),
                            foot_support=foot_support, foot_plate=pid)
    shift = np.zeros((1, 3))
    info["plates"] = pinfo
    info["clock"] = TOP["clock"]
    rep = dict(clip=clip, task=task, robot=R.name, frames=len(Q), info=info,
               n_flights=len([r_ for r_ in runs(~(ct.any(1) | hd.any(1))) if r_[1] - r_[0] >= 7]),
               hand_support_s=round(float(hd.any(1).sum() / fps), 2),
               root_shift_max_m=0.0, opt_final_cost=hist[-1][3] if hist else None, step1=ev1, step2=ev2)
    if R.name == "G1":
        try:
            qv = vendor_reference(R, task, clip)
            if len(qv) == len(Q):
                rep["vendor"] = evaluate(R, smooth_traj(qv), ct, fps0, lock, hd, H, acc_meas_same)
        except Exception as ex:  # noqa: BLE001
            rep["vendor_error"] = repr(ex)
    json.dump(rep, open(os.path.join(out_root, "Dynamic", task, clip + "_report.json"), "w"), indent=1)
    return rep


_ROBOTS = {}


def _work(job):
    root, robot, clip, iters, force, reeval, suffix, obst_on = job
    OBST["on"] = obst_on
    OBST["w"] = float(os.environ.get("RT_OBST_W", OBST["w"]))      # obstacle weight override (staging runs)
    OBST["clear"] = float(os.environ.get("RT_OBST_CLEAR", OBST["clear"]))
    # WPT clearance test: the contact search margin must exceed the clearance, else the far pairs are never seen
    OBST["margin"] = max(OBST["margin"], OBST["clear"] + 0.03)
    HF["on"] = os.environ.get("RT_HAND_FIX", "0") == "1"
    task = clip.rsplit("_", 2)[0]
    out_root = os.path.join(root, f"Retargeted_{robot}{suffix}")
    rp = os.path.join(out_root, "Dynamic", task, clip + "_report.json")
    if os.path.exists(rp) and not force and not reeval:
        return json.load(open(rp))
    if robot not in _ROBOTS:
        _ROBOTS[robot] = Robot(robot)
    try:
        return process_clip(_ROBOTS[robot], root, clip, iters, out_root=out_root, reeval=reeval)
    except Exception as ex:  # noqa: BLE001
        import traceback
        return dict(clip=clip, task=task, robot=robot, error=repr(ex), tb=traceback.format_exc()[-600:])


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--robots", nargs="+", default=["G1"])
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reeval", action="store_true", help="re-evaluate the saved trajectories only (no optimisation)")
    ap.add_argument("--obstacles", action="store_true", help="keep the robot outside obstacles/<Task>/geometry.json")
    ap.add_argument("--out-suffix", default="", help="write to Retargeted_<robot><suffix> (staging runs)")
    args = ap.parse_args()
    data = os.path.join(args.root, "Human metrics", "Data")
    if args.clips:
        clips = args.clips
    else:
        tasks = args.tasks or sorted(d for d in os.listdir(data) if os.path.isdir(os.path.join(data, d)))
        clips = [os.path.basename(p)[:-4] for t in tasks for p in sorted(glob.glob(os.path.join(data, t, "BVH", "*.bvh")))]
    # long clips first (better load balance), robots interleaved
    clips.sort(key=lambda c: -os.path.getsize(os.path.join(data, c.rsplit("_", 2)[0], "BVH", c + ".bvh")))
    jobs = [(args.root, rb, c, args.iters, args.force, args.reeval, args.out_suffix, args.obstacles) for c in clips for rb in args.robots]
    reps = {rb: [] for rb in args.robots}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_work, jobs, chunksize=1):
            reps[r["robot"]].append(r)
            print(json.dumps({k: r[k] for k in ("robot", "clip") if k in r} | ({"error": r["error"]} if "error" in r else
                  {"res2": r["step2"]["residual_p95_bw"], "pen2": r["step2"]["sole_penetration_max_mm"]})), flush=True)
    for rb, rs in reps.items():
        # summary over every report on disk (a partial / --clips run must not drop the other clips), plus this run's errors
        done = {}
        for rp in sorted(glob.glob(os.path.join(args.root, f"Retargeted_{rb}{args.out_suffix}", "Dynamic", "*", "*_report.json"))):
            rr = json.load(open(rp, encoding="utf-8"))
            if os.path.exists(os.path.join(data, rr["task"], "BVH", rr["clip"] + ".bvh")):  # deleted trials drop out
                done[rr["clip"]] = rr
        rs = sorted(list(done.values()) + [r for r in rs if "error" in r and r["clip"] not in done], key=lambda r: (r["task"], r["clip"]))
        rows = []
        for r in rs:
            if "error" in r:
                rows.append(dict(clip=r["clip"], task=r["task"], error=r["error"]))
                continue
            row = dict(clip=r["clip"], task=r["task"], frames=r["frames"], scale=r["info"]["scale"], hand_support_s=r.get("hand_support_s"),
                       root_shift_max_m=r["root_shift_max_m"])
            for ver in ("vendor", "step1", "step2"):
                if ver in r:
                    for k, v in r[ver].items():
                        if k != "torque_worst":
                            row[f"{ver}_{k}"] = v
            rows.append(row)
        keys = []
        for row in rows:
            for k in row:
                if k not in keys:
                    keys.append(k)
        import csv as _csv
        with open(os.path.join(args.root, f"Retargeted_{rb}{args.out_suffix}", "retarget_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = _csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
