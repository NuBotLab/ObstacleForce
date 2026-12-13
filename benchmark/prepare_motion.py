"""Benchmark references: every clip starts and ends standing still.

From Retargeted_Final/<robot>/Dynamic/<Task>/<clip>.npz (legacy layout fallback; 120 Hz, scaled lab frame):
  1. crop     the course part: obstacle interaction = a sole > 0.20 m above the floor, running (root > 2.0 m/s)
              or a deep crouch (root < 0.75 x standing height).  Start = the LAST still moment (root < 0.1 m/s,
              both feet down, upright, not in T-pose) at least 0.3 s before the first interaction (else the slowest
              such double-support moment); end = the FIRST still moment after the last interaction (else the
              slowest double-support moment after it).
  2. still    playback-speed warp: hold the first frame T_HOLD s, speed 0 -> 1 over T_RAMP s (raised cosine),
              real time, speed 1 -> 0 over T_RAMP s, hold the last frame T_HOLD s.  Velocities are therefore
              exactly zero at both ends and continuous everywhere.
  3. export   50 Hz mjlab motion file (export_motion.motion), plus scale / crop / warp metadata.
The frame stays the scaled lab frame of the references, so the obstacles of obstacles/<Task>/geometry.json
scaled by the clip's s line up with the motion.

  python prepare_motion.py <workspace root> <out dir> --robot T800 [--tasks ...] [--clips ...] [--reference-root <robot-directory container> | --suffix <legacy-version>]
"""
import argparse, glob, json, os, sys
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_motion import XML, FPS_OUT, motion, reference_directory  # noqa: E402

T_HOLD, T_RAMP = 1.0, 0.6   # hold (s); shortest ramp (s), longer when the clip starts / ends moving: 0.6 + 1.0 s per m/s, <= 2 s
SOLE = {"G1": ("left_ankle_roll_link", "right_ankle_roll_link", 0.035),
        "ZhiXinger": ("L_ankle_roll_link", "R_ankle_roll_link", 0.048),
        "ZhiXingerLite": ("L_ankle_roll_link", "R_ankle_roll_link", 0.045),
        "T800": ("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R", 0.067)}
HANDS = {"G1": ("left_wrist_yaw_link", "right_wrist_yaw_link"), "ZhiXinger": ("L_wrist_yaw_link", "R_wrist_yaw_link"),
         "ZhiXingerLite": ("L_wrist_yaw_link", "R_wrist_yaw_link"),
         "T800": ("LINK_WRIST_END_L", "LINK_WRIST_END_R")}


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def crop(m, Q, fps, ct, hd, robot):
    d = mujoco.MjData(m)
    T = len(Q)
    fb = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in SOLE[robot][:2]]
    hb = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in HANDS[robot]]
    sole = np.zeros((T, 2)); hands = np.zeros((T, 2, 3))
    for t in range(T):
        d.qpos[:] = Q[t]; mujoco.mj_kinematics(m, d)
        sole[t] = [d.xpos[b][2] - SOLE[robot][2] for b in fb]
        hands[t] = [d.xpos[b] for b in hb]
    v = gaussian_filter1d(np.linalg.norm(np.gradient(Q[:, :2], axis=0), axis=1) * fps, 0.1 * fps)
    both = ct.all(1) & (sole.max(1) < 0.06)
    z_stand = float(np.median(Q[both & (v < 0.2), 2])) if (both & (v < 0.2)).sum() > 10 else float(np.percentile(Q[:, 2], 80))
    upright = Q[:, 2] > 0.9 * z_stand
    hdist = np.linalg.norm(hands[:, 0] - hands[:, 1], axis=1)
    tpose = (hdist > 0.85 * np.percentile(hdist, 99.5)) & (hands[:, :, 2].min(1) > Q[:, 2] + 0.15)
    inter = (sole.max(1) > 0.20) | (v > 2.0) | (Q[:, 2] < 0.75 * z_stand)
    inter = gaussian_filter1d(inter.astype(float), 0.05 * fps) > 0.5
    if not inter.any():
        return 0, T - 1, dict(note="no interaction found")
    first, last = int(np.argmax(inter)), int(T - 1 - np.argmax(inter[::-1]))
    ok = both & upright & ~tpose
    pre = range(0, max(first - int(0.3 * fps), 1))
    still0 = [t for t in pre if ok[t] and v[t] < 0.15]
    cand0 = [t for t in pre if ok[t]] or [t for t in range(0, max(first, 1)) if ct[t].all()]
    s0 = still0[-1] if still0 else (cand0[int(np.argmin(v[cand0]))] if cand0 else 0)
    post = range(last, T)
    still1 = [t for t in post if ok[t] and v[t] < 0.15]
    slow1 = [t for t in post if ok[t] and v[t] < 0.3]
    if still1:
        s1 = still1[0]
    elif slow1:
        c1 = [u for u in range(slow1[0], min(slow1[0] + int(1.0 * fps), T)) if ok[u]] or [slow1[0]]
        s1 = c1[int(np.argmin(v[c1]))]
    else:
        cand1 = [t for t in post if ct[t].all()]
        s1 = cand1[int(np.argmin(v[cand1]))] if cand1 else T - 1
    return s0, s1, dict(first_interaction=first, last_interaction=last, start_speed=round(float(v[s0]), 3),
                        end_speed=round(float(v[s1]), 3), z_stand=round(z_stand, 3),
                        start_double_support=bool(ct[s0].all()), end_double_support=bool(ct[s1].all()))


def warp(Q, fps_in, fps_out, r_in=T_RAMP, r_out=T_RAMP):
    """still -> ramp in -> real time -> ramp out -> still; returns resampled qpos and the source frame of every
    output frame."""
    L = (len(Q) - 1) / fps_in                                    # source duration (s)
    t_mid = max(L - r_in / 2 - r_out / 2, 0.0)
    total = 2 * T_HOLD + r_in + r_out + t_mid
    t_out = np.arange(0, total + 1e-9, 1.0 / fps_out)
    src = np.zeros_like(t_out)
    for i, t in enumerate(t_out):
        if t < T_HOLD:
            s = 0.0
        elif t < T_HOLD + r_in:                                    # integral of (1 - cos(pi u)) / 2
            u = (t - T_HOLD) / r_in
            s = r_in * (u - np.sin(np.pi * u) / np.pi) / 2
        elif t < T_HOLD + r_in + t_mid:
            s = r_in / 2 + (t - T_HOLD - r_in)
        elif t < T_HOLD + r_in + r_out + t_mid:
            u = (t - T_HOLD - r_in - t_mid) / r_out
            s = r_in / 2 + t_mid + r_out * (u + np.sin(np.pi * u) / np.pi) / 2
        else:
            s = L
        src[i] = min(s, L)
    x = src * fps_in
    out = np.zeros((len(x), Q.shape[1]))
    for i, xx in enumerate(x):
        a = int(np.floor(xx)); b = min(a + 1, len(Q) - 1); u = xx - a
        out[i, :3] = (1 - u) * Q[a, :3] + u * Q[b, :3]
        out[i, 7:] = (1 - u) * Q[a, 7:] + u * Q[b, 7:]
        qa, qb = Q[a, 3:7], Q[b, 3:7].copy()
        if np.dot(qa, qb) < 0:
            qb = -qb
        qq = (1 - u) * qa + u * qb
        out[i, 3:7] = qq / np.linalg.norm(qq)
    return out, x


def interp_q(Q, x):
    """qpos at fractional source frames x (linear, quaternion nlerp)."""
    out = np.zeros((len(x), Q.shape[1]))
    for i, xx in enumerate(x):
        a = min(int(np.floor(xx)), len(Q) - 1); b = min(a + 1, len(Q) - 1); u = xx - a
        out[i, :3] = (1 - u) * Q[a, :3] + u * Q[b, :3]
        out[i, 7:] = (1 - u) * Q[a, 7:] + u * Q[b, 7:]
        qa, qb = Q[a, 3:7], Q[b, 3:7].copy()
        if np.dot(qa, qb) < 0:
            qb = -qb
        qq = (1 - u) * qa + u * qb
        out[i, 3:7] = qq / np.linalg.norm(qq)
    return out


def slow_hand_phases(Q, hd, fps, k, pre_s, post_s):
    """test (env P3_SLOW=k > 1): play the hand-support phases (hand_contact, widened by pre_s before and
    post_s after) k times slower, 0.1 s smooth speed transitions; the path is unchanged.  -> (Q', source frame of
    every Q' frame)."""
    on = hd.any(1).astype(float)
    w = np.zeros(len(on), bool)
    for t in np.flatnonzero(on > 0):
        w[max(0, t - int(pre_s * fps)):t + int(post_s * fps) + 1] = True
    v = gaussian_filter1d(np.where(w, 1.0 / k, 1.0), 0.1 * fps)
    return retime(Q, v)


def cap_speed(Q, fps, vmax):
    """test (env P3_VMAX=<m/s>): wherever the horizontal root speed exceeds vmax (0.2 s smoothed), play
    the motion slower so that it stays at about vmax (0.1 s smooth speed transitions); the path is unchanged."""
    sp = gaussian_filter1d(np.linalg.norm(np.gradient(Q[:, :2], axis=0), axis=1) * fps, 0.1 * fps)
    v = gaussian_filter1d(np.minimum(1.0, vmax / np.maximum(sp, 1e-6)), 0.1 * fps)
    return retime(Q, v)


def retime(Q, v):
    """play source frame i at speed v[i] (1 = real time) -> (Q', source frame of every Q' frame)."""
    xs = [0.0]
    while xs[-1] < len(Q) - 1:
        xs.append(min(xs[-1] + float(np.interp(xs[-1], np.arange(len(v)), v)), len(Q) - 1.0))
    xs = np.array(xs)
    return interp_q(Q, xs), xs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out"); ap.add_argument("--robot", required=True)
    ap.add_argument("--tasks", nargs="*"); ap.add_argument("--clips", nargs="*")
    ap.add_argument("--scene", default="", help="v2: write <clip>_scene.json (benchmark/p3_scene.py)")
    ap.add_argument("--geo", default="geometry_v2.json", help="geometry file of the v2 scene (obstacles/<Task>/<geo>)")
    ap.add_argument("--suffix", default="", help="non-empty: read exactly Retargeted_<robot><suffix>; never substitute published references")
    ap.add_argument("--reference-root", help="root containing <robot>/Dynamic; incompatible with a non-empty --suffix")
    ap.add_argument("--reference-dir", help="directory with Dynamic/<Task>/<clip>.npz, e.g. <dataset>/benchmark/G1/v2s")
    ap.add_argument("--scene-dir", help="released per-trial scenes, e.g. <dataset>/benchmark/scenes/G1@s: copy "
                    "<Task>/<clip>_scene.json instead of building it from obstacles/<Task>/geometry_v2.json")
    ap.add_argument("--out-name", help="output subfolder instead of <robot>, e.g. G1@s (the robot name of the task id)")
    a = ap.parse_args()
    if a.suffix and a.reference_root is not None:
        ap.error("non-empty --suffix and --reference-root are mutually exclusive")
    refs = (a.reference_dir if a.reference_dir else os.path.join(a.root, f"Retargeted_{a.robot}{a.suffix}") if a.suffix
            else reference_directory(a.root, a.robot, a.reference_root))
    oname = a.out_name or a.robot
    dynamic = os.path.join(refs, "Dynamic")
    if not os.path.isdir(dynamic):
        raise FileNotFoundError(f"Selected reference Dynamic directory missing (no version fallback): {dynamic}")
    files = sorted(glob.glob(os.path.join(dynamic, "*", "*.npz")))
    if a.tasks:
        files = [f for f in files if os.path.basename(os.path.dirname(f)) in a.tasks]
    if a.clips:
        files = [f for f in files if os.path.basename(f)[:-4] in a.clips]
    if not files:
        raise FileNotFoundError(f"No reference clips matched in {dynamic}; tasks={a.tasks}, clips={a.clips}")
    m = mujoco.MjModel.from_xml_path(os.path.join(a.root, XML[a.robot]))
    rows = []
    for f in files:
        z = np.load(f)
        assert [str(x) for x in z["joint_names"]] == [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
        Q, fps = z["qpos"], float(z["fps"])
        s0, s1, info = crop(m, Q, fps, z["foot_contact"].astype(bool), z["hand_contact"].astype(bool), a.robot)
        r_in = float(np.clip(T_RAMP + 1.0 * info.get("start_speed", 0.0), T_RAMP, 2.0))
        r_out = float(np.clip(T_RAMP + 1.0 * info.get("end_speed", 0.0), T_RAMP, 2.0))
        k_slow = float(os.environ.get("P3_SLOW", "1") or 1)
        vmax = float(os.environ.get("P3_VMAX", "0") or 0)
        if vmax > 0:
            Qc, xs = cap_speed(Q[s0:s1 + 1], fps, vmax)
            Qw, src = warp(Qc, fps, FPS_OUT, r_in, r_out)
            src = np.interp(src, np.arange(len(xs)), xs)
            info.update(vmax=vmax, vmax_added_s=round((len(xs) - (s1 - s0 + 1)) / fps, 2))
        elif k_slow > 1:
            Qc, xs = slow_hand_phases(Q[s0:s1 + 1], z["hand_contact"][s0:s1 + 1].astype(bool), fps, k_slow,
                                      float(os.environ.get("P3_SLOW_PRE", "0.6")), float(os.environ.get("P3_SLOW_POST", "0.3")))
            Qw, src = warp(Qc, fps, FPS_OUT, r_in, r_out)
            src = np.interp(src, np.arange(len(xs)), xs)
            info.update(slow=k_slow, slow_added_s=round((len(xs) - (s1 - s0 + 1)) / fps, 2))
        else:
            Qw, src = warp(Q[s0:s1 + 1], fps, FPS_OUT, r_in, r_out)
        info.update(ramp_in_s=round(r_in, 2), ramp_out_s=round(r_out, 2))
        task = os.path.basename(os.path.dirname(f)); clip = os.path.basename(f)[:-4]
        od = os.path.join(a.out, oname, task); os.makedirs(od, exist_ok=True)
        mo = motion(m, Qw, FPS_OUT)
        extra = {}
        if a.scene_dir:   # released scene of this trial
            srcabs = np.clip(np.round(src + s0).astype(int), 0, len(Q) - 1)
            if "foot_plate" in z.files:
                extra["foot_plate"] = z["foot_plate"][srcabs].astype(np.int16)
            sc = json.load(open(os.path.join(a.scene_dir, task, clip + "_scene.json"), encoding="utf-8"))
            json.dump(sc, open(os.path.join(od, clip + "_scene.json"), "w", encoding="utf-8"), indent=1)
            info.update(n_stakes=len(sc["stakes"]))
        elif a.scene == "v2":   # v2 benchmark scene (no plates, stakes, P1 bridge, P2 course)
            import p3_scene
            srcabs = np.clip(np.round(src + s0).astype(int), 0, len(Q) - 1)
            fp50 = z["foot_plate"][srcabs] if "foot_plate" in z.files else None
            if fp50 is not None:
                extra["foot_plate"] = fp50.astype(np.int16)
            geo = json.load(open(p3_scene.geometry_path(a.root, task, a.geo), encoding="utf-8"))
            sc = p3_scene.build_clip_scene(task, geo, float(z["scale"]), m, mo, fp50, SOLE[a.robot][:2])
            sc.update(clip=clip, robot=a.robot, geometry=a.geo, source=os.path.relpath(f, a.root))
            json.dump(sc, open(os.path.join(od, clip + "_scene.json"), "w", encoding="utf-8"), indent=1)
            info.update(n_stakes=len(sc["stakes"]), mat_cut_m=[q.get("cut_m") for q in sc["prims"] if q.get("mat")])
        np.savez_compressed(os.path.join(od, clip + "_motion.npz"), scale=z["scale"], crop=np.array([s0, s1]),
                            src_frame=(src + s0).astype(np.float32), hold_s=np.array(T_HOLD), ramp_s=np.array([r_in, r_out]), **mo, **extra)
        row = dict(clip=clip, task=task, frames_in=len(Q), crop=[int(s0), int(s1)], crop_s=round((s1 - s0) / fps, 2),
                   out_s=round(len(Qw) / FPS_OUT, 2), scale=round(float(z["scale"]), 4), **info)
        rows.append(row)
        print(json.dumps(row), flush=True)
    json.dump(rows, open(os.path.join(a.out, oname, "prepare_log.json"), "w"), indent=1)
