"""Published reference (Retargeted_Final/<robot>/Dynamic/<Task>/<clip>.npz; legacy Retargeted_<robot> fallback, 120 Hz qpos in the scaled lab frame) ->
mjlab tracking motion file (<out>/<robot>/<Task>/<clip>_motion.npz, 50 Hz): joint_pos / joint_vel and the pose
and velocity of every body of the robot model (mjlab entity order = MJCF order without the world body).

Only mujoco + numpy (runs in the mjlab venv):
  python export_motion.py <workspace root> <out dir> --robot G1 [--tasks T ...] [--clips c ...] [--xml model.xml] [--reference-root <directory containing robot subdirectories>]
"""
import argparse, glob, os
import mujoco
import numpy as np

XML = {
    # robot models in the layout of the released dataset (<dataset root>/robots/<Robot>/model/)
    "G1": os.path.join("robots", "G1", "model", "g1_mjlab_full.xml"),
    "ZhiXinger": os.path.join("robots", "ZhiXinger", "model", "z2_pro_mjlab.xml"),
    "ZhiXingerLite": os.path.join("robots", "ZhiXingerLite", "model", "z2_lite_mjlab.xml"),
    "T800": os.path.join("robots", "T800", "model", "t800_mjlab.xml"),
}
FPS_OUT = 50.0


def reference_directory(root, robot, reference_root=None):
    """Explicit shared reference root > published layout > legacy layout.

    --reference-root contains per-robot directories, e.g. <reference-root>/G1/Dynamic.
    An existing published root is treated as authoritative; an incomplete published
    robot is an error rather than silently mixing in a legacy trajectory version.
    """
    shared = reference_root or os.path.join(root, "Retargeted_Release2")
    if reference_root is not None or os.path.isdir(shared):
        selected = os.path.join(shared, robot)
        if not os.path.isdir(selected):
            raise FileNotFoundError(f"Reference robot directory missing: {selected}")
        return selected
    return os.path.join(root, f"Retargeted_{robot}")


def resample(Q, fps_in, fps_out):
    T = len(Q)
    t_out = np.arange(0, (T - 1) / fps_in + 1e-9, 1.0 / fps_out)
    out = np.zeros((len(t_out), Q.shape[1]))
    for i, t in enumerate(t_out):
        x = t * fps_in
        a = int(np.floor(x)); b = min(a + 1, T - 1); u = x - a
        out[i, :3] = (1 - u) * Q[a, :3] + u * Q[b, :3]
        out[i, 7:] = (1 - u) * Q[a, 7:] + u * Q[b, 7:]
        qa, qb = Q[a, 3:7], Q[b, 3:7].copy()
        if np.dot(qa, qb) < 0:
            qb = -qb
        qq = (1 - u) * qa + u * qb
        out[i, 3:7] = qq / np.linalg.norm(qq)
    return out


def motion(m, Q, fps):
    d = mujoco.MjData(m)
    T = len(Q)
    V = np.zeros((T, m.nv))
    for t in range(T):
        a, b = max(t - 1, 0), min(t + 1, T - 1)
        mujoco.mj_differentiatePos(m, V[t], (b - a) / fps, Q[a], Q[b])
    nb = m.nbody - 1
    bp, bq = np.zeros((T, nb, 3)), np.zeros((T, nb, 4))
    blv, bav = np.zeros((T, nb, 3)), np.zeros((T, nb, 3))
    vel = np.zeros(6)
    for t in range(T):
        d.qpos[:], d.qvel[:] = Q[t], V[t]
        mujoco.mj_forward(m, d)
        bp[t], bq[t] = d.xpos[1:], d.xquat[1:]
        for b in range(nb):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b + 1, vel, 0)
            bav[t, b], blv[t, b] = vel[:3], vel[3:]
    for t in range(1, T):  # quaternion hemisphere continuity
        flip = (bq[t] * bq[t - 1]).sum(-1) < 0
        bq[t, flip] *= -1
    f32 = lambda x: x.astype(np.float32)
    return dict(fps=np.array([fps]), joint_pos=f32(Q[:, 7:]), joint_vel=f32(V[:, 6:]), body_pos_w=f32(bp), body_quat_w=f32(bq),
                body_lin_vel_w=f32(blv), body_ang_vel_w=f32(bav))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out"); ap.add_argument("--robot", required=True)
    ap.add_argument("--tasks", nargs="*"); ap.add_argument("--clips", nargs="*"); ap.add_argument("--xml")
    ap.add_argument("--reference-root", help="reference root containing <robot>/Kinematic and <robot>/Dynamic; overrides published/legacy lookup")
    ap.add_argument("--kinematic", action="store_true", help="use the Kinematic (step 1) references")
    a = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(a.xml or os.path.join(a.root, XML[a.robot]))
    sub = "Kinematic" if a.kinematic else "Dynamic"
    refs = reference_directory(a.root, a.robot, a.reference_root)
    files = sorted(glob.glob(os.path.join(refs, sub, "*", "*.npz")))
    if a.tasks:
        files = [f for f in files if os.path.basename(os.path.dirname(f)) in a.tasks]
    if a.clips:
        files = [f for f in files if os.path.basename(f)[:-4] in a.clips]
    for f in files:
        z = np.load(f)
        names = [str(x) for x in z["joint_names"]]
        mj = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
        assert names == mj, "joint order differs between the reference and the model"
        Q = resample(z["qpos"], float(z["fps"]), FPS_OUT)
        task = os.path.basename(os.path.dirname(f))
        od = os.path.join(a.out, a.robot, task); os.makedirs(od, exist_ok=True)
        np.savez_compressed(os.path.join(od, os.path.basename(f)[:-4] + "_motion.npz"), scale=z["scale"], **motion(m, Q, FPS_OUT))
        print(os.path.basename(f), len(Q), flush=True)
