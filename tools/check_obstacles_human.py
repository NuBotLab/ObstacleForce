"""Consistency of obstacles/<Task>/geometry.json with the HUMAN motion (human scale, lab frame, robot-world axes).

  penetration : body joint centres inside a primitive (signed distance < -PEN) -> the primitive is too big / misplaced
  support     : stationary toe points above the floor (speed < V_ST, z > Z_MIN) farther than GAP from every surface
                -> a support surface is missing / too low / misplaced (printed as clusters)

  python check_obstacles_human.py <workspace root> <points dir (obst_points.py)> [--tasks ...] [--geometry name.json]
"""
import argparse, json, os
import numpy as np

PEN, V_ST, Z_MIN, GAP, SOLE_GAP = 0.03, 0.25, 0.10, 0.08, 0.05
TOES = ("LeftToe", "LeftToeTip", "RightToe", "RightToeTip")


def rotm(p):
    a, b = np.deg2rad(p.get("yaw", 0.0)), np.deg2rad(-p.get("pitch", 0.0))
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    r = np.deg2rad(p.get("roll", 0.0))
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    return Rx @ Ry @ Rz     # = mju_euler2Quat([roll, -pitch, yaw], "xyz"): intrinsic x-y-z


def sdf(p, X):
    """signed distance of points X (N,3) to primitive p (negative inside)."""
    if p["type"] == "box":
        R = rotm(p); q = (X - np.array(p["c"])) @ R
        d = np.abs(q) - np.array(p["h"])
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
    a, b = np.array(p["a"]), np.array(p["b"]); ab = b - a
    t = np.clip(((X - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(X - (a + t[:, None] * ab), axis=1) - p["r"]


def clusters(P, thr=0.25):
    from scipy.cluster.hierarchy import fcluster, linkage
    if len(P) < 2:
        return [P] if len(P) else []
    if len(P) > 5000:
        P = P[np.random.default_rng(0).choice(len(P), 5000, replace=False)]
    lab = fcluster(linkage(P, "single"), thr, "distance")
    return sorted([P[lab == c] for c in np.unique(lab)], key=len, reverse=True)


FOOT = {"L": ("LeftFoot", "LeftToe", "LeftToeTip"), "R": ("RightFoot", "RightToe", "RightToeTip")}
ANKLE_H, TOE_H = 0.075, 0.025      # joint heights above the sole (flat-foot stance on the plates)


def planted_feet(X, V, keys, zmin=Z_MIN):
    """planted feet of one trial: ankle + toe joints slower than V_ST.  -> sole samples (N,6,3) from the heel
    (ankle - ANKLE_H, 5 cm back) to the toe tip (- TOE_H), the sole midpoint (N,3) and the frame index."""
    S, M, F = [], [], []
    for a, t, tt in FOOT.values():
        ia, it, itt = keys.index(a), keys.index(t), keys.index(tt)
        st = (V[:, ia] < V_ST) & (V[:, it] < V_ST) & (X[:, it, 2] > zmin)
        if not st.any():
            continue
        A = X[st, ia] - [0, 0, ANKLE_H]; Tt = X[st, itt] - [0, 0, TOE_H]
        dvec = Tt - A; heel = A - 0.05 * dvec / np.maximum(np.linalg.norm(dvec, axis=1, keepdims=True), 1e-6)
        S.append(np.stack([heel + u * (Tt - heel) for u in np.linspace(0, 1, 6)], 1)); M.append((heel + Tt) / 2)
        F.append(np.flatnonzero(st))
    if not S:
        return np.zeros((0, 6, 3)), np.zeros((0, 3)), np.zeros(0, int)
    return np.concatenate(S), np.concatenate(M), np.concatenate(F)


def foot_gap(prims, S):
    """distance of each planted foot's sole (closest of its samples) to the nearest surface."""
    if not prims or not len(S):
        return np.full(len(S), 9.0)
    flat = S.reshape(-1, 3)
    d = np.min(np.stack([np.abs(sdf(p, flat)) for p in prims]), 0).reshape(S.shape[:2])
    return d.min(1)


def check(root, pdir, task, gname):
    g = json.load(open(os.path.join(root, "obstacles", task, gname), encoding="utf-8"))
    prims = [p for p in g["primitives"] if not p.get("zone")]
    d = np.load(os.path.join(pdir, task + ".npz"), allow_pickle=True)
    keys = [str(k) for k in d["keys"]]
    clips = sorted({k.split("/")[0] for k in d.files if k != "keys"})
    ti = [keys.index(k) for k in TOES]
    pen = {p["name"]: dict(trials=0, frames=0, max=0.0, joints={}) for p in prims}
    unsup = []
    for c in clips:
        X, V = d[c + "/X"], d[c + "/v"].astype(float)
        T, J, _ = X.shape
        flat = X.reshape(-1, 3)
        for p in prims:
            s = sdf(p, flat).reshape(T, J)
            bad = s < -PEN
            if bad.any():
                e = pen[p["name"]]; e["trials"] += 1; e["frames"] += int(bad.any(1).sum()); e["max"] = max(e["max"], float(-s.min()))
                for j in np.flatnonzero(bad.any(0)):
                    e["joints"][keys[j]] = e["joints"].get(keys[j], 0) + 1
        S, Mid, _ = planted_feet(X, V, keys, zmin=0.12)
        if len(S) and prims:
            gap = foot_gap(prims, S)
            unsup += [(c, *x) for x in Mid[gap > SOLE_GAP]]
    nst = len(clips)
    print(f"== {task}  ({nst} trials, {gname})")
    for n, e in pen.items():
        if e["trials"]:
            top = sorted(e["joints"].items(), key=lambda kv: -kv[1])[:4]
            print(f"   PEN {n:<16} trials {e['trials']:>3}/{nst}  frames {e['frames']:>5}  max {e['max']:.3f} m  joints {top}")
    if unsup:
        P = np.array([u[1:] for u in unsup], float); who = np.array([u[0] for u in unsup])
        for C in clusters(P)[:6]:
            if len(C) < 10:
                continue
            idx = [i for i in range(len(P)) if np.any(np.all(np.isclose(P[i], C), 1))] if len(P) < 3000 else []
            ntr = len(set(who[idx])) if idx else -1
            lo, hi = C.min(0), C.max(0)
            print(f"   UNSUPPORTED foot cluster n {len(C):>5} trials {ntr:>3}  x {lo[0]:.2f}..{hi[0]:.2f}  y {lo[1]:.2f}..{hi[1]:.2f}  z {lo[2]:.2f}..{hi[2]:.2f} (median z {np.median(C[:, 2]):.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("points"); ap.add_argument("--tasks", nargs="*"); ap.add_argument("--geometry", default="geometry.json")
    a = ap.parse_args()
    tasks = a.tasks or sorted(t for t in os.listdir(os.path.join(a.root, "obstacles")) if os.path.exists(os.path.join(a.root, "obstacles", t, a.geometry)))
    for t in tasks:
        if os.path.exists(os.path.join(a.points, t + ".npz")):
            check(a.root, a.points, t, a.geometry)
