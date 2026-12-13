"""Penetration of the robot references into obstacles/<Task>/geometry.json (--check), and the abandoned robot-side fit.
(The fit shrinks obstacles to the robots -- rejected: robot hands are bigger than human hands; v1 geometry is
built from the human data instead, tools/obstacles_v1.py, and the robots are kept out of it in retarget.py --obstacles.)


v0 was reconstructed from the human data (markers, contact clusters, free space, videos).  The robot references of
all three robots (benchmark motions, every clip scaled by its s) are checked against it with the robots' collision
geoms; every primitive that the references penetrate is shrunk / moved, in human-scale units, until the 98th
percentile of the per-frame penetration is <= TOL:
  box     : each face (+-x, +-y, +-z in the box frame) moves inward by the penetration of the contacts on that face
  capsule : the radius shrinks (down to R_MIN), the rest is a shift of the axis away from the mean contact normal
Repeated ITERS times (a change moves the contacts).  The released geometry is therefore the one the motions were
performed against as far as the data can tell; real props for experiments can be built to it.

  python fit_obstacles.py <workspace root> <motions dir (robot/Task/*_motion.npz)> [--tasks ...] [--write]
  -> obstacles/<Task>/fit_v1.json (report), with --write also geometry.json := v1 (v0 kept as geometry_v0.json)
"""
import argparse, copy, glob, json, os, sys
from multiprocessing import Pool
import mujoco
import numpy as np

TOL, Q, R_MIN, ITERS, STEP_MAX, SUB = 0.01, 0.98, 0.015, 4, 0.15, 2
ROBOTS = ("G1", "ZhiXinger", "ZhiXingerLite", "T800")
_ROB = ROBOTS
ROOT = None


def xml_of(root, robot):
    sys.path.insert(0, os.path.join(root, "benchmark"))
    from export_motion import XML  # noqa: E402
    return os.path.join(root, XML[robot])


def build(xml, prims, s):
    sp = mujoco.MjSpec.from_file(xml)
    for g in sp.geoms:
        col = (g.name or "").endswith("_collision")
        g.contype, g.conaffinity = (1, 0) if col else (0, 0)
    b = sp.worldbody.add_body(); b.name = "obstacles"
    for k, p in enumerate(prims):
        if p.get("zone"):
            continue
        g = b.add_geom(); g.name = f"obst_{k}"; g.contype, g.conaffinity = 0, 1
        if p["type"] == "box":
            g.type = mujoco.mjtGeom.mjGEOM_BOX; g.size = list(s * np.array(p["h"])); g.pos = list(s * np.array(p["c"]))
            q = np.zeros(4); mujoco.mju_euler2Quat(q, np.deg2rad([p.get("roll", 0.0), -p.get("pitch", 0.0), p.get("yaw", 0.0)]), "xyz"); g.quat = q
        else:
            g.type = mujoco.mjtGeom.mjGEOM_CAPSULE; g.fromto = list(s * np.array(p["a"])) + list(s * np.array(p["b"])); g.size = [s * p["r"], 0, 0]
    return sp.compile()


def clip_contacts(args):
    """-> list of (prim index, frame, depth human-scale, outward normal (world), box-frame normal or None)."""
    xml, prims, f = args
    d0 = np.load(f); s = float(d0["scale"])
    m = build(xml, prims, s); d = mujoco.MjData(m)
    gid = {}
    for i in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if n.startswith("obst_"):
            gid[i] = int(n[5:])
    out = []
    for t in range(0, len(d0["joint_pos"]), SUB):
        d.qpos[:3] = d0["body_pos_w"][t, 0]; d.qpos[3:7] = d0["body_quat_w"][t, 0]; d.qpos[7:] = d0["joint_pos"][t]
        mujoco.mj_forward(m, d)
        best = {}
        for c in d.contact[:d.ncon]:
            if c.dist >= 0:
                continue
            if c.geom1 in gid:
                k, n = gid[c.geom1], np.array(c.frame[:3])
            elif c.geom2 in gid:
                k, n = gid[c.geom2], -np.array(c.frame[:3])
            else:
                continue
            dep = -c.dist / s
            R = d.geom_xmat[[g for g, kk in gid.items() if kk == k][0]].reshape(3, 3)
            key = (k, tuple(np.round(R.T @ n).astype(int)) if prims[k]["type"] == "box" else None)
            if dep > best.get(key, (0,))[0]:
                best[key] = (dep, n)
        for (k, face), (dep, n) in best.items():
            out.append((k, t, dep, n, face))
    return os.path.basename(f), out


def box_axes(p):
    q = np.zeros(4); mujoco.mju_euler2Quat(q, np.deg2rad([p.get("roll", 0.0), -p.get("pitch", 0.0), p.get("yaw", 0.0)]), "xyz")
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def evaluate(root, mdir, task, prims, pool):
    jobs = []
    for rb in _ROB:
        xml = xml_of(root, rb)
        jobs += [(xml, prims, f) for f in sorted(glob.glob(os.path.join(mdir, rb, task, "*_motion.npz")))]
    res = pool.map(clip_contacts, jobs, chunksize=2)
    allc = [c for _, cs in res for c in cs]
    return allc, len(jobs)


def summarise(prims, allc):
    rows = []
    for k, p in enumerate(prims):
        dk = np.array([c[2] for c in allc if c[0] == k])
        rows.append(dict(name=p["name"], frames=int(len(dk)), p98=round(float(np.quantile(dk, Q)), 3) if len(dk) else 0.0,
                         max=round(float(dk.max()), 3) if len(dk) else 0.0, over2cm=int((dk > 0.02).sum())))
    return rows


def update(prims, allc):
    new = copy.deepcopy(prims); notes = []
    for k, p in enumerate(prims):
        ck = [c for c in allc if c[0] == k]
        if not ck or p.get("zone"):
            continue
        if p["type"] == "box":
            R = box_axes(p); h = np.array(p["h"], float); c0 = np.array(p["c"], float)
            lo, hi = -h.copy(), h.copy()
            for face in {c[4] for c in ck}:
                dep = np.array([c[2] for c in ck if c[4] == face])
                need = min(float(np.quantile(dep, Q)) - TOL, STEP_MAX)
                if need <= 0:
                    continue
                ax = int(np.argmax(np.abs(face))); sg = int(np.sign(face[ax]))
                if sg > 0:
                    hi[ax] -= need
                else:
                    lo[ax] += need
                notes.append(f"{p['name']}: face {'+' if sg > 0 else '-'}{'xyz'[ax]} in {need:.3f}")
            span = np.maximum(hi - lo, 0.02)
            mid = (hi + lo) / 2
            new[k]["h"] = list(np.round(span / 2, 4)); new[k]["c"] = list(np.round(c0 + R @ mid, 4))
        else:
            dep = np.array([c[2] for c in ck]); need = min(float(np.quantile(dep, Q)) - TOL, STEP_MAX)
            if need <= 0:
                continue
            r = p["r"]; r2 = max(r - need, min(R_MIN, r)); rest = need - (r - r2)
            new[k]["r"] = round(r2, 4)
            msg = f"{p['name']}: r {r:.3f} -> {r2:.3f}"
            if rest > 0.002:
                a, b = np.array(p["a"], float), np.array(p["b"], float); u = (b - a) / np.linalg.norm(b - a)
                deep = [c for c in ck if c[2] >= np.quantile(dep, 0.9)]
                nm = np.mean([c[3] for c in deep], 0); nm -= u * (nm @ u)
                if np.linalg.norm(nm) > 0.3:
                    mv = -nm / np.linalg.norm(nm) * rest
                    new[k]["a"] = list(np.round(a + mv, 4)); new[k]["b"] = list(np.round(b + mv, 4))
                    msg += f", axis moved {rest:.3f} along {np.round(-nm / np.linalg.norm(nm), 2).tolist()}"
                else:
                    msg += f", {rest:.3f} left (contacts from all sides)"
            notes.append(msg)
    return new, notes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("motions"); ap.add_argument("--tasks", nargs="*"); ap.add_argument("--write", action="store_true")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--check", action="store_true", help="only report the penetration of the references into the current geometry")
    ap.add_argument("--robots", nargs="*", default=list(ROBOTS))
    a = ap.parse_args()
    tasks = a.tasks or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(a.root, "obstacles", "*", "geometry.json")))
    with Pool(a.procs) as pool:
        for task in tasks:
            gp = os.path.join(a.root, "obstacles", task, "geometry.json")
            g = json.load(open(gp, encoding="utf-8"))
            if not g["primitives"]:
                continue
            v0p = os.path.join(a.root, "obstacles", task, "geometry_v0.json")
            if os.path.exists(v0p) and not a.check:    # always fit from v0
                g = json.load(open(v0p, encoding="utf-8"))
            prims = g["primitives"]
            globals()["_ROB"] = tuple(a.robots); ROBOTS = _ROB
            allc, nclips = evaluate(a.root, a.motions, task, prims, pool)
            before = summarise(prims, allc); log = []
            if a.check:
                print(f"{task} ({nclips} clips, {'/'.join(ROBOTS)}): " + ", ".join(f"{b['name']} max {b['max'] * 100:.1f} cm ({b['over2cm']} frames > 2 cm)"
                                                                               for b in before if b["frames"]) or f"{task}: no contact deeper than 0", flush=True)
                continue
            for it in range(0 if a.check else ITERS):
                prims2, notes = update(prims, allc)
                if not notes:
                    break
                log.append(notes); prims = prims2
                allc, _ = evaluate(a.root, a.motions, task, prims, pool)
            after = summarise(prims, allc)
            rep = dict(task=task, clips=nclips, tol=TOL, quantile=Q, before=before, after=after, iterations=log)
            json.dump(rep, open(os.path.join(a.root, "obstacles", task, "fit_v1.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            print(task, "clips", nclips, flush=True)
            for b0, b1 in zip(before, after):
                if b0["frames"] or b1["frames"]:
                    print(f"   {b0['name']:<16} p98 {b0['p98']:.3f} -> {b1['p98']:.3f}  max {b0['max']:.3f} -> {b1['max']:.3f}  >2cm {b0['over2cm']} -> {b1['over2cm']}", flush=True)
            if a.write:
                if not os.path.exists(v0p):
                    json.dump(g, open(v0p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
                g1 = dict(g); g1["primitives"] = prims
                g1["version"] = "v1: v0 fitted to the robot references (tools/fit_obstacles.py, report fit_v1.json)"
                json.dump(g1, open(gp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
