"""Evaluate a retargeting baseline with the SAME metrics as the released references (tools/retarget.evaluate), at the
baseline's frame rate, using the released references' contact labels / stance locks / plate accelerations (subsampled
to that rate).  The released references are evaluated at the same rate for a like-for-like table.
Adds the obstacle penetration (robot collision geoms vs obstacles/<Task>/geometry.json scaled by the clip's s).

  python eval_baseline.py <workspace root> <baseline dir: <dir>/<Task>/<clip>.npz> --robot G1 --name omni [--clips ...]
  -> <baseline dir>/eval_<name>.json (per clip: baseline + released metrics)
"""
import argparse, glob, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("bdir"); ap.add_argument("--robot", required=True); ap.add_argument("--name", default="baseline")
ap.add_argument("--clips", nargs="*"); ap.add_argument("--shard", default="0/1")
ap.add_argument("--ref-suffix", default="", help="released references Retargeted_<robot><suffix> (e.g. _v1)")
ap.add_argument("--ref-dir", default=None, help="released references <ref-dir>/Dynamic/<Task>/<clip>.npz (overrides --ref-suffix)")
ap.add_argument("--out-dir", default=None, help="write eval_<name>_*.json here instead of the baseline dir")
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.root, "tools"))
import retarget as RT  # noqa: E402
RT.OBST["on"] = True                      # obstacle model for the penetration metric only (no optimisation here)
R = RT.Robot(a.robot)
files = sorted(glob.glob(os.path.join(a.bdir, "*", "*.npz")))
if a.clips:
    files = [f for f in files if os.path.basename(f)[:-4] in a.clips]
i, n = map(int, a.shard.split("/")); files = files[i::n]
out_p = os.path.join(a.out_dir or a.bdir, f"eval_{a.name}_{i}of{n}.json")
REF = a.ref_dir or os.path.join(a.root, f"Retargeted_{a.robot}{a.ref_suffix}")
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
for f in files:
    clip = os.path.basename(f)[:-4]; task = clip.rsplit("_", 2)[0]
    if clip in res and "error" not in res[clip]:
        continue
    try:
        zb = np.load(f); Qb = zb["qpos"]; fb = float(zb["fps"])
        zr = np.load(os.path.join(REF, "Dynamic", task, clip + ".npz"))
        Qr, fr = zr["qpos"], float(zr["fps"])
        k = int(round(fr / fb))
        bvh = os.path.join(a.root, "Human metrics", "Data", task, "BVH", clip + ".bvh")
        H, FP, dt = RT.human_keys(bvh)
        st, sup = RT.human_stances(H, FP, dt, RT.raised_plates(a.root, task))
        ct = RT.human_contacts(H, FP, dt, st, sup); hd = RT.human_hands(H, FP, dt, task)
        ct, grf, pinfo = RT.plate_contacts(a.root, task, clip, ct, hd, fr, H)   # H -> CoP foot labels as the release
        mh, _ = RT.human_mass(a.root, clip)
        s = float(zr["scale"])
        acc = s * (grf / mh - np.array([0.0, 0.0, RT.G]))
        _, lock, _, _, _ = RT.retarget_ik(R, H, FP, dt, st, sup, ct=ct, hd=hd, n_iter=0)
        T = min(len(Qb), (len(Qr) + k - 1) // k)
        sub = lambda x: x[::k][:T]
        lock_b = [{(min(a_ // k, T - 1), min(b_ // k, T - 1)): v for (a_, b_), v in L.items() if a_ // k < T} for L in lock]
        Hs = {key: sub(v) for key, v in H.items()}
        obst = RT.obstacle_model(R, a.root, task, s)
        ev_b = RT.evaluate(R, Qb[:T], sub(ct), fb, lock_b, sub(hd), Hs, sub(acc), obst=obst)
        ev_r = RT.evaluate(R, sub(Qr), sub(ct), fb, lock_b, sub(hd), Hs, sub(acc), obst=obst)
        res[clip] = dict(task=task, fps=fb, frames=T, baseline=ev_b, released=ev_r)
        print(json.dumps(dict(clip=clip, res_b=ev_b["residual_p95_bw"], res_r=ev_r["residual_p95_bw"],
                              obst_b=ev_b.get("obst_pen_max_mm"), obst_r=ev_r.get("obst_pen_max_mm"),
                              legs_b=ev_b.get("fid_legs_deg"), legs_r=ev_r.get("fid_legs_deg"))), flush=True)
    except Exception as ex:  # noqa: BLE001
        res[clip] = dict(task=task, error=repr(ex))
        print(json.dumps(dict(clip=clip, error=repr(ex))), flush=True)
    json.dump(res, open(out_p, "w"), indent=1)
