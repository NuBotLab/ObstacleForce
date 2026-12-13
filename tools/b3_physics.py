"""B3 (lite): ground reaction force from motion only vs the force plates.

Per clip this writes Results_IJRR/b3/clips/<clip>.npz with
  meas   (T, 2)  measured vertical GRF per foot (N), nan where the frame is not evaluable
  hands  (T,)    a hand is in contact (kinematic)
  phase  (T,)    0 single support, 1 double support, 2 landing (first 0.1 s after a flight), -1 not evaluable
  pred_phys (T, 2)  physics baseline (motion only):
      total = m (a_com + g), COM from de Leva (1996) on the BVH joints, 10 Hz low-pass (validate_human.com_traj);
      feet from the kinematic contacts only (no plate information):
        one foot          -> that foot
        alternating step  -> smooth transition assumption (Ren, Jones & Howard 2008): trailing foot
                             F(t) = F(t_hs) exp(-(t / T_ds)^3), T_ds = half the double-support time; lead = total - trailing
        both feet land together (onsets <= 2 frames apart) -> inverse horizontal distance of the COM to each foot
      a foot-only estimator puts the whole load on the feet also while a hand supports (that is the point of the check).
Evaluable frame: every foot in (plate-refined) contact stands alone on a loaded plate (single-foot run).
Learned estimators (GroundLinkNet) add pred_<name> to the same files (tools/b3_groundlink.py).

  uv run --no-project --python 3.11 --with numpy --with scipy --with mujoco==4.0.1 --with mink --with "qpsolvers[daqp]"
     python -I tools/b3_physics.py [--clips ...] [--workers N]
"""
from __future__ import annotations

import argparse, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import retarget as R  # noqa: E402
import validate_human as V  # noqa: E402

P3 = os.path.dirname(HERE)
OUT = os.path.join(P3, "Results_IJRR", "b3", "clips")
G = 9.81


def measured_per_foot(task, clip, ct, hd, fps, H):
    """plate-refined contacts and the vertical force of every single-foot loaded plate run (N, nan elsewhere)"""
    T = len(ct)
    ct2, _, info = R.plate_contacts(P3, task, clip, ct, hd, fps, H)
    k = info.get("align")
    meas = np.full((T, 2), np.nan)
    owned = np.zeros((T, 2), bool)
    if k is None:
        return ct2, meas, owned, info
    q = R.qc_row(P3, clip)
    obstacle = tuple((q.get("obstacle_plates") or "").split())
    PL = R.merged_plates(P3, task, clip)
    shared = np.zeros(T, bool)
    for run in info.get("loaded_runs", []):
        pid, feet, a, b = run["plate"], run["feet"], run["a"], run["b"]
        if str(pid) in obstacle or pid not in PL:
            continue
        f = PL[pid]["fz"]
        have = np.isfinite(f)
        g = np.nan_to_num(f)
        if (g > R.PLATE_ON).sum() > 0.6 * have.sum():          # obstacle resting on the plate
            g = g - float(np.median(g[have]))
        if len(feet) != 1:
            shared[a:b + 1] = True
            continue
        idx = np.arange(a, b + 1) - k
        ok = (idx >= 0) & (idx < len(f))
        fr = np.arange(a, b + 1)[ok]
        v = np.where(have[idx[ok]], g[idx[ok]], np.nan)
        kk = feet[0]
        prev = meas[fr, kk]
        meas[fr, kk] = np.where(np.isfinite(prev), np.nan, v)  # two plates under one foot: not evaluable
        owned[fr, kk] = np.isfinite(v)
    # evaluable: every foot in contact is owned; a foot not in contact carries 0
    ev = ~shared & ct2.any(1) & np.all(~ct2 | owned, axis=1)
    out = np.where(ct2, meas, 0.0)
    out[~ev] = np.nan
    return ct2, out, owned, info


def physics_split(total, ct, com, H, fps):
    """total vertical force (T,) -> per foot (T,2) from the kinematic contacts only"""
    T = len(total)
    pred = np.zeros((T, 2))
    feet_xy = [0.5 * (H["lank"][:, :2] + H["ltoe"][:, :2]), 0.5 * (H["rank"][:, :2] + H["rtoe"][:, :2])]
    one = ct.sum(1) == 1
    for kk in range(2):
        pred[one & ct[:, kk], kk] = total[one & ct[:, kk]]
    two = ct.all(1)
    starts = [np.r_[ct[0, kk], ct[1:, kk] & ~ct[:-1, kk]] for kk in range(2)]
    on_t = [np.maximum.accumulate(np.where(starts[kk], np.arange(T), 0)) for kk in range(2)]  # last onset per foot
    for a, b in R.runs(two):
        tl, tr = on_t[0][a], on_t[1][a]
        if abs(tl - tr) <= 2 or a == 0:                         # simultaneous landing / start: inverse distance
            for t in range(a, b + 1):
                d = np.array([np.linalg.norm(com[t, :2] - feet_xy[kk][t]) for kk in range(2)]) + 1e-3
                w = (1.0 / d) / (1.0 / d).sum()
                pred[t] = total[t] * w
            continue
        trail = 0 if tl < tr else 1                            # the foot that was already down
        Tds = 0.5 * (b - a + 1) / fps
        f0 = total[a - 1] if a > 0 else total[a]
        tt = (np.arange(a, b + 1) - a) / fps
        ft = np.minimum(f0 * np.exp(-(tt / Tds) ** 3), total[a:b + 1])
        pred[a:b + 1, trail] = ft
        pred[a:b + 1, 1 - trail] = total[a:b + 1] - ft
    return np.maximum(pred, 0.0)


def analyse(clip):
    task, sub = clip.rsplit("_", 2)[0], clip.rsplit("_", 1)[1]
    bvh = os.path.join(P3, "Human metrics", "Data", task, "BVH", clip + ".bvh")
    H, FP, dt = R.human_keys(bvh)
    fps = 1.0 / dt
    T = len(H["hips"])
    mass, _ = R.human_mass(P3, clip)
    st, sup = R.human_stances(H, FP, dt)
    ct = R.human_contacts(H, FP, dt, st, sup)
    hd = R.human_hands(H, FP, dt, task)
    ct2, meas, owned, info = measured_per_foot(task, clip, ct, hd, fps, H)
    g, _ = V.skeleton(bvh)
    com = V.lowpass(V.com_traj(g, 0), fps)
    acc = np.gradient(np.gradient(com, dt, axis=0), dt, axis=0)
    total = np.maximum(mass * (acc[:, 2] + G), 0.0)
    total[~ct.any(1)] = 0.0                                     # flight (kinematic): no foot force
    pred = physics_split(total, ct, com, H, fps)
    # phases on the evaluable frames
    ev = np.isfinite(meas).all(1)
    phase = np.full(T, -1, int)
    nfeet = ct2.sum(1)
    phase[ev & (nfeet == 1)] = 0
    phase[ev & (nfeet == 2)] = 1
    air = ~ct2.any(1) & ~hd.any(1)
    for a, b in R.runs(ct2.any(1)):
        if a >= 12 and air[a - 12:a].all():                     # >= 0.1 s airborne before
            w = slice(a, min(a + 12, b + 1))
            phase[w] = np.where(ev[w], 2, phase[w])
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, clip + ".npz"), meas=meas, hands=hd.any(1), phase=phase, pred_phys=pred,
                        ct_kin=ct, ct_plate=ct2, mass=mass, fps=fps, align=-999 if info.get("align") is None else info["align"])
    return dict(clip=clip, task=task, eval_frames=int(ev.sum()), hand_eval_frames=int((ev & hd.any(1)).sum()))


def _work(c):
    try:
        return analyse(c)
    except Exception as ex:  # noqa: BLE001
        import traceback
        return dict(clip=c, error=repr(ex), tb=traceback.format_exc()[-800:])


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    data = os.path.join(P3, "Human metrics", "Data")
    clips = a.clips or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(data, "*", "BVH", "*.bvh")))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(_work, clips, chunksize=2))
    err = [r for r in res if "error" in r]
    json.dump(res, open(os.path.join(os.path.dirname(OUT), "physics_run.json"), "w"), indent=1)
    print(len(res) - len(err), "ok,", len(err), "errors")
    for r in err[:5]:
        print(r["clip"], r["error"], r["tb"])


if __name__ == "__main__":
    main()
