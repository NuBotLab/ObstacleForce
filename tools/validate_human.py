"""V1: human-side technical validation of the ObstacleForce dataset (motion capture + force plates).

No raw markers are available, so everything is computed from the solved BVH skeleton and the force plates.
  1  plate zero offset and noise   (1000 Hz file, unloaded windows, per plate)
  2  quiet-standing body weight     (QC standing_N, per subject)
  3  synchronisation                (1000 Hz force onset / offset vs kinematic touchdown / lift-off, ms)
  4  CoP under the foot             (horizontal distance of the measured CoP to the heel-toe axis of the assigned foot)
  5  whole-body dynamics            (a) flight: parabola fit of the COM, a_z vs -g
                                    (b) Newton: m (a_com + g) vs measured GRF where every supporting foot is on a plate
                                    (c) impulse-momentum over the same windows: delta v from the GRF vs from the COM
  6  descriptive statistics         (peak GRF, loading rate, flight time, plate coverage)
COM: de Leva (1996) segment parameters on the BVH joints (male table; female table as a sensitivity check).
Readers, contacts, foot <-> plate assignment and the BVH <-> plate alignment (QC align_k) come from retarget.py.

  uv run --no-project --python 3.11 --with numpy --with scipy --with mujoco --with mink --with "qpsolvers[daqp]"
     python -I tools/validate_human.py [--clips ...] [--workers N]
Output: Results_IJRR/human_validation/ (per-item CSVs + summary.md)
"""
from __future__ import annotations

import argparse, csv, glob, json, os, sys
import numpy as np
from scipy.signal import butter, filtfilt, medfilt

os.environ.setdefault("RT_STREAM_FIX", "1")   # 1000 Hz frame offset of shortened exports (see retarget.stream_offset)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import retarget as R  # noqa: E402
from bvh_fk import load as bvh_load, fk as bvh_fk  # noqa: E402

P3 = os.path.dirname(HERE)
OUT = os.path.join(P3, "Results_IJRR", "human_validation")
G = 9.81
ON_N = 20.0          # force onset threshold (N)
FC = 10.0            # low-pass cut-off (Hz) applied to the COM and, for the Newton check, to the force

# de Leva (1996), Table 4: (mass fraction, COM position from the proximal endpoint), male / female
DELEVA = {
    "head":  ((0.0694, 0.5976), (0.0668, 0.5894)),   # vertex -> cervicale
    "trunk": ((0.4346, 0.4486), (0.4257, 0.4151)),   # cervicale -> mid-hip
    "uarm":  ((0.0271, 0.5772), (0.0255, 0.5754)),
    "farm":  ((0.0162, 0.4574), (0.0138, 0.4559)),
    "hand":  ((0.0061, 0.7900), (0.0056, 0.7474)),
    "thigh": ((0.1416, 0.4095), (0.1478, 0.3612)),
    "shank": ((0.0433, 0.4459), (0.0481, 0.4416)),
    "foot":  ((0.0137, 0.4415), (0.0129, 0.4014)),
}


def skeleton(bvh):
    """three skeleton exports exist (FZ hands / *End joints / End Sites); g(*candidates) takes the first present"""
    J, D, dt = bvh_load(bvh)
    names, X = bvh_fk(J, D)
    X = (X / 100.0)[:, :, [2, 0, 1]]
    return (lambda *c: X[:, R.pick(names, *c)]), dt


def com_traj(g, sex=0):
    segs = [("head", g("HeadEnd", "Head_end", "HeadEnd_end"), g("Neck")),
            ("trunk", g("Neck"), 0.5 * (g("LeftUpLeg") + g("RightUpLeg")))]
    for s, S in (("Left", "L"), ("Right", "R")):
        segs += [("uarm", g(s + "Arm"), g(s + "ForeArm")), ("farm", g(s + "ForeArm"), g(s + "Hand")),
                 ("hand", g(s + "Hand"), g("FZ" + s + "Middle1", S + "HandEnd", s + "Hand_end")),
                 ("thigh", g(s + "UpLeg"), g(s + "Leg")), ("shank", g(s + "Leg"), g(s + "Foot")),
                 ("foot", g(s + "Foot"), g(S + "ToeEnd", s + "ToeBase_end", s + "Toe_end", s + "ToeBase", s + "Toe"))]
    c, m = 0.0, 0.0
    for k, p, d in segs:
        mf, r = DELEVA[k][sex]
        c = c + mf * (p + r * (d - p))
        m += mf
    return c / m


def lowpass(x, fps, fc=FC):
    b, a = butter(4, fc / (0.5 * fps))
    return filtfilt(b, a, x, axis=0)


def read_raw(task, clip):
    """1000 Hz plate file -> {device: dict(mf (n,), fx, fy, fz)} (device frame order)"""
    trial = clip.rsplit("_", 1)[0]
    p = os.path.join(P3, "Human metrics", "Data", task, "CSV", trial + "_ForcePlate_CleanUp.csv")
    if not os.path.exists(p):
        return {}
    rows = R._read_rows(p)
    W = len(rows[0])
    A = []
    for r in rows[1:]:
        if len(r) < W - 1 or not r[0]:
            continue
        try:
            A.append([float(x) if x != "" else np.nan for x in r[:W - 1]])
        except ValueError:
            continue
    A = np.array(A)
    mf = A[:, 2] - R.stream_offset(P3, clip)
    out = {}
    for j in range(3, A.shape[1] - 8, 9):
        did = int(np.nanmedian(A[:, j]))
        out[did] = dict(mf=mf, fx=A[:, j + 1], fy=A[:, j + 2], fz=A[:, j + 3])
    return out


def frac_time(mf):
    """sample -> fractional mocap frame (samples spread evenly inside each mocap frame)"""
    mfi = mf.astype(int)
    t = mfi.astype(float).copy()
    i = 0
    n = len(mfi)
    while i < n:
        j = i
        while j < n and mfi[j] == mfi[i]:
            j += 1
        t[i:j] = mfi[i] + (np.arange(j - i) / (j - i))
        i = j
    return t


def rolling_max(x, w):
    from scipy.ndimage import maximum_filter1d
    return maximum_filter1d(x, size=w, mode="nearest")


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.sum((p - a) * ab, -1) / np.maximum(np.sum(ab * ab, -1), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def analyse(clip):
    task, sub = clip.rsplit("_", 2)[0], clip.rsplit("_", 1)[1]
    bvh = os.path.join(P3, "Human metrics", "Data", task, "BVH", clip + ".bvh")
    H, FP, dt = R.human_keys(bvh)
    fps = 1.0 / dt
    T = len(H["hips"])
    g, _ = skeleton(bvh)
    mass, msrc = R.human_mass(P3, clip)
    BW = mass * G
    st, sup = R.human_stances(H, FP, dt)
    floor = R.human_floor(FP)
    ct = R.human_contacts(H, FP, dt, st, sup)
    hd = R.human_hands(H, FP, dt, task)
    ct2, grf, info = R.plate_contacts(P3, task, clip, ct, hd, fps, H)
    k = info.get("align")
    q = R.qc_row(P3, clip)
    obstacle = tuple((q.get("obstacle_plates") or "").split())
    res = dict(clip=clip, task=task, subject=sub, mass=mass, mass_src=msrc, T=T, dur_s=T * dt, align_k=k,
               align_iou=q.get("align_iou"), standing_N=q.get("standing_N"), measured_frames=info["measured_frames"],
               vertical_from_1000hz_pct=info["vertical_from_1000hz_pct"], plate_runs=info["plate_runs"],
               assigned=info["assigned"], conflicts=len(info["conflicts"]), cop_overrides=len(info.get("cop_overrides", [])),
               cop_override_list=" | ".join(info.get("cop_overrides", [])))
    C = {sx: com_traj(g, sx) for sx in (0, 1)}
    Cf = {sx: lowpass(C[sx], fps) for sx in C}
    V = {sx: np.gradient(Cf[sx], dt, axis=0) for sx in C}
    A_ = {sx: np.gradient(V[sx], dt, axis=0) for sx in C}

    # ---- item 1: plate zero / noise (1000 Hz, unloaded windows) + per-device raw for items 3, 6
    raw = read_raw(task, clip)
    plates_idle = []
    for did, d in raw.items():
        fz = d["fz"]
        ok = np.isfinite(fz)
        if ok.sum() < 2000:
            continue
        z = np.nan_to_num(fz)
        static = np.median(z[ok]) > 100        # an obstacle stands on the plate
        idle = ok & (rolling_max(np.abs(z), 500) < 30.0)
        if static or idle.sum() < 1000:
            plates_idle.append(dict(clip=clip, task=task, plate=did, static_load=bool(static), n_idle=int(idle.sum())))
            continue
        row = dict(clip=clip, task=task, plate=did, static_load=False, n_idle=int(idle.sum()))
        for ax in ("fx", "fy", "fz"):
            v = d[ax][idle]
            row[ax + "_offset"] = float(np.nanmedian(v))
            row[ax + "_sd"] = float(np.nanstd(v))
        # drift: unloaded first vs last second of the trial
        n = len(z)
        if idle[:1000].all() and idle[-1000:].all():
            row["fz_drift"] = float(np.nanmean(fz[-1000:]) - np.nanmean(fz[:1000]))
        plates_idle.append(row)

    # plates on the BVH clock (vertical, baseline-corrected for static loads) -> any-load mask
    PL = R.merged_plates(P3, task, clip)
    anyload = np.zeros(T, bool)
    total = np.zeros(T)
    if k is not None:
        for pid, d in PL.items():
            if str(pid) in obstacle:
                continue
            f = d["fz"]
            have = np.isfinite(f)
            if have.sum() < 10:
                continue
            gz = np.nan_to_num(f)
            if (gz > R.PLATE_ON).sum() > 0.6 * have.sum():
                gz = gz - float(np.median(gz[have]))
            idx = np.arange(T) - k
            okk = (idx >= 0) & (idx < len(gz))
            v = np.zeros(T)
            v[okk] = gz[idx[okk]]
            anyload |= v > ON_N
            total += np.maximum(v, 0)

    # ---- item 3 + 6: onsets / offsets (1000 Hz) vs kinematic contact; loading rate
    sync, lr = [], []
    if k is not None and raw:
        tf = {did: frac_time(d["mf"]) + k for did, d in raw.items()}
        for run in info.get("loaded_runs", []):
            if len(run["feet"]) != 1:
                continue
            did, kk, a, b = run["plate"], run["feet"][0], run["a"], run["b"]
            if did not in raw or str(did) in obstacle:
                continue
            t = tf[did]
            fz = np.nan_to_num(raw[did]["fz"])
            fzm = medfilt(fz, 5)      # isolated single-sample spikes (QC) removed for peaks and rates
            if np.median(fz) > 100:
                continue
            # onset: first sample > ON_N after >= 50 ms unloaded, searched around the run start
            w = np.where((t >= a - 15) & (t <= a + 5))[0]
            on = None
            for i in w:
                if fz[i] > ON_N and i >= 50 and (fz[i - 50:i] < ON_N).all():
                    on = i
                    break
            w2 = np.where((t >= b - 5) & (t <= b + 15))[0]
            off = None
            for i in w2[::-1]:
                if fz[i] > ON_N and i + 50 < len(fz) and (fz[i + 1:i + 51] < ON_N).all():
                    off = i
                    break
            kin = R.runs(ct[:, kk])
            ev = dict(clip=clip, task=task, plate=did, foot="LR"[kk])
            if on is not None and kin:
                c0 = min(kin, key=lambda r: abs(r[0] - t[on]))[0]
                if abs(c0 - t[on]) <= 15:
                    ev["on_ms"] = (t[on] - c0) * dt * 1000.0
                seg = fzm[on:on + 100]
                if len(seg) > 12:
                    rate = (seg[10:] - seg[:-10]) / 0.010      # N/s over 10 ms
                    ev["lr_bw_s"] = float(rate.max() / BW)
            if off is not None and kin:
                c1 = min(kin, key=lambda r: abs(r[1] + 1 - t[off]))[1] + 1
                if abs(c1 - t[off]) <= 15:
                    ev["off_ms"] = (t[off] - c1) * dt * 1000.0
            ev["peak_bw"] = float(fzm[(t >= a) & (t <= b)].max() / BW) if ((t >= a) & (t <= b)).any() else np.nan
            sync.append(ev)

    # ---- item 4: CoP under the assigned foot (joint csv CoP, single-foot runs, Fz > 0.2 BW)
    # Plates carrying an obstacle (static load): the person's CoP is recovered from the total and the obstacle's
    # (baseline) force and CoP:  cop_p = (cop_t F_t - cop_0 F_0) / (F_t - F_0).
    cop_d, cop_static, cop_runs = [], [], []
    if k is not None:
        for run in info.get("loaded_runs", []):
            if len(run["feet"]) != 1 or run["plate"] not in PL or str(run["plate"]) in obstacle:
                continue
            d = PL[run["plate"]]
            fz_raw = d["fz"]
            have = np.isfinite(fz_raw) & (d["src"] == 1) & np.isfinite(d["cop_lab"]).all(1)
            base_f, base_c = 0.0, np.zeros(3)
            static = have.sum() > 10 and (np.nan_to_num(fz_raw) > R.PLATE_ON).sum() > 0.6 * np.isfinite(fz_raw).sum()
            if static:
                f0 = float(np.median(fz_raw[have]))
                calm = have & (np.abs(fz_raw - f0) < 0.02 * max(f0, 1.0))
                if calm.sum() < 30:
                    continue
                base_f, base_c = f0, np.median(d["cop_lab"][calm], axis=0)
            kk = run["feet"][0]
            s = "LR"[kk]
            o = "LR"[1 - kk]
            d_as, d_ot, n_raised = [], [], 0
            for tt in range(run["a"], run["b"] + 1):
                i = tt - k
                if i < 0 or i >= len(fz_raw) or not have[i]:
                    continue
                fp = fz_raw[i] - base_f
                if not (fp > 0.2 * BW):
                    continue
                cop = (d["cop_lab"][i] * fz_raw[i] - base_c * base_f) / fp
                cop = cop[[2, 0, 1]]
                dist = {}
                for f_ in (s, o):
                    ank = H["lank" if f_ == "L" else "rank"][tt]
                    toe = FP[f_][tt, -1]
                    u = toe[:2] - ank[:2]
                    u = u / max(np.linalg.norm(u), 1e-6)
                    dist[f_] = float(seg_dist(cop[:2], ank[:2] - 0.07 * u, toe[:2]))
                # a foot standing ON an obstacle that rests on the plate: the plate CoP is shifted by
                # height x horizontal / vertical force, so these frames are reported separately
                raised = FP[s][tt, :, 2].min() - floor > 0.08
                n_raised += raised
                # registration: distance to the nearer foot; assignment: assigned vs other foot
                (cop_static if raised else cop_d).append(min(dist.values()))
                d_as.append(dist[s]); d_ot.append(dist[o])
            if len(d_as) >= 5:
                ma, mo = float(np.median(d_as)), float(np.median(d_ot))
                cls = ("consistent" if ma <= 0.08 else "swapped" if (mo <= 0.08 and ma > 0.15) else
                       "neither" if min(ma, mo) > 0.08 else "ambiguous")
                cop_runs.append(dict(clip=clip, task=task, plate=run["plate"], foot=s, a=run["a"], b=run["b"],
                                     n=len(d_as), raised_pct=100.0 * n_raised / len(d_as), d_assigned=ma, d_other=mo,
                                     cls=cls))
    for nm, arr in (("cop", cop_d), ("cop_raised", cop_static)):
        arr = np.array(arr)
        res.update({f"{nm}_n": len(arr), f"{nm}_med_m": float(np.median(arr)) if len(arr) else np.nan,
                    f"{nm}_p95_m": float(np.percentile(arr, 95)) if len(arr) else np.nan,
                    f"{nm}_in_pct": float(100 * (arr < 0.06).mean()) if len(arr) else np.nan})

    # ---- item 5a: flight phases (no kinematic foot contact, no hand support, no plate load)
    flight = ~ct.any(1) & ~hd.any(1) & ~anyload
    flights = []
    fits = []          # (a, b, poly z) of every usable flight, for the impulse check
    for a, b in R.runs(flight):
        if b - a + 1 < 10:
            continue
        idx = np.arange(a + 1, b)
        tt = idx * dt
        cz = np.polyfit(tt, C[0][idx, 2], 2)
        cx = np.polyfit(tt, C[0][idx, 0], 2)
        cy = np.polyfit(tt, C[0][idx, 1], 2)
        fits.append((a, b, cz))
        flights.append(dict(clip=clip, task=task, dur_s=(b - a + 1) * dt, az=2 * cz[0], ax=2 * cx[0], ay=2 * cy[0]))
    res["flight_s"] = float(sum(f["dur_s"] for f in flights))

    # ---- item 5b: Newton where every supporting foot is on a plate.  The total vertical force is known there and
    # in flight (0), so the force is low-passed over measured + flight stretches (no filter edge at a touchdown).
    meas = np.isfinite(grf[:, 2])
    known = meas | flight
    fz_all = np.where(meas, grf[:, 2], 0.0)
    errs = {0: [], 1: []}
    herr = []
    for a, b in R.runs(known):
        if b - a + 1 < 24 or not meas[a:b + 1].any():
            continue
        fzf = lowpass(fz_all[a:b + 1], fps)
        m_ = meas[a:b + 1].copy()
        m_[:3] = False
        m_[-3:] = False            # ignore the filter edges themselves
        for sx in (0, 1):
            pred = mass * (A_[sx][a:b + 1, 2] + G)
            errs[sx] += list(((pred - fzf) / BW)[m_])
        fh = np.where(meas[a:b + 1, None], grf[a:b + 1, :2], 0.0)
        if np.isfinite(fh).all():
            fhf = lowpass(fh, fps)
            herr += list((np.linalg.norm(mass * A_[0][a:b + 1, :2] - fhf, axis=1) / BW)[m_])

    # ---- item 5c: impulse-momentum over every support phase between two flights that is fully measured:
    # delta v_z from the two flight parabolas (end of the first, start of the second) vs the GRF impulse.
    imp = []
    for (a0, b0, p0), (a1, b1, p1) in zip(fits[:-1], fits[1:]):
        s, e = b0, a1                    # last flight frame .. first flight frame of the next flight
        if not meas[s + 1:e].all() or e - s < 6:
            continue
        t0, t1 = s * dt, e * dt
        v0 = 2 * p0[0] * t0 + p0[1]
        v1 = 2 * p1[0] * t1 + p1[1]
        f = np.where(meas[s:e + 1], grf[s:e + 1, 2], 0.0)
        dv_f = float(np.trapezoid(f - BW, dx=dt) / mass)
        imp.append(dict(clip=clip, task=task, stance_s=(e - s) * dt, dv_force=dv_f, dv_kin=float(v1 - v0),
                        err=dv_f - float(v1 - v0)))
    for sx, nm in ((0, "m"), (1, "f")):
        e = np.array(errs[sx])
        res[f"newton_n_{nm}"] = len(e)
        res[f"newton_rmse_bw_{nm}"] = float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan
        res[f"newton_bias_bw_{nm}"] = float(np.mean(e)) if len(e) else np.nan
    res["newton_h_rmse_bw"] = float(np.sqrt(np.mean(np.array(herr) ** 2))) if herr else np.nan
    res["newton_err_bw_m"] = errs[0]

    # ---- item 6: coverage, peaks
    contact = ct2.any(1) | hd.any(1)
    res["contact_frames"] = int(contact.sum())
    res["measured_pct_of_contact"] = float(100 * meas.sum() / max(contact.sum(), 1))
    res["plate_loaded_pct"] = float(100 * anyload.mean())
    res["peak_total_bw"] = float(total.max() / BW) if total.any() else np.nan

    # ---- item 2b: quiet standing with every supporting foot on a plate (>= 0.5 s, COM speed < 0.05 m/s)
    quiet = meas & (np.linalg.norm(V[0], axis=1) < 0.05)
    qs = [float(np.mean(grf[a:b + 1, 2])) for a, b in R.runs(quiet) if b - a + 1 >= 60]
    res["quiet_n"] = len(qs)
    res["quiet_weight_N"] = float(np.median(qs)) if qs else np.nan

    # ---- item 1b: the two plate streams (120 Hz mocap export vs 1000 Hz plate file, averaged per mocap frame)
    streams = []
    J, fr = R.read_joint_plates(P3, task, clip)
    Cp = R.read_plates(P3, task, clip)
    for pid in sorted(set(J) & set(Cp)):
        fy = J[pid]["F"][:, 1]
        c = Cp[pid]
        okj = np.isfinite(fy) & (fr < len(c))
        if okj.sum() < 50 or np.nanmax(fy[okj]) - np.nanmin(fy[okj]) < 1.0:
            continue
        a_, b_ = fy[okj], c[fr[okj]]
        ok2 = np.isfinite(b_) & (np.maximum(np.abs(a_), np.abs(b_)) > 100)
        if ok2.sum() < 30:
            continue
        a_, b_ = a_[ok2], b_[ok2]
        streams.append(dict(clip=clip, task=task, plate=pid, n=int(ok2.sum()), gain=float(np.sum(a_ * b_) / np.sum(b_ * b_)),
                            rms_N=float(np.sqrt(np.mean((a_ - b_) ** 2))), rms_bw=float(np.sqrt(np.mean((a_ - b_) ** 2)) / BW),
                            r=float(np.corrcoef(a_, b_)[0, 1])))
    return dict(trial=res, plates=plates_idle, sync=sync, flights=flights, impulse=imp, streams=streams, cop_runs=cop_runs)


def _work(clip):
    try:
        return analyse(clip)
    except Exception as e:  # noqa: BLE001
        import traceback
        return dict(error=clip, msg=f"{e!r}", tb=traceback.format_exc())


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    clips = a.clips or sorted(os.path.basename(p)[:-4] for p in
                              glob.glob(os.path.join(P3, "Retargeted_Release2", "G1", "Dynamic", "*", "*.npz")))
    os.makedirs(OUT, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(_work, clips, chunksize=2)):
            out.append(r)
            if "error" in r:
                print("ERROR", r["error"], r["msg"], flush=True)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(clips)}", flush=True)
    good = [r for r in out if "error" not in r]
    errs = [r for r in out if "error" in r]
    newton = []
    for r in good:
        t = r["trial"]
        newton.append(dict(task=t["task"], errs=t.pop("newton_err_bw_m")))
    write_csv(os.path.join(OUT, "trials.csv"), [r["trial"] for r in good])
    write_csv(os.path.join(OUT, "plates_idle.csv"), [p for r in good for p in r["plates"]])
    write_csv(os.path.join(OUT, "sync_events.csv"), [p for r in good for p in r["sync"]])
    write_csv(os.path.join(OUT, "flights.csv"), [p for r in good for p in r["flights"]])
    write_csv(os.path.join(OUT, "impulse.csv"), [p for r in good for p in r["impulse"]])
    write_csv(os.path.join(OUT, "streams.csv"), [p for r in good for p in r["streams"]])
    write_csv(os.path.join(OUT, "cop_runs.csv"), [p for r in good for p in r["cop_runs"]])
    np.savez_compressed(os.path.join(OUT, "newton_errors.npz"),
                        **{tk: np.array([e for n in newton if n["task"] == tk for e in n["errs"]]) for tk in
                           sorted({n["task"] for n in newton})})
    if errs:
        json.dump(errs, open(os.path.join(OUT, "errors.json"), "w"), indent=1)
    print(f"done: {len(good)} ok, {len(errs)} errors -> {OUT}")


if __name__ == "__main__":
    main()
