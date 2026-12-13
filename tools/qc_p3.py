"""Per-trial QC of ObstacleForce.  Output: QC/qc_trials.csv
  uv run --no-project --python 3.11 --with numpy python -I tools/qc_p3.py <workspace root>
"""
import csv, glob, io, os, re, sys, zipfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh_fk import load, fk

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
ONLY = sys.argv[2] if len(sys.argv) > 2 else None
TASKS = sorted(d for d in os.listdir(os.path.join(ROOT, "Human metrics", "Data")) if os.path.isdir(os.path.join(ROOT, "Human metrics", "Data", d)))
FOOT = {"L": ["LeftFoot", "LeftToeBase", "LToeEnd", "LeftToe_End", "LeftFootEnd"],
        "R": ["RightFoot", "RightToeBase", "RToeEnd", "RightToe_End", "RightFootEnd"]}
HANDS = ["LeftHand", "RightHand", "LHandEnd", "RHandEnd"]
JN = ["L_hip_p", "L_hip_r", "L_hip_y", "L_knee", "L_ank_p", "L_ank_r", "R_hip_p", "R_hip_r", "R_hip_y", "R_knee", "R_ank_p", "R_ank_r", "waist_y", "waist_r", "waist_p", "L_sh_p", "L_sh_r", "L_sh_y", "L_elbow", "L_wr_r", "L_wr_p", "L_wr_y", "R_sh_p", "R_sh_r", "R_sh_y", "R_elbow", "R_wr_r", "R_wr_p", "R_wr_y"]


def fnum(s):
    try:
        return float(s)
    except ValueError:
        return np.nan


def read_table(p, label_first=None):
    rows = list(csv.reader(open(p, encoding="utf-8", errors="replace")))
    return rows


def to_array(data, W):
    A = np.full((len(data), W), np.nan)
    for i, r in enumerate(data):
        for j, v in enumerate(r[:W]):
            if v != "":
                A[i, j] = fnum(v)
    return A


def read_joint_csv(p):
    rows = read_table(p)
    meta = rows[0]
    fc = int(meta[meta.index("FrameCount") + 1])
    li = next(i for i, r in enumerate(rows[:15]) if r and r[0] == "Frame")
    types, names, cat, lab = rows[li - 4], rows[li - 3], rows[li - 1], rows[li]
    data = [r for r in rows[li + 1:] if r and r[0] != ""]
    shift = 0
    if data and len(data[0]) >= 4 and data[0][0] == data[0][2] and data[0][1] == data[0][3]:
        # ThreeStepPoleRun / FiveStepPoleRun exports repeat "Frame, Time" at the start of every data row: all data
        # columns sit 2 to the right of the header (the plate columns looked constant when read by the header)
        shift = 2
        data = [r[2:] for r in data]
    W = len(lab)
    widths = np.array([len(r) for r in data])
    A = to_array(data, W)
    full = int(widths.max()) if len(widths) else W
    rb = {}
    for j in range(min(W, len(types), len(cat), len(names))):
        if types[j] == "Rigid Body" and cat[j] == "Position":
            rb.setdefault(names[j], {})[lab[j]] = A[:, j] / 1000.0
    plates = {}
    short = widths < full  # rows exported without (part of) the plate block = dropped plate frames
    for j in range(min(W, len(names))):
        if names[j].startswith("ForcePlate") and lab[j] in ("Fy", "CopX", "CopY", "CopZ"):
            v = A[:, j].copy(); v[short] = np.nan
            plates.setdefault(names[j], {})[lab[j]] = v
    return dict(framecount=fc, frame=A[:, 0], widths=widths, rb=rb, plates=plates, rows=len(data), col_shift=shift,
                plate_rows_dropped=int(short.sum()))


def read_force_csv(p):
    rows = read_table(p)
    hdr, data = rows[0], rows[1:]
    W = len(hdr)
    widths = np.array([len(r) for r in data])
    A = to_array(data, W)
    dev = {}
    for j in range(3, W - 3, 9):
        ids = A[:, j]
        did = int(np.nanmedian(ids)) if np.isfinite(ids).any() else j
        dev[did] = A[:, j + 3]  # plate-local Fz = vertical
    return dict(dfid=A[:, 0], mfid=A[:, 2], widths=widths, W=W, dev=dev)


def qc_trial(task, bvh):
    clip = os.path.basename(bvh)[:-4]
    m = re.match(r"(.+)_(\d{3})_([ABC])$", clip)
    trial = f"{m[1]}_{m[2]}"
    R = dict(task=task, clip=clip, subject=m[3])
    issues = []
    tab = os.path.join(ROOT, "Supplement", task + ".csv")
    if os.path.exists(tab):
        ids = [ln.split(",", 1)[0] for ln in open(tab, "rb").read().decode("gbk").splitlines()]
        R["in_event_table"] = trial in ids
        if trial not in ids:
            issues.append("no row in Supplement event table")
    jz = bvh[:-4] + "_jpos.zip"
    jc = os.path.join(ROOT, "Human metrics", "Data", task, "CSV", trial + ".csv")
    fcsv = os.path.join(ROOT, "Human metrics", "Data", task, "CSV", trial + "_ForcePlate_CleanUp.csv")
    for k, p in (("jpos", jz), ("csv", jc), ("force", fcsv)):
        if not os.path.exists(p):
            issues.append(f"missing {k}")
    # ---------- BVH ----------
    J, D, dt = load(bvh)
    names, X = fk(J, D)
    X = X / 100.0
    nB = len(X)
    R.update(bvh_frames=nB, bvh_dur_s=round(nB * dt, 2), bvh_joints=len(names))
    g = lambda n: X[:, names.index(n)]
    if not np.isfinite(X).all():
        issues.append("BVH NaN")
    H = g("Hips")
    feet = {s: np.stack([g(n) for n in FOOT[s] if n in names], 1) for s in "LR"}
    low = np.minimum(feet["L"][:, :, 1].min(1), feet["R"][:, :, 1].min(1))
    high = np.maximum(feet["L"][:, :, 1].max(1), feet["R"][:, :, 1].max(1))
    hands = np.stack([g(n) for n in HANDS if n in names], 1)
    step = np.linalg.norm(np.diff(X, axis=0), axis=2).max(1)
    R["max_joint_step_m"] = round(float(step.max()), 3)
    nbig = int((step > 0.25).sum())
    if nbig:
        fb = np.where(step > 0.25)[0]
        where = "/".join(sorted({("start" if f < 0.15 * nB else "end" if f > 0.85 * nB else "mid") for f in fb}))
        R["jump_frames"] = " ".join(f"{fj}:{step[fj]:.2f}" for fj in fb[:12])
        issues.append(f"BVH jump x{nbig} (max {step.max():.2f} m/frame, {where})")
    hold = np.all(np.abs(np.diff(X, axis=0)) < 1e-6, axis=(1, 2))
    lead = 0
    while lead < len(hold) and hold[lead]:
        lead += 1
    tail = 0
    while tail < len(hold) and hold[-1 - tail]:
        tail += 1
    R["lead_frozen"] = lead + 1 if lead else 0   # frames identical to frame 0
    R["tail_frozen"] = tail + 1 if tail else 0
    if R["lead_frozen"] > 2:
        issues.append(f"first {R['lead_frozen']} frames frozen (padding)")
    if R["tail_frozen"] > 2:
        issues.append(f"last {R['tail_frozen']} frames frozen")
    hold[:lead] = False
    if tail:
        hold[-tail:] = False
    hs = np.linalg.norm(np.diff(H[:, [0, 2]], axis=0), axis=1) / dt
    moving = np.convolve(hs, np.ones(25) / 25, "same") > 0.5
    hm = hold & moving
    R["held_frames_moving"] = int(hm.sum())
    R["held_pct_moving"] = round(100 * float(hm.sum() / max(moving.sum(), 1)), 1)
    run, mx, runm, mxm = 0, 0, 0, 0
    for h, mv in zip(hold, moving):
        run = run + 1 if h else 0
        mx = max(mx, run)
        runm = runm + 1 if (h and mv) else 0
        mxm = max(mxm, runm)
    R["max_hold_run"] = mx
    R["max_hold_run_moving"] = mxm
    # long frozen runs (>= 13 frames) entered at speed or left with a jump = motion lost in the capture
    lost, lost_at, i = 0, -1, 0
    while i < len(hold):
        if hold[i]:
            j = i
            while j < len(hold) and hold[j]:
                j += 1
            n = j - i + 1
            if n >= 16 and i > 60 and j < len(H) - 1:  # runs in the first 0.5 s = frozen lead-in, not lost motion
                vin = np.linalg.norm(H[i] - H[max(i - 6, 0)]) / (6 * dt)
                jump = np.linalg.norm(H[j + 1] - H[j]) if j + 1 < len(H) else 0.0
                if (vin > 0.3 or jump > 0.05) and n > lost:
                    lost, lost_at = n, i
            i = j
        else:
            i += 1
    R["lost_motion_frames"] = lost
    R["lost_motion_at"] = lost_at
    if lost:
        issues.append(f"motion lost: {lost} frozen frames while moving")
    if R["held_frames_moving"] > 3:
        issues.append(f"held frames {R['held_pct_moving']}% of moving frames (longest {mx})")
    R["foot_min_m"] = round(float(low.min()), 3)
    if low.min() < -0.05:
        fl = np.where(low < -0.05)[0]
        issues.append(f"foot below floor {low.min():.2f} m (frames {fl[0]}-{fl[-1]}, {len(fl)} frames)")
    # elevated phases (both feet above 1.0 m for > 0.3 s)
    el = low > 1.0
    segs, i = [], 0
    while i < nB:
        if el[i]:
            j = i
            while j < nB and el[j]:
                j += 1
            if (j - i) * dt > 0.3:
                segs.append((i, j))
            i = j
        else:
            i += 1
    R["elev_phases"] = len(segs)
    n05 = int(0.5 / dt)
    s0 = R["lead_frozen"] if R["lead_frozen"] > 2 else 0
    # a big teleport shortly after the frozen lead-in marks a wrong start segment
    early = [int(fj) for fj in np.where(step > 1.0)[0] if fj <= s0 + 40]
    if early:
        s0 = max(s0, max(early) + 1)
    R["start_skip"] = s0
    span = np.linalg.norm(hands[:, 0] - hands[:, 1], axis=1)
    R["tpose_start"] = bool(span[s0:s0 + n05].max() > 1.2)
    R["tpose_end"] = bool(span[-n05:].max() > 1.2)
    R["start_speed"] = round(float(hs[s0:s0 + n05].mean()), 2)
    R["end_speed"] = round(float(hs[-n05:].mean()), 2)
    R["end_low_foot"] = round(float(low[-n05:].mean()), 2)
    R["end_hip_y"] = round(float(H[-n05:, 1].mean()), 2)
    d = H[-n05:].mean(0) - H[s0:s0 + n05].mean(0)
    ax = 0 if abs(d[0]) > abs(d[2]) else 2
    R["prog_axis"] = "XZ"[ax // 2]
    R["net_prog_m"] = round(float(d[ax]), 2)
    R["path_len_m"] = round(float(np.linalg.norm(np.diff(H[:, [0, 2]], axis=0), axis=1).sum()), 1)
    R["low_foot_max_m"] = round(float(np.convolve(low, np.ones(12) / 12, "valid").max()), 2)
    R["high_foot_max_m"] = round(float(high.max()), 2)
    R["hand_max_m"] = round(float(hands[:, :, 1].max()), 2)
    R["elev_time_s"] = round(float((low > 0.5).sum() * dt), 2)
    R["hip_min_m"] = round(float(H[:, 1].min()), 2)
    R["origin_frames"] = int((np.linalg.norm(H, axis=1) < 1e-3).sum())
    if R["origin_frames"]:
        issues.append(f"hips at origin for {R['origin_frames']} frames")
    # ---------- jpos ----------
    if os.path.exists(jz):
        try:
            with zipfile.ZipFile(jz) as z:
                npn = [n for n in z.namelist() if n.endswith(".npz")][0]
                arr = np.load(io.BytesIO(z.read(npn)))["data"]
            R["jpos_frames"] = arr.shape[0]
            if arr.shape[0] != nB:
                issues.append(f"jpos frames {arr.shape[0]} != bvh {nB}")
            if not np.isfinite(arr).all():
                issues.append("jpos NaN")
            R["robot_root_z_min"] = round(float(arr[:, 2].min()), 2)
            dj = np.abs(np.diff(arr[:, 7:], axis=0)); jj = float(dj.max())
            R["jpos_jump_joint"] = JN[int(np.unravel_index(dj.argmax(), dj.shape)[1])] if jj > 0.5 else ""
            R["jpos_jump_frame"] = int(np.unravel_index(dj.argmax(), dj.shape)[0]) if jj > 0.5 else ""
            R["jpos_max_joint_step_rad"] = round(jj, 2)
            if jj > 0.5:
                issues.append(f"jpos joint jump {jj:.2f} rad/frame ({R['jpos_jump_joint']} @ {R['jpos_jump_frame']})")
        except Exception as e:
            issues.append(f"jpos unreadable ({e.__class__.__name__})")
    # ---------- CSVs ----------
    if os.path.exists(jc) and os.path.exists(fcsv):
        C = read_joint_csv(jc)
        F = read_force_csv(fcsv)
        R.update(csv_framecount=C["framecount"], csv_rows=C["rows"])
        R["bvh_crop_frames"] = C["framecount"] - nB
        pad = R["lead_frozen"] if R["lead_frozen"] > 2 else 0
        R["content_short_frames"] = C["framecount"] - (nB - pad)
        if R["content_short_frames"] > 30:
            issues.append(f"BVH cropped: {R['content_short_frames']} take frames missing")
        elif R["content_short_frames"] < -2:
            issues.append(f"BVH has {-R['content_short_frames']} frames more than the take")
        full_w = C["widths"].max()
        R["csv_rows_no_force_pct"] = round(100 * float((C["widths"] < full_w).mean()), 1)
        rbinfo = []
        for nm, xyz in C["rb"].items():
            P = np.stack([xyz.get("X"), xyz.get("Y"), xyz.get("Z")], 1)
            ok = np.isfinite(P).all(1)
            if ok.sum() == 0:
                rbinfo.append(f"{nm}:none")
                issues.append(f"rigid body {nm} never tracked")
                continue
            mv = np.linalg.norm(P[ok] - np.median(P[ok], 0), axis=1)
            c = np.median(P[ok], 0)
            rbinfo.append(f"{nm}:{100 * ok.mean():.0f}%:({c[0]:.2f},{c[1]:.2f},{c[2]:.2f}):p95move{np.percentile(mv, 95) * 100:.0f}cm")
            if ok.mean() < 0.5:
                issues.append(f"rigid body {nm} tracked {100 * ok.mean():.0f}%")
        R["rigid_bodies"] = " ".join(rbinfo)
        dd = np.diff(F["dfid"])
        R["force_rows"] = len(F["dfid"])
        R["force_dfid_gaps"] = int((dd != 1).sum())
        R["force_bad_width_rows"] = int((F["widths"] != F["W"]).sum())
        m0, m1 = np.nanmin(F["mfid"]), np.nanmax(F["mfid"])
        R["force_mocap_first"], R["force_mocap_last"] = int(m0), int(m1)
        R["force_rows_ratio"] = round(len(F["dfid"]) / ((m1 - m0 + 1) * 1000 / 120), 3)
        if R["force_dfid_gaps"]:
            issues.append(f"force DeviceFrameID gaps {R['force_dfid_gaps']}")
        if abs(R["force_rows_ratio"] - 1) > 0.02:
            issues.append(f"force rows/expected {R['force_rows_ratio']}")
        if R["force_bad_width_rows"]:
            issues.append(f"force rows with wrong width {R['force_bad_width_rows']}")
        peaks, loaded, offs, spikes, total = {}, [], [], [], None
        for did, fz in F["dev"].items():
            fz = np.nan_to_num(fz)
            big = np.abs(fz) > 100
            sgn = np.sign(np.median(fz[big])) if big.any() else 1.0
            v = sgn * fz
            total = v if total is None else total + v
            pk = float(v.max())
            peaks[did] = pk
            if pk > 300:
                loaded.append(did)
            idle = np.abs(fz[np.abs(fz) < 100])
            if idle.size and np.median(idle) > 15:
                offs.append(f"{did}:{np.median(idle):.0f}N")
            # isolated single-sample outliers (an impact transient rises over several ms)
            if len(v) > 5:
                nbm = np.maximum(np.r_[v[0], v[:-1]], np.r_[v[1:], v[-1]])
                sp = (v > 500) & (v > 1.5 * np.maximum(nbm, 1))
                if sp.any():
                    spikes.append(f"{did}:x{int(sp.sum())} max {v[sp].max():.0f}N")
        R["plates_loaded"] = " ".join(map(str, sorted(loaded)))
        R["plate_peaks"] = " ".join(f"{d}:{peaks[d]:.0f}" for d in sorted(peaks))
        R["peak_plate"] = max(peaks, key=peaks.get) if peaks else ""
        R["peak_N"] = round(max(peaks.values())) if peaks else np.nan
        R["peak_total_N"] = round(float(total.max())) if total is not None else np.nan
        bw = np.nan
        if total is not None and len(total) > 600:
            k = 500
            cs = np.cumsum(np.r_[0, total]); cs2 = np.cumsum(np.r_[0, total ** 2])
            mu = (cs[k:] - cs[:-k]) / k
            sd = np.sqrt(np.maximum((cs2[k:] - cs2[:-k]) / k - mu ** 2, 0))
            ok = (mu > 400) & (sd < 0.03 * mu)
            if ok.any():
                bw = float(np.median(mu[ok]))
        R["standing_N"] = round(bw) if np.isfinite(bw) else np.nan
        if offs:
            issues.append("force offset " + " ".join(offs))
        if spikes:
            issues.append("force spike " + " ".join(spikes))
        if not loaded:
            issues.append("no plate loaded > 300 N")
        # skeleton-force alignment: joint-CSV world CoP + Fy vs BVH feet
        off = (R["force_mocap_first"] - 1) if C["rows"] < C["framecount"] - 2 else 0
        fr = np.nan_to_num(C["frame"]).astype(int)
        k_exp = off - 1
        Ls, Ns, Cs, static, invalid = [], [], [], [], []
        for pn, cols in C["plates"].items():
            fy, cx, cz = cols.get("Fy"), cols.get("CopX"), cols.get("CopZ")
            if fy is None or cx is None or cz is None:
                continue
            have = np.isfinite(fy)
            ld = have & (np.abs(np.nan_to_num(fy)) > 80)
            if ld.sum() < 10:
                continue
            if have.sum() and np.nanmax(fy[have]) - np.nanmin(fy[have]) < 1.0:
                invalid.append(pn[10:])  # constant column in the joint csv (no measurement)
                continue
            if ld.sum() > 0.6 * have.sum():  # obstacle (wall) standing on the plate: subtract its static load
                base = float(np.nanmedian(fy[have]))
                static.append(f"{pn[10:]}:{abs(base):.0f}N")
                ld = have & (np.abs(np.nan_to_num(fy) - base) > 80)
                if ld.sum() < 10 or ld.sum() > 0.6 * have.sum():
                    continue
            c = np.array([np.nanmedian(cx[ld]), np.nanmedian(cz[ld])]) / 1000.0
            near = np.zeros(nB, bool)
            for s in "LR":
                P = feet[s]
                dh = np.linalg.norm(P[:, :, [0, 2]] - c, axis=2).min(1)
                lowp = P[:, :, 1].min(1)
                vy = np.abs(np.gradient(lowp) / dt)
                near |= (dh < 0.35) & (lowp < 0.25) & (vy < 0.5)
            Ls.append((have, ld)); Ns.append(near); Cs.append((pn[10:], c))
        if invalid:
            R["invalid_plate_cols"] = " ".join(invalid)
            issues.append("joint csv plate columns constant (no data): " + " ".join(invalid))
        if static:
            R["static_plates"] = " ".join(static)
            issues.append("static load on plate (obstacle standing on it, subtracted) " + " ".join(static))

        def search(idx):
            ks = np.arange(-nB, nB)
            sc = np.zeros(len(ks))
            wsum = sum(Ls[i][1].sum() for i in idx)
            for i in idx:
                (have, ld), near = Ls[i], Ns[i]
                for ii, k in enumerate(ks):
                    b = fr + k
                    v = have & (b >= 0) & (b < nB)
                    if v.sum() < 20:
                        continue
                    nb_ = near[b[v]]; l_ = ld[v]
                    uni = (nb_ | l_).sum()
                    if uni:
                        sc[ii] += (nb_ & l_).sum() / uni * l_.sum()
            return ks, sc / max(wsum, 1)

        if Ls:
            idx = list(range(len(Ls)))
            ks, sc = search(idx)
            ib = int(sc.argmax())
            # plates loaded while no foot is anywhere near them carry force through the obstacle (hands / wall base)
            via = []
            for i in idx:
                have, ld = Ls[i]
                b = fr[ld] + ks[ib]
                okb = (b >= 0) & (b < nB)
                if okb.sum() < 5:
                    continue
                dmin = np.minimum(*[np.linalg.norm(feet[s][b[okb]][:, :, [0, 2]] - Cs[i][1], axis=2).min(1) for s in "LR"])
                if np.median(dmin) > 0.45:
                    via.append(i)
            if via and len(via) < len(idx):
                R["obstacle_plates"] = " ".join(Cs[i][0] for i in via)
                issues.append("plate loaded with no foot nearby (force through obstacle/hands) " + R["obstacle_plates"])
                ks, sc = search([i for i in idx if i not in via])
                ib = int(sc.argmax())
            R["align_iou"] = round(float(sc[ib]), 2)
            R["align_k"] = int(ks[ib])
            R["align_k_expected"] = int(k_exp)
            # lag after removing the frozen lead-in (BVH index = take frame - 1 + lead padding if not cropped)
            R["lag_raw"] = int(ks[ib] - k_exp)
            R["lag_minus_pad"] = int(ks[ib] - k_exp - (R["lead_frozen"] if R["lead_frozen"] > 2 else 0))
            if abs(R["bvh_crop_frames"]) <= 2:
                R["skel_lag_frames"] = int(ks[ib] - k_exp)
                j = np.where(ks == k_exp)[0]
                R["iou_at_nominal"] = round(float(sc[j[0]]), 2) if len(j) else np.nan
            if sc[ib] < 0.6:
                issues.append(f"feet vs plate contacts disagree (IoU {sc[ib]:.2f})")
    R["issues"] = "; ".join(issues)
    return R


def main():
    out = []
    os.makedirs(os.path.join(ROOT, "QC"), exist_ok=True)
    for task in TASKS:
        if ONLY and task not in ONLY.split(","):
            continue
        for bvh in sorted(glob.glob(os.path.join(ROOT, "Human metrics", "Data", task, "BVH", "*.bvh"))):
            R = qc_trial(task, bvh)
            out.append(R)
            print(R["clip"], "|", R["issues"], flush=True)
    keys = []
    for r in out:
        for k in r:
            if k not in keys:
                keys.append(k)
    name = "qc_trials.csv" if not ONLY else "qc_partial.csv"
    with open(os.path.join(ROOT, "QC", name), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
