"""Repair ObstacleForce B-level skeleton problems in place.

Per trial (BVH and the G1 jpos are frame-aligned, so both get the same edit):
  1. cut the frozen / wrong lead-in (QC column start_skip; some exports start with ~26 frames
     identical to frame 0, a few with a wrong pose that teleports afterwards);
  2. de-hold dropped mocap samples (zero-order holds) as in GapJumpVault-L (tkfq/common.py dehold):
     key at the first frame of each hold run, pose of the last frame of the run, runs > 12 frames
     are genuinely static, PCHIP in between (Euler angles unwrapped, root quaternion sign-continuous);
  3. bridge short glitches (any BVH joint jumps > 0.25 m in one frame, or a G1 joint > 0.5 rad in
     one frame) that return to the pre-glitch value within 12 frames, by PCHIP over the window.
Originals of every modified file go to _orig_before_fix_20261130/<task>/BVH/.
Log: QC/fix_log_20261130.csv

  uv run --no-project --python 3.11 --with numpy --with scipy python -I tools/fix_p3.py <root> [--apply]
"""
import csv, glob, io, json, os, shutil, sys, zipfile
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh_fk import load, fk

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."  # noqa
APPLY = "--apply" in sys.argv
BACK = os.path.join(ROOT, "_orig_before_fix_20261130")
qc = {r["clip"]: r for r in csv.DictReader(open(os.path.join(ROOT, "QC", "qc_trials.csv"), encoding="utf-8-sig"))}


def read_bvh(p):
    txt = open(p, "rb").read().decode("ascii")
    nl = "\r\n" if "\r\n" in txt else "\n"
    lines = txt.split(nl)
    m = next(i for i, l in enumerate(lines) if l.strip() == "MOTION")
    nf = int(lines[m + 1].split()[1])
    data = np.array([[float(x) for x in l.split()] for l in lines[m + 3:m + 3 + nf]])
    groups, pos, col = [], [], 0
    for l in lines[:m]:
        t = l.split()
        if t and t[0] == "CHANNELS":
            ch = t[2:]
            rc = [(col + i, c[0].upper()) for i, c in enumerate(ch) if c.endswith("rotation")]
            if rc:
                groups.append(([c for c, _ in rc], "".join(a for _, a in rc)))
            pos += [col + i for i, c in enumerate(ch) if c.endswith("position")]
            col += len(ch)
    assert col == data.shape[1], (p, col, data.shape)
    return dict(header=lines[:m + 1], ft=lines[m + 2], data=data, nl=nl, groups=groups, pos=np.array(pos, int))


def write_bvh(p, B, data):
    rows = [" ".join(f"{v:.6f}" for v in r) + " " for r in data]
    out = B["header"] + [f"Frames: {len(data)}", B["ft"]] + rows
    open(p, "wb").write((B["nl"].join(out) + B["nl"]).encode("ascii"))


def read_jpos(p):
    with zipfile.ZipFile(p) as z:
        names = z.namelist()
        npn = [n for n in names if n.endswith(".npz")][0]
        jsn = [n for n in names if n.endswith(".json")][0]
        npz = np.load(io.BytesIO(z.read(npn)))
        meta = json.loads(z.read(jsn).decode("utf-8"))
        return dict(names=names, npn=npn, jsn=jsn, data=npz["data"], fr=npz["framerate"], meta=meta)


def write_jpos(p, Jp, data):
    buf = io.BytesIO()
    np.savez(buf, data=data, framerate=Jp["fr"])
    meta = dict(Jp["meta"]); meta["num_frames"] = int(len(data))
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        for n in Jp["names"]:
            if n == Jp["npn"]:
                z.writestr(n, buf.getvalue())
            elif n == Jp["jsn"]:
                z.writestr(n, json.dumps(meta, indent=2, ensure_ascii=False))


def pchip_fill(Y, kt, src):
    return PchipInterpolator(kt.astype(float), Y[src], axis=0)(np.arange(len(Y), dtype=float))


def _wrapd(x):
    return (x + 180.0) % 360.0 - 180.0


def bvh_interp(D, B, kt, src):
    """Rebuild the non-key frames: positions by PCHIP, rotations by PCHIP on sign-continuous quaternions
    (Euler channels of the export flip between equivalent triplets, e.g. (180,180,180) == (0,0,0), so they
    must not be interpolated channel-wise).  Key frames keep their original values exactly."""
    T = len(D)
    tt = np.arange(T, dtype=float)
    kt = np.asarray(kt); src = np.asarray(src)
    out = D.copy()
    iskey = np.zeros(T, bool); iskey[kt] = True
    fill = np.where(~iskey)[0]
    if len(fill) == 0:
        return out
    if len(B["pos"]):
        out[np.ix_(fill, B["pos"])] = PchipInterpolator(kt.astype(float), D[src][:, B["pos"]], axis=0)(fill.astype(float))
    out[kt] = D[src]
    for cols, order in B["groups"]:
        qk = Rot.from_euler(order, D[src][:, cols], degrees=True).as_quat()
        for i in range(1, len(qk)):
            if np.dot(qk[i], qk[i - 1]) < 0:
                qk[i] *= -1
        qi = PchipInterpolator(kt.astype(float), qk, axis=0)(fill.astype(float))
        qi /= np.linalg.norm(qi, axis=1, keepdims=True)
        E = Rot.from_quat(qi).as_euler(order, degrees=True)
        alt = np.c_[E[:, 0] + 180.0, 180.0 - E[:, 1], E[:, 2] + 180.0]
        for j, f in enumerate(fill):
            ref = out[f - 1, cols] if f > 0 else D[f, cols]
            e1, e2 = E[j], alt[j]
            best = e1 if np.abs(_wrapd(e1 - ref)).sum() <= np.abs(_wrapd(e2 - ref)).sum() else e2
            out[f, cols] = ref + _wrapd(best - ref)
    return out


def jpos_interp(Q, kt, src):
    kt = np.asarray(kt); src = np.asarray(src)
    Qs = Q.copy()
    for i in range(1, len(Qs)):
        if np.dot(Qs[i, 3:7], Qs[i - 1, 3:7]) < 0:
            Qs[i, 3:7] *= -1
    out = pchip_fill(Qs, kt, src)
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    out[kt] = Q[src]
    for i in range(1, len(out)):
        if np.dot(out[i, 3:7], out[i - 1, 3:7]) < 0 and not (i in set()):
            pass
    return out


def hold_keys(D, max_static=15):  # runs >= 16 frames = lost motion (GapJumpVault-L rule)
    T = len(D)
    same = np.all(np.abs(np.diff(D, axis=0)) < 1e-9, axis=1)
    starts = [0] + [i + 1 for i in range(T - 1) if not same[i]]
    ends = starts[1:] + [T]
    kt, src = [], []
    for a, b in zip(starts, ends):
        kt.append(a); src.append(b - 1)
        if b - a > max_static:
            kt.append(b - 1); src.append(b - 1)
    if kt[-1] != T - 1:
        kt.append(T - 1); src.append(T - 1)
    held = int(T - len(starts))
    return np.array(kt), np.array(src), held


def glitch_windows(bad_frames, signal, tol, maxlen=12):
    """bad_frames: indices f where signal jumps between f and f+1.  Return windows (a, b): frames a and b
    are good, a+1..b-1 replaced.  The glitch must come back to within tol of signal[a] by b <= a+maxlen."""
    wins = []
    for f in bad_frames:
        a = f
        if wins and a < wins[-1][1]:
            continue
        for b in range(a + 2, min(a + maxlen + 1, len(signal))):
            if np.max(np.abs(signal[b] - signal[a])) < tol * (b - a):
                wins.append((a, b))
                break
    return wins


def main():
    log = []
    only = [a for a in sys.argv[2:] if not a.startswith("--")]
    for bvh in sorted(glob.glob(os.path.join(ROOT, "Human metrics", "Data", "*", "BVH", "*.bvh"))):
        if only and os.path.basename(os.path.dirname(os.path.dirname(bvh))) not in only:
            continue
        clip = os.path.basename(bvh)[:-4]
        if clip not in qc:
            continue
        task = clip.rsplit("_", 2)[0]
        jz = bvh[:-4] + "_jpos.zip"
        B = read_bvh(bvh)
        Jp = read_jpos(jz)
        D, Q = B["data"], Jp["data"]
        assert len(D) == len(Q), clip
        rec = dict(clip=clip, frames_in=len(D))
        # 1. lead-in
        s = int(qc[clip]["start_skip"])
        if s <= 2:
            s = 0
        D, Q = D[s:], Q[s:]
        rec["cut_lead_frames"] = s
        # 2. de-hold
        kt, src, held = hold_keys(D)
        rec["held_frames"] = held
        if held > 3:
            D = bvh_interp(D, B, kt, src)
            Q = jpos_interp(Q, kt, src)
        # 3. short glitches: BVH joint positions
        J, _, _ = load(bvh)
        nbr = 0
        for _ in range(2):
            names, X = fk(J, D)
            X = X / 100.0
            step = np.linalg.norm(np.diff(X, axis=0), axis=2).max(1)
            bad = np.where(step > 0.25)[0]
            wins = glitch_windows(bad, X.reshape(len(X), -1), tol=0.06)
            for a, b in wins:
                keep = np.r_[np.arange(0, a + 1), np.arange(b, len(D))]
                D = bvh_interp(D, B, keep, keep)
                Q = jpos_interp(Q, keep, keep)
                nbr += 1
        names, X = fk(J, D)
        step = np.linalg.norm(np.diff(X / 100.0, axis=0), axis=2).max(1)
        rec["bvh_glitches_bridged"] = nbr
        rec["bvh_jumps_left"] = int((step > 0.25).sum())
        # 3b. G1 joint flips
        njr = 0
        dq = np.abs(np.diff(Q[:, 7:], axis=0)).max(1)
        bad = np.where(dq > 0.5)[0]
        for a, b in glitch_windows(bad, Q[:, 7:], tol=0.08):
            keep = np.r_[np.arange(0, a + 1), np.arange(b, len(Q))]
            Q = jpos_interp(Q, keep, keep)
            njr += 1
        dq = np.abs(np.diff(Q[:, 7:], axis=0)).max(1)
        rec["jpos_flips_bridged"] = njr
        rec["jpos_jumps_left"] = int((dq > 0.5).sum())
        rec["jpos_max_step_after"] = round(float(dq.max()), 2)
        rec["frames_out"] = len(D)
        changed = s > 0 or held > 3 or nbr > 0 or njr > 0
        rec["modified"] = changed
        if changed and APPLY:
            bd = os.path.join(BACK, task, "BVH")
            os.makedirs(bd, exist_ok=True)
            for p in (bvh, jz):
                if not os.path.exists(os.path.join(bd, os.path.basename(p))):
                    shutil.copy2(p, bd)
            write_bvh(bvh, B, D)
            write_jpos(jz, Jp, Q)
        log.append(rec)
        if changed:
            print(clip, {k: v for k, v in rec.items() if k not in ("clip",)}, flush=True)
    keys = list(log[0].keys())
    lp = os.path.join(ROOT, "QC", "fix_log_20261130.csv" if APPLY else "fix_dryrun.csv")
    old = []
    if only and os.path.exists(lp):  # partial run: keep the other tasks' rows
        done = {r["clip"] for r in log}
        old = [r for r in csv.DictReader(open(lp, encoding="utf-8-sig")) if r["clip"] not in done]
    with open(lp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore"); w.writeheader(); w.writerows(old + log)
    print("modified", sum(r["modified"] for r in log), "of", len(log))


if __name__ == "__main__":
    main()
