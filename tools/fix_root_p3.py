"""Second repair pass: root teleports left after tools/fix_p3.py, found by tools/scan_root_p3.py.

  1. bad first frames: the export starts with 1-2 frames in a wrong place (root jumps > 9 m/s into frame 1):
     those frames are replaced by the first good frame;
  2. short freeze + catch-up jump (dropped samples, hold of 10-20 frames ending in a root jump > 9 m/s):
     the held frames are rebuilt by PCHIP between the last real sample and the frame after the jump.
BVH and the G1 jpos are frame-aligned and get the same edit.  Long gaps (> 20 frames) are not filled: such trials
are reported for exclusion.  Originals go to _orig_before_fix_20261130/<task>/BVH/ (kept if already there).
Log: QC/fix_log_root_20261201.csv

  uv run --no-project --python 3.11 --with numpy --with scipy python -I tools/fix_root_p3.py <root> [--apply]
"""
import csv, glob, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fix_p3 as F

ROOT = sys.argv[1]
APPLY = "--apply" in sys.argv
THR, MAX_FILL = 9.0, 20
log, too_long = [], []
for bvh in sorted(glob.glob(os.path.join(ROOT, "Human metrics", "Data", "*", "BVH", "*.bvh"))):
    clip = os.path.basename(bvh)[:-4]
    task = clip.rsplit("_", 2)[0]
    jz = bvh[:-4] + "_jpos.zip"
    B = F.read_bvh(bvh); Jp = F.read_jpos(jz)
    D, Q = B["data"].copy(), Jp["data"].copy()
    assert len(D) == len(Q), clip
    fps = 1.0 / float(B["ft"].split()[-1])
    sp = lambda X: np.linalg.norm(np.diff(X[:, B["pos"][:3]] / 100.0, axis=0), axis=1) * fps
    rec = dict(clip=clip, head_frames_replaced=0, freezes_filled=0, long_gaps=0)
    # 1. bad first frames
    s = sp(D)
    k = 0
    while k < 5 and s[k] > THR:
        k += 1
    if k:
        D[:k] = D[k]; Q[:k] = Q[k]
        rec["head_frames_replaced"] = k
    # 2. freeze + catch-up jump
    s = sp(D)
    same = np.all(np.abs(np.diff(D, axis=0)) < 1e-9, axis=1)
    keep = np.ones(len(D), bool)
    for f in np.where(s > THR)[0]:
        h = 0
        while f - 1 - h >= 0 and same[f - 1 - h]:
            h += 1
        if h == 0:
            continue
        if h > MAX_FILL:
            rec["long_gaps"] += 1
            continue
        keep[f - h + 1:f + 1] = False  # frames f-h+1..f repeat frame f-h; frame f+1 is the next real sample
        rec["freezes_filled"] += 1
    if not keep.all():
        kt = np.where(keep)[0]
        D = F.bvh_interp(D, B, kt, kt)
        Q = F.jpos_interp(Q, kt, kt)
    rec["root_speed_max_after"] = round(float(sp(D).max()), 1)
    changed = rec["head_frames_replaced"] > 0 or rec["freezes_filled"] > 0
    if rec["long_gaps"]:
        too_long.append(clip)
    if changed or rec["long_gaps"]:
        print(rec, flush=True)
    if changed and APPLY:
        bd = os.path.join(ROOT, "_orig_before_fix_20261130", task, "BVH")
        os.makedirs(bd, exist_ok=True)
        for p in (bvh, jz):
            if not os.path.exists(os.path.join(bd, os.path.basename(p))):
                shutil.copy2(p, bd)
        F.write_bvh(bvh, B, D)
        F.write_jpos(jz, Jp, Q)
    if changed or rec["long_gaps"]:
        log.append(rec)
if APPLY and log:
    with open(os.path.join(ROOT, "QC", "fix_log_root_20261201.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(log[0].keys())); w.writeheader(); w.writerows(log)
print("changed", sum(1 for r in log if r["head_frames_replaced"] or r["freezes_filled"]), "| long gaps (exclusion candidates):", too_long)
