"""Stream lag (V1 item 1b): FFT cross-correlation of the joint-csv 120 Hz plate force vs the 1000 Hz file averaged per
mocap frame -> Results_IJRR/human_validation/stream_lag.csv.  Measures the RAW offset, so RT_STREAM_FIX=0.
  uv run --no-project --python 3.11 --with numpy --with scipy --with mujoco==4.0.1 --with mink --with "qpsolvers[daqp]" python -I tools/scan_stream_lag.py <ObstacleForce> Results_IJRR/human_validation/stream_lag.csv"""
import os; os.environ["RT_STREAM_FIX"] = "0"
import sys, glob, os, numpy as np, csv
from concurrent.futures import ProcessPoolExecutor
P3 = sys.argv[1]
sys.path.insert(0, P3 + "/tools")
def work(clip):
    import retarget as R
    from scipy.signal import correlate
    task = clip.rsplit("_", 2)[0]
    J, fr = R.read_joint_plates(P3, task, clip); C = R.read_plates(P3, task, clip)
    if fr is None or not C: return (clip, None, None, 0)
    n = int(max(fr.max() + 1, max(len(c) for c in C.values()))) + 1
    tot = None
    used = 0
    for p in set(J) & set(C):
        fy = J[p]["F"][:, 1]
        ok = np.isfinite(fy)
        if ok.sum() < 50 or np.nanmax(fy[ok]) - np.nanmin(fy[ok]) < 1 or np.nanmax(fy[ok]) < 200: continue
        a = np.zeros(n); a[fr[ok]] = fy[ok]
        b = np.zeros(n); c = np.nan_to_num(C[p]); b[:len(c)] = c
        if b.max() < 200: continue
        a -= np.median(a); b -= np.median(b)
        x = correlate(b, a, mode="full", method="fft")   # lag L: b[i+L] ~ a[i]
        tot = x if tot is None else tot + x
        used += 1
    if tot is None: return (clip, None, None, 0)
    lags = np.arange(-n + 1, n)
    L = int(lags[np.argmax(tot)])
    # r at best lag over all used plates
    rs = []
    for p in set(J) & set(C):
        fy = J[p]["F"][:, 1]; ok = np.isfinite(fy)
        idx = fr[ok] + L; m = (idx >= 0) & (idx < len(C[p]))
        a_ = fy[ok][m]; b_ = C[p][idx[m]]; mm = np.isfinite(b_) & (np.maximum(abs(a_), abs(b_)) > 100)
        if mm.sum() > 30 and np.std(a_[mm]) > 1 and np.std(b_[mm]) > 1: rs.append(np.corrcoef(a_[mm], b_[mm])[0, 1])
    return (clip, L, float(np.median(rs)) if rs else None, used)
if __name__ == "__main__":
  clips = sorted(os.path.basename(p)[:-4] for p in glob.glob(P3 + "/Retargeted_Release2/G1/Dynamic/*/*.npz"))
  with ProcessPoolExecutor(10) as ex:
      res = list(ex.map(work, clips, chunksize=4))
  with open(sys.argv[2], "w", newline="") as f:
      w = csv.writer(f); w.writerow(["clip", "lag_1000_minus_csv", "r_at_lag", "plates_used"]); w.writerows(res)
