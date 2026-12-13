"""Force-plate surfaces per task from the measured CoP (lab frame, m, Y up): CoP height = plate top, CoP spread = used area.
  python plate_survey.py <workspace root> <task ...>  -> obstacles/plates_cop.json"""
import glob, json, os, sys
import numpy as np
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "tools"))
import retarget as R
out = {}
for task in sys.argv[2:]:
    clips = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(root, "Human metrics", "Data", task, "BVH", "*.bvh")))
    acc = {}
    for c in clips:
        try:
            P = R.merged_plates(root, task, c)
        except Exception as e:
            print(task, c, "ERR", repr(e)[:100]); continue
        for pid, d in P.items():
            ok = np.isfinite(d["cop_lab"]).all(1) & (d["fz"] > 150)
            if ok.sum():
                acc.setdefault(pid, []).append(d["cop_lab"][ok][::4])
    res = {}
    for pid, L in sorted(acc.items()):
        X = np.concatenate(L)
        q = lambda a, p: float(np.quantile(a, p))
        res[str(pid)] = dict(n_trials=len(L), n=len(X), lab_x=[q(X[:, 0], .02), q(X[:, 0], .98)], lab_y_med=q(X[:, 1], .5),
                             lab_y=[q(X[:, 1], .02), q(X[:, 1], .98)], lab_z=[q(X[:, 2], .02), q(X[:, 2], .98)])
        r = res[str(pid)]
        print(f"{task:<22} plate {pid}: trials {r['n_trials']:>3}  CoP lab X {r['lab_x'][0]:8.3f}..{r['lab_x'][1]:8.3f}  Y(up) med {r['lab_y_med']:7.3f} [{r['lab_y'][0]:.3f},{r['lab_y'][1]:.3f}]  Z {r['lab_z'][0]:8.3f}..{r['lab_z'][1]:8.3f}", flush=True)
    out[task] = res
json.dump(out, open(os.path.join(root, "obstacles", "plates_cop.json"), "w"), indent=1)
