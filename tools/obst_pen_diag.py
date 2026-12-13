"""Which robot bodies / obstacle parts cause the obstacle penetration of the release-2 references?

  uv run --no-project --python 3.11 --with numpy --with scipy --with mujoco --with mink --with "qpsolvers[daqp]"
     python -I tools/obst_pen_diag.py [--tasks ...] [--robots ...]
Per robot x task: frames > 20 mm, and the share of those frames per (robot body, obstacle geom) pair, plus whether the
frame is a hand / foot / other-body contact.  Output: Results_IJRR/quality/obst_pen_diag.md
"""
import argparse, collections, glob, os, sys
import numpy as np
import mujoco

P3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(P3, "tools"))
import retarget as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", nargs="*", default=["CrouchedTraverse", "OverheadLadder-Small", "OverheadLadder-Large",
                                                "PitDropClimb-Small", "PitDropClimb-Large", "WallClimbOver-Large"])
ap.add_argument("--robots", nargs="*", default=["G1", "ZhiXinger", "ZhiXingerLite", "T800"])
a = ap.parse_args()
R.OBST["on"] = True
L = ["# Obstacle penetration of the release-2 references: robot body x obstacle part (frames > 20 mm)\n"]
for rb in a.robots:
    Rb = R.Robot(rb)
    for task in a.tasks:
        files = sorted(glob.glob(os.path.join(P3, "Retargeted_Release2", rb, "Dynamic", task, "*.npz")))
        pairs = collections.Counter(); n_fr = n_pen = 0; depth = []
        obst = None; s_last = None
        for f in files:
            z = np.load(f); Q = z["qpos"]; s = float(z["scale"])
            if obst is None or abs(s - s_last) > 1e-9:
                obst = R.obstacle_model(Rb, P3, task, s); s_last = s
            if obst is None:
                break
            mo = obst[0]
            for t in range(len(Q)):
                cs = R.obstacle_contacts(obst, Q[t])
                n_fr += 1
                deep = [(d_, b_) for d_, _, _, b_ in cs if d_ < -0.02]
                if not deep:
                    continue
                n_pen += 1
                d_, b_ = min(deep)
                depth.append(-d_)
                # obstacle geom of the deepest contact
                do = obst[1]
                og = ""
                for i in range(do.ncon):
                    if abs(do.contact.dist[i] - d_) < 1e-9:
                        g1, g2 = do.contact.geom[i]
                        gname = [mujoco.mj_id2name(mo, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in (g1, g2)]
                        og = [g for g in gname if g.startswith("obst_")][0][5:]
                        break
                pairs[(mujoco.mj_id2name(mo, mujoco.mjtObj.mjOBJ_BODY, b_), og)] += 1
        if not n_fr:
            continue
        top = "; ".join(f"{b} -> {o} {100 * c / n_pen:.0f}%" for (b, o), c in pairs.most_common(4))
        L.append(f"- **{rb} {task}**: {n_pen}/{n_fr} frames > 20 mm ({100 * n_pen / n_fr:.2f} %)"
                 + (f", depth median {1000 * np.median(depth):.0f} mm, max {1000 * max(depth):.0f} mm; {top}" if n_pen else ""))
        print(L[-1], flush=True)
open(os.path.join(P3, "Results_IJRR", "quality", "obst_pen_diag.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
