"""Check figure of obstacles/<Task>/geometry.json against the human motion: side (x-z), top (x-y), front (y-z).
grey = body points of all trials, blue = stationary toes (supports), red = stationary hand tips (grips / pushes),
orange = stationary toes farther than 8 cm from every surface (missing support), brown = obstacles, green = plates.
  python plot_obstacles.py <workspace root> <points dir> <out dir> [--tasks ...] [--xlim a b]
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_obstacles_human import sdf, rotm, TOES, V_ST, Z_MIN, GAP  # noqa: E402

HANDS = ("LeftHandTip", "RightHandTip")
VIEWS = ((0, 2, "side x-z"), (0, 1, "top x-y"), (1, 2, "front y-z"))


def corners(p):
    if p["type"] == "box":
        h = np.array(p["h"]); s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        return np.array(p["c"]) + (s * h) @ rotm(p).T
    a, b = np.array(p["a"]), np.array(p["b"]); r = p["r"]
    off = np.array([[i, j, k] for i in (-r, r) for j in (-r, r) for k in (-r, r)])
    return np.concatenate([a + off, b + off])


def hull(P):
    P = np.unique(np.round(P, 5), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in P[::-1]:
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def plot(root, pdir, out, task, xlim=None):
    g = json.load(open(os.path.join(root, "obstacles", task, "geometry.json"), encoding="utf-8"))
    prims = [p for p in g["primitives"] if not p.get("zone")]
    d = np.load(os.path.join(pdir, task + ".npz"), allow_pickle=True)
    keys = [str(k) for k in d["keys"]]
    clips = sorted({k.split("/")[0] for k in d.files if k != "keys"})
    ti, hi = [keys.index(k) for k in TOES], [keys.index(k) for k in HANDS]
    body, toes, hands = [], [], []
    for c in clips:
        X, V = d[c + "/X"], d[c + "/v"].astype(float)
        body.append(X[::3].reshape(-1, 3))
        st = (V[:, ti] < V_ST) & (X[:, ti, 2] > Z_MIN); toes.append(X[:, ti][st])
        sh = V[:, hi] < V_ST; hands.append(X[:, hi][sh])
    B, T, H = np.concatenate(body), np.concatenate(toes), np.concatenate(hands)
    rng = np.random.default_rng(0)
    if len(B) > 60000:
        B = B[rng.choice(len(B), 60000, replace=False)]
    far = np.min(np.stack([np.abs(sdf(p, T)) for p in prims]), 0) > GAP if prims else np.ones(len(T), bool)
    fig, axs = plt.subplots(3, 1, figsize=(16, 15))
    for ax, (i, j, title) in zip(axs, VIEWS):
        ax.scatter(B[:, i], B[:, j], s=0.2, c="0.75", rasterized=True)
        for p in prims:
            P = hull(corners(p)[:, [i, j]])
            ax.add_patch(Polygon(P, closed=True, fill=True, alpha=0.35, fc="tab:green" if p["name"].startswith("plate") else "tab:brown", ec="k", lw=0.6))
            if p["type"] == "box" or p["name"].startswith(("lad_rung",)) is False:
                cx = corners(p)[:, [i, j]].mean(0)
                ax.text(cx[0], cx[1], p["name"], fontsize=6, ha="center")
        ax.scatter(T[~far, i], T[~far, j], s=1, c="tab:blue"); ax.scatter(H[:, i], H[:, j], s=1, c="tab:red")
        ax.scatter(T[far, i], T[far, j], s=3, c="tab:orange")
        ax.set_aspect("equal"); ax.grid(True, lw=0.3); ax.set_title(f"{task}  {title}")
        if xlim and i == 0:
            ax.set_xlim(*xlim)
    fig.tight_layout(); os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, task + ".png"), dpi=80); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("points"); ap.add_argument("out"); ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--xlim", nargs=2, type=float)
    a = ap.parse_args()
    for t in a.tasks or sorted(os.listdir(os.path.join(a.root, "obstacles"))):
        if os.path.exists(os.path.join(a.points, t + ".npz")) and os.path.exists(os.path.join(a.root, "obstacles", t, "geometry.json")):
            plot(a.root, a.points, a.out, t, a.xlim); print(t, flush=True)
