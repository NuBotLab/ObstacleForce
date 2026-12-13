"""Figure 1 of the IJRR data paper: side view of the 14 configurations on one scale.

Obstacles (grey), force plates (orange), no-step zones (light) and a chronophotograph of the first trial of subject S1:
stick figures at equal arc-length steps along the pelvis path, light (early) to dark (late).  Every course is drawn
from left to right.  Called by make_figures.py fig1.
"""
import glob
import json
import math
import os
import sys

import numpy as np

OBST_F, OBST_E, PLATE, ZONE = "#d8d5cd", "#8d8a82", "#e3672b", "#efc6ae"
LEFT = ["ThreeStepPoleRun", "FiveStepPoleRun", "CrouchedTraverse", "BeamTraverse-Large", "BeamTraverse-Small",
        "GapJumpVault-Large", "GapJumpVault-Small"]
RIGHT = ["WallClimbOver-Large", "WallClimbOver-Small", "PitDropClimb-Large", "PitDropClimb-Small", "WindowPassThrough",
         "OverheadLadder-Large", "OverheadLadder-Small"]
BONES = [("hips", "lhip"), ("hips", "rhip"), ("lhip", "lknee"), ("lknee", "lank"), ("lank", "ltoe"), ("rhip", "rknee"),
         ("rknee", "rank"), ("rank", "rtoe"), ("hips", "chest"), ("chest", "neck"), ("neck", "larm"), ("larm", "lelb"),
         ("lelb", "lwri"), ("lwri", "lhtip"), ("neck", "rarm"), ("rarm", "relb"), ("relb", "rwri"), ("rwri", "rhtip")]


def _rot(yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Rz @ Ry


def _hull(P):
    P = sorted(set(map(tuple, np.round(P, 5))))
    if len(P) < 3:
        return np.array(P)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def load_panel(P3, task, R, margin=0.9, step=0.85):
    g = json.load(open(os.path.join(P3, "obstacles", task, "geometry.json"), encoding="utf-8"))
    clip = sorted(glob.glob(os.path.join(P3, "Human metrics", "Data", task, "BVH", "*_A.bvh")))[0]
    H, _, dt = R.human_keys(clip)
    hz = H["hips"][:, 2]
    zst = float(np.median(hz[: max(1, int(0.5 / dt))]))
    act = np.nonzero(np.abs(hz - zst) > 0.2)[0]       # climbing, crouching, hanging: the part of the trial at the obstacle
    span = None
    # PDC and OHL trials start with a walk to the start of the course (away from it); show the part at the obstacle
    if task.startswith(("PitDropClimb", "OverheadLadder")) and len(act) and (act[-1] - act[0]) * dt > 0.5:
        span = (max(0, act[0] - int(1.0 / dt)), min(len(hz) - 1, act[-1] + int(1.0 / dt)))
        sgn = 1.0 if H["hips"][span[1], 0] >= H["hips"][span[0], 0] else -1.0
    else:
        sgn = 1.0 if H["hips"][-1, 0] >= H["hips"][0, 0] else -1.0
    shapes, xs = [], []
    for p in g["primitives"]:
        kind = "zone" if p.get("zone") else ("plate" if p["name"].startswith("plate") else "obst")
        if p["type"] == "box":
            c, h = np.array(p["c"]), np.array(p["h"])
            Rm = _rot(math.radians(p.get("yaw", 0.0)), math.radians(p.get("pitch", 0.0)))
            corners = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            P = (corners @ Rm.T + c)[:, [0, 2]] * [sgn, 1]
            if kind == "zone":
                P = np.array([[P[:, 0].min(), -0.07], [P[:, 0].max(), -0.07], [P[:, 0].max(), 0.0], [P[:, 0].min(), 0.0]])
            shapes.append((kind, "poly", _hull(P)))
            xs += list(P[:, 0])
        else:
            a, b = np.array(p["a"]), np.array(p["b"])
            shapes.append((kind, "cap", (np.array([sgn * a[0], a[2]]), np.array([sgn * b[0], b[2]]), p["r"])))
            xs += [sgn * a[0], sgn * b[0]]
    X = {k: v[:, [0, 2]] * [sgn, 1] for k, v in H.items()}
    hx = X["hips"][:, 0]
    w0, w1 = min(xs) - margin, max(xs) + margin
    if span is None:
        t0 = int(np.argmax(hx >= w0)) if (hx >= w0).any() else 0
        after = np.nonzero(hx[t0:] >= w1)[0]
        t1 = t0 + int(after[0]) if len(after) else len(hx) - 1
    else:
        t0, t1 = span
    seg = H["hips"][t0:t1 + 1]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))])
    lo = min(w0, X["hips"][t0:t1 + 1, 0].min() - 0.4)
    hi = max(w1, X["hips"][t0:t1 + 1, 0].max() + 0.4)
    # no more poses than the panel width can hold without piling up (narrow climbing panels)
    n = int(np.clip(round(s[-1] / step), 5, min(11, max(5, int((hi - lo) / 0.85)))))
    idx = [t0 + int(np.argmin(np.abs(s - v))) for v in np.linspace(0, s[-1], n)]
    ztop = max(max(X[k][idx, 1].max() for k in X) + 0.25, max(np.max(sh[2][:, 1]) if sh[1] == "poly" else
                                                             max(sh[2][0][1], sh[2][1][1]) for sh in shapes))
    return dict(shapes=shapes, X=X, idx=idx, win=(lo, hi), path=X["hips"][t0:t1 + 1], ztop=ztop,
                clip=os.path.basename(clip))


KEEP = ["ThreeStepPoleRun", "FiveStepPoleRun", "CrouchedTraverse", "BeamTraverse-Small", "GapJumpVault-Large",
        "GapJumpVault-Small", "WallClimbOver-Small", "PitDropClimb-Small", "WindowPassThrough", "OverheadLadder-Small"]


def _partitions(items):
    """all set partitions of a list (Bell(10) = 115975)"""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in _partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        yield [[first]] + p


def draw(plt, P3, R, AB, INK, save, order=KEEP, together=("GapJumpVault-Large", "GapJumpVault-Small")):
    """One configuration per task (both GJV, in one row), all on one scale, label centred under each panel."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Circle, Polygon, Rectangle
    body = LinearSegmentedColormap.from_list("body", ["#b7c8dd", "#163c69"])
    panels = {t: load_panel(P3, t, R, margin=0.5) for t in order}
    wid = {t: panels[t]["win"][1] - panels[t]["win"][0] for t in order}
    top = {t: panels[t]["ztop"] for t in order}
    W, lm, leg_h, lab_in, rgap, gap_in, hmax = 7.0, 0.05, 0.30, 0.16, 0.10, 0.30, 5.0
    usable = W - 2 * lm

    # exhaustive search over row partitions: common scale k (in/m) that fits width and height, weighted by the
    # fill of the emptiest row so that no row is left with wide gaps
    best = None
    for rows in _partitions(list(order)):
        if len(rows) > 5 or any(t in together for r in rows for t in r if set(together) - set(r)):
            continue
        k_w = min((usable - gap_in * (len(r) - 1)) / sum(wid[t] for t in r) for r in rows)
        hz = sum(max(top[t] for t in r) + 0.15 for r in rows)
        k_h = (hmax - leg_h - len(rows) * (lab_in + rgap)) / hz
        k = min(k_w, k_h)
        fill = [(k * sum(wid[t] for t in r) + gap_in * (len(r) - 1)) / usable for r in rows]
        score = (round(k * min(fill), 3), round(k, 3))     # common scale, but rows that are not left half empty
        if best is None or score > best[0]:
            best = (score, rows, k)
    _, rows, k = best
    rows = [sorted(r, key=order.index) for r in rows]
    rows.sort(key=lambda r: order.index(r[0]))
    zrow = [max(top[t] for t in r) for r in rows]
    rowh = [k * (z + 0.15) + lab_in + rgap for z in zrow]
    Hh = sum(rowh) + leg_h
    print("fig1 rows:", [[AB[t] for t in r] for r in rows], "scale %.3f in/m, %.2f x %.2f in" % (k, W, Hh))
    fig = plt.figure(figsize=(W, Hh))
    for row, tasks in enumerate(rows):
        pw = [k * wid[t] for t in tasks]
        g = (usable - sum(pw)) / (len(tasks) - 1) if len(tasks) > 1 else 0.0
        g = min(g, 0.45)
        x_in = lm + (usable - sum(pw) - g * (len(tasks) - 1)) / 2
        y_in = Hh - sum(rowh[:row + 1]) + lab_in + rgap * 0.5
        zmax = zrow[row]
        for task, w_in in zip(tasks, pw):
            P = panels[task]
            w0, w1 = P["win"]
            ax = fig.add_axes([x_in / W, y_in / Hh, w_in / W, k * (zmax + 0.15) / Hh])
            ax.set_xlim(w0, w1); ax.set_ylim(-0.15, zmax); ax.set_aspect("equal"); ax.axis("off")
            ax.plot([w0, w1], [0, 0], color=OBST_E, lw=0.6, zorder=1)
            for kind, typ, geo in P["shapes"]:
                if typ == "poly":
                    fc, ec, z = {"obst": (OBST_F, OBST_E, 2), "plate": (PLATE, PLATE, 3), "zone": (ZONE, ZONE, 1)}[kind]
                    ax.add_patch(Polygon(geo, closed=True, fc=fc, ec=ec, lw=0.4, zorder=z))
                else:
                    a, b, r = geo
                    ax.plot([a[0], b[0]], [a[1], b[1]], color=OBST_E, lw=max(0.7, 2 * r * k * 72),
                            solid_capstyle="round", zorder=2)
            ax.plot(P["path"][:, 0], P["path"][:, 1], color="#163c69", lw=0.4, alpha=0.3, zorder=4)
            X = P["X"]
            for j, t in enumerate(P["idx"]):
                c = body(j / max(1, len(P["idx"]) - 1))
                for a, b in BONES:
                    ax.plot([X[a][t, 0], X[b][t, 0]], [X[a][t, 1], X[b][t, 1]], color=c, lw=0.7,
                            solid_capstyle="round", zorder=5 + j)
                u = X["neck"][t] - X["chest"][t]
                u = u / (np.linalg.norm(u) + 1e-9)
                ax.add_patch(Circle(X["neck"][t] + 0.15 * u, 0.1, fc="white", ec=c, lw=0.7, zorder=5 + j))
            fig.text((x_in + w_in / 2) / W, (y_in - 0.025) / Hh, AB[task], ha="center", va="top", fontsize=7,
                     fontweight="bold", color=INK)
            x_in += w_in + g
    lax = fig.add_axes([0, 0, 1, leg_h / Hh]); lax.axis("off"); lax.set_xlim(0, W); lax.set_ylim(0, leg_h)
    y = leg_h * 0.5
    items_w = k + 0.35 + sum(0.26 + 0.062 * len(s) + 0.28 for s in ("obstacle", "force plate", "no-step zone")) + 1.45
    x0 = (W - items_w) / 2
    lax.plot([x0, x0 + k], [y, y], color=INK, lw=1.2, solid_capstyle="butt")
    lax.text(x0 + k / 2, y - 0.05, "1 m", ha="center", va="top", fontsize=6)
    xx = x0 + k + 0.35
    for lab, fc, ec in (("obstacle", OBST_F, OBST_E), ("force plate", PLATE, PLATE), ("no-step zone", ZONE, ZONE)):
        lax.add_patch(Rectangle((xx, y - 0.045), 0.2, 0.09, fc=fc, ec=ec, lw=0.4))
        lax.text(xx + 0.26, y, lab, va="center", fontsize=6.5)
        xx += 0.26 + 0.062 * len(lab) + 0.28
    for j in range(5):
        lax.plot([xx + 0.06 * j] * 2, [y - 0.07, y + 0.07], color=body(j / 4), lw=1.5)
    lax.text(xx + 0.36, y, "subject, early to late", va="center", fontsize=6.5)
    save(fig, "fig1_layouts")
    return {t: p["clip"] for t, p in panels.items()}
