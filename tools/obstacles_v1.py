"""Obstacle geometry v1 = v0 (geometry_v0.json) + the force plates as raised blocks + data-derived corrections.

Force plates (the actors step on plates at take-off / landing; plates are not flush with the floor):
one box per plate from the floor to the plate top, top = median CoP height, footprint = measured CoP spread
(2-98 %) + PAD on every side, at least MIN_SIZE (obstacles/plates_cop.json, tools/plate_survey.py).  Plates used in
fewer than 3 trials or with a zero CoP height (unconfigured) are skipped.
PATCH: per-task corrections reconstructed from the human motion (stationary toe / hand clusters, free space of the
body points) and the V3 videos; every entry says where it comes from.

  python obstacles_v1.py <workspace root> [--tasks ...]   -> obstacles/<Task>/geometry.json (v1), v0 kept as geometry_v0.json
"""
import argparse, copy, json, os, sys
import numpy as np

PAD, MIN_SIZE = 0.10, 0.40
PATCH = {}   # task -> dict(remove=[names], replace={name: primitive}, add=[primitives], shift_y=fn(x) -> dy, note=str)

# BeamTraverse-Large: planted feet on the log (5508 foot-frames, 33 trials) lie on y = 0.013 + 0.0205 x (sd 0.019 m),
# soles at 1.284 m; v0 had the log 4-12 cm to the side (marks).  Ramp feet: z = 3.242 + 0.743 x (36.6 deg), y -0.046.
# The bridge (log, posts, bars, braces, front leg) is moved laterally onto the foot line; the ramp is refitted.
_B_OLD = lambda x: -0.157 + (x + 2.62) * (0.001 + 0.157) / 4.87
_B_NEW = lambda x: 0.013 + 0.0205 * x
_RS = np.radians(36.6)
PATCH["BeamTraverse-Large"] = dict(
    shift_y=lambda x: _B_NEW(x) - _B_OLD(x),
    replace={"beam": dict(name="beam", type="cap", a=[-2.62, round(_B_NEW(-2.62), 4), 1.209], b=[2.25, round(_B_NEW(2.25), 4), 1.209], r=0.075,
                          source="planted feet on the log (line fit), top 1.284"),
             "ramp": dict(name="ramp", type="box", c=[round(-3.49 + 0.05 * np.sin(_RS), 4), -0.046, round(0.648 - 0.05 * np.cos(_RS), 4)],
                          h=[round(1.74 / np.cos(_RS) / 2, 4), 0.15, 0.05], yaw=0.0, pitch=36.6, source="planted feet on the ramp (plane fit)")},
    note="bridge moved onto the planted-foot line (4-12 cm), ramp refitted (36.6 deg, y -0.05). ")


def _box(name, x0, x1, y0, y1, top, src, bottom=0.0):
    return dict(name=name, type="box", c=[round((x0 + x1) / 2, 4), round((y0 + y1) / 2, 4), round((top + bottom) / 2, 4)],
                h=[round((x1 - x0) / 2, 4), round((y1 - y0) / 2, 4), round((top - bottom) / 2, 4)], yaw=0.0, source=src)


def _board(name, p0, p1, x0, x1, src, th=0.05):
    """sloped board along y between profile points p0 = (y, z) and p1 (top surface), x0..x1 wide."""
    (ya, za), (yb, zb) = p0, p1
    L = float(np.hypot(yb - ya, zb - za)); ang = np.degrees(np.arctan2(zb - za, yb - ya))      # rises toward +y if > 0
    n = np.array([0.0, -np.sin(np.radians(ang)), np.cos(np.radians(ang))])                    # upward normal
    c = np.array([(x0 + x1) / 2, (ya + yb) / 2, (za + zb) / 2]) - n * th / 2
    # box y along the slope, roll (about the box x axis) raises the +y end
    return dict(name=name, type="box", c=np.round(c, 4).tolist(), h=[round((x1 - x0) / 2, 4), round(L / 2, 4), th / 2], yaw=0.0,
                roll=round(float(ang), 2), source=src)


# PitDropClimb-Small (V3 TiaoKeng-1_5m: grey funbox with sloped sides in front of the box stack, green climbing wall):
#   funbox top: planted soles 0.81 m (30 trials) x -2.76..-2.16, y -0.45..0.36; its -y side: soles z 0.10-0.45 at
#   y -0.99..-0.52 (15 trials) -> concave side approximated by two boards (y -1.00 -> -0.60 to 0.45 m, then to the top
#   edge at y -0.47), the +y side mirrored (not used, video: symmetric); deck: soles 1.535 m down to y -0.40 (v0 deck
#   ended at y -0.03), climbing face at x -0.22 (toe ends of the feet planted on it); exit: soles 0.18 m at
#   x 0.14..1.08, y -1.73..-0.66 (25 trials) = a low step.
_FB = "planted feet (funbox, video TiaoKeng-1_5m)"
PATCH["PitDropClimb-Small"] = dict(
    add=[_box("funbox_top", -2.80, -2.15, -0.47, 0.45, 0.81, _FB),
         _board("funbox_side_a1", (-1.00, 0.0), (-0.60, 0.45), -2.80, -2.15, _FB),
         _board("funbox_side_a2", (-0.60, 0.45), (-0.47, 0.81), -2.80, -2.15, _FB),
         _board("funbox_side_b2", (0.45, 0.81), (0.58, 0.45), -2.80, -2.15, _FB + ", mirrored"),
         _board("funbox_side_b1", (0.58, 0.45), (0.98, 0.0), -2.80, -2.15, _FB + ", mirrored")],
    note="funbox (top 0.81, concave sides). ")
FIXED_TOP_PDC = {"wall_deck", "funbox_top", "exit_step"}
# PitDropClimb-Large (V3 TiaoKeng-2m): side-ladder feet reach y -1.11 (rungs extended to y -1.15; rung heights match
# v0 within 2 cm); deck top kept 2.00 m (feet 1.9-2.05, hands / knees rest at 1.96 -> a higher wall cap and a lower
# deck cannot be separated from the data); deck corner extended to y -0.85 for x > -2.15 (feet 2.0 m); a 1.46 m step
# behind it (x -2.82..-2.38, y -1.05..-0.62, 7 trials) and a 0.20 m exit step (x -3.3..-2.4, y -2.4..-1.35, 15 trials).
PATCH["PitDropClimb-Large"] = dict(
    replace={**{f"rung{i}": dict(name=f"rung{i}", type="cap", a=[1.1, -1.15, z], b=[1.1, -0.4, z], r=0.016, source="v0 rung, extended to the planted feet")
                for i, z in enumerate([0.22, 0.465, 0.71, 0.955, 1.2, 1.445])},
             "wall_deck": _box("wall_deck", -2.90, -1.93, -0.62, 0.65, 1.96, "v0 deck; climbing face at the toe ends of the feet planted on it (x -1.93), top at the hands / knees resting on it (1.96)")},
    add=[_box("deck_corner", -2.15, -1.93, -0.85, -0.62, 1.96, "planted feet on the deck"),
         _box("deck_lip", -2.00, -1.57, -0.74, 0.44, 2.04, "feet planted at 2.04 m out to x -1.57 (18 trials): overhanging top board", bottom=1.99)],
    note="side-ladder rungs extended, deck corner. ")
# OverheadLadder-Small (V3 YunTi-Xiao1/2): end frames carry cross bars used as steps (near frame x 2.30: soles 1.17 and
# 1.73 m, 31 trials; far frame x 5.32: 1.33 and 1.73 m, 19 trials); route 2 starts from a small cart under the ladder
# (soles 0.18 m, 22 trials) whose position varies (x 2.83..4.78) -> one low block over all observed positions.
_bar = lambda n, x, top: dict(name=n, type="cap", a=[x, -0.22, round(top - 0.02, 3)], b=[x, 0.68, round(top - 0.02, 3)], r=0.02,
                              source="planted feet on the end-frame bar")
PATCH["OverheadLadder-Small"] = dict(
    add=[_bar("near_bar_lo", 2.30, 1.17), _bar("near_bar_hi", 2.30, 1.73), _bar("far_bar_lo", 5.32, 1.33), _bar("far_bar_hi", 5.32, 1.73)],
    note="end-frame step bars (the route-2 cart moves between trials: not modelled). ")
# WindowPassThrough: 11 trials plant a foot ~0.18 m just in front of the frame (x -0.39..-0.18), but most feet over that
# spot stand on the floor -> not modelled (frame base, unknown).
# tops NOT corrected from the feet: WallClimbOver-Small panel (hands rest at 1.48-1.50 = marks; the 14 trials that stand
# on it plant 5 cm higher, kept as is), BeamTraverse-Small legs (the feet above them are on the beam)
FIXED_TOP = {"WallClimbOver-Small": {"panel"}, "BeamTraverse-Small": {"leg0", "leg1", "leg2", "leg3"},
             "PitDropClimb-Small": FIXED_TOP_PDC, "PitDropClimb-Large": {"wall_deck", "deck_corner", "back_step", "exit_step"},
             "OverheadLadder-Small": {"cart"}}


def plates(survey, task):
    out = []
    for pid, r in sorted(survey.get(task, {}).items(), key=lambda kv: int(kv[0])):
        top = r["lab_y_med"]
        if r["n_trials"] < 3 or top < 0.02:
            continue
        x0, x1 = r["lab_z"]; y0, y1 = r["lab_x"]          # robot-world x = lab Z, y = lab X
        hx = max((x1 - x0) / 2 + PAD, MIN_SIZE / 2); hy = max((y1 - y0) / 2 + PAD, MIN_SIZE / 2)
        out.append(dict(name=f"plate{pid}", type="box", c=[round((x0 + x1) / 2, 4), round((y0 + y1) / 2, 4), round(top / 2, 4)],
                        h=[round(hx, 4), round(hy, 4), round(top / 2, 4)], yaw=0.0, source="force plate (CoP)"))
    return out


def stationary_toes(pdir, task):
    from check_obstacles_human import TOES, V_ST
    d = np.load(os.path.join(pdir, task + ".npz"), allow_pickle=True)
    keys = [str(k) for k in d["keys"]]; ti = [keys.index(k) for k in TOES]
    from check_obstacles_human import planted_feet
    P, who = [], []
    for c in sorted({k.split("/")[0] for k in d.files if k != "keys"}):
        S, M, _ = planted_feet(d[c + "/X"], d[c + "/v"].astype(float), keys, zmin=-1.0)
        if len(S):
            # planted foot -> sole midpoint x, y and the lowest sole sample (= the surface it stands on; 0.00 on the plates)
            P.append(np.c_[M[:, :2], S[:, :, 2].min(1)]); who += [c] * len(S)
    return np.concatenate(P), np.array(who)


def toe_offset(prims, P):
    """median height of stationary toe points above the plate tops (toe joints sit above the surface)."""
    from check_obstacles_human import sdf
    pl = [p for p in prims if p["name"].startswith("plate")]
    if not pl:
        return 0.04
    top = np.array([p["c"][2] + p["h"][2] for p in pl])
    dz = []
    for p, t in zip(pl, top):
        q = np.abs((P[:, :2] - np.array(p["c"][:2]))) <= np.array(p["h"][:2]) - 0.05
        m = q.all(1) & (P[:, 2] > t - 0.05) & (P[:, 2] < t + 0.08)
        dz += list(P[m, 2] - t)
    return float(np.median(dz)) if len(dz) > 30 else 0.04


def correct_tops(prims, P, who, off, log):
    """box tops (yaw only, no pitch) that actors stand on: top = median toe height on it - toe offset."""
    for p in prims:
        if p["type"] != "box" or p.get("pitch") or p.get("roll") or p["name"].startswith("plate") or p.get("fixed_top"):
            continue
        R = None
        c, h = np.array(p["c"]), np.array(p["h"]); top = c[2] + h[2]
        a = np.deg2rad(p.get("yaw", 0.0)); Rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = (P[:, :2] - c[:2]) @ Rz
        marg = np.where(h[:2] < 0.10, 0.06, -0.03)        # thin walls: a foot standing on the top overhangs it
        m = (np.abs(q) <= h[:2] + marg).all(1) & (P[:, 2] > top - 0.15) & (P[:, 2] < top + 0.15)
        if m.sum() < 30 or len(set(who[m])) < 3:
            continue
        new = float(np.median(P[m, 2])) - off
        if new < top - 0.015:          # only lower a top: hands / knees rest on the edges, feet a little above is safer
            p["h"][2] = round((new - (c[2] - h[2])) / 2, 4); p["c"][2] = round((new + (c[2] - h[2])) / 2, 4)
            log.append(f"{p['name']}: top {top:.3f} -> {new:.3f} (standing toes, {len(set(who[m]))} trials)")


def add_supports(prims, P, who, off, ntr, log, body):
    """missing supports: clusters of stationary toes > 0.15 m up and > GAP from every surface, seen in >= 3 trials
    (and >= 10 % of the trials) -> a block from the floor to the fitted surface (flat, or a sloped board when the
    cluster is a plane with a slope > 15 deg).  A block that body points would cross becomes a 0.10 m slab."""
    from check_obstacles_human import sdf, GAP
    from scipy.cluster.hierarchy import fcluster, linkage
    dist = np.min(np.stack([np.abs(sdf(p, P)) for p in prims]), 0) if prims else np.full(len(P), 9.0)
    m = (dist > GAP) & (P[:, 2] > 0.15)
    Q, W = P[m], who[m]
    if len(Q) < 30:
        return
    rng = np.random.default_rng(0)
    if len(Q) > 6000:
        k = rng.choice(len(Q), 6000, replace=False); Q, W = Q[k], W[k]
    lab = fcluster(linkage(Q, "single"), 0.15, "distance")
    k = 0
    for cl in np.unique(lab):
        C, Wc = Q[lab == cl], W[lab == cl]
        nt = len(set(Wc))
        if len(C) < 30 or nt < max(3, 0.1 * ntr):
            continue
        if np.ptp(C[:, 2]) > 0.35 and max(np.ptp(C[:, 0]), np.ptp(C[:, 1])) < 0.35:
            log.append(f"skipped vertical toe cluster (wall face) x {C[:, 0].min():.2f}..{C[:, 0].max():.2f} y {C[:, 1].min():.2f}..{C[:, 1].max():.2f} z {C[:, 2].min():.2f}..{C[:, 2].max():.2f}, {nt} trials")
            continue
        A = np.c_[C[:, 0], C[:, 1], np.ones(len(C))]
        gx, gy, g0 = np.linalg.lstsq(A, C[:, 2], rcond=None)[0]
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        name = f"support{k}"; k += 1
        if slope < 15:
            top = float(np.quantile(C[:, 2], 0.3)) - off
            lo, hi = C[:, :2].min(0) - 0.08, C[:, :2].max(0) + 0.08
            p = dict(name=name, type="box", c=[*np.round((lo + hi) / 2, 4).tolist(), round(top / 2, 4)], h=[*np.round((hi - lo) / 2, 4).tolist(), round(top / 2, 4)],
                     yaw=0.0, source=f"stationary toes, {nt} trials (no other surface within {GAP} m)")
            if (sdf(p, body) < -0.03).sum() > 20:          # people pass below -> slab
                th = min(0.10, top / 2)
                p["c"][2] = round(top - th / 2, 4); p["h"][2] = round(th / 2, 4); p["source"] += ", slab (body passes below)"
            log.append(f"{name}: flat top {top:.3f} x {lo[0]:.2f}..{hi[0]:.2f} y {lo[1]:.2f}..{hi[1]:.2f} ({nt} trials{', slab' if 'slab' in p['source'] else ''})")
        else:
            yaw = np.degrees(np.arctan2(gy, gx))                   # box +x = uphill direction
            u = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))]); v = np.array([-u[1], u[0]])
            s_u, s_v = (C[:, :2] - C[:, :2].mean(0)) @ u, (C[:, :2] - C[:, :2].mean(0)) @ v
            L = np.ptp(s_u) / np.cos(np.radians(slope)) + 0.2; Wd = np.ptp(s_v) + 0.16; th = 0.05
            ctr = np.r_[C[:, :2].mean(0), C[:, 2].mean() - off]
            nrm = np.array([-np.sin(np.radians(slope)) * u[0], -np.sin(np.radians(slope)) * u[1], np.cos(np.radians(slope))])
            ctr = ctr - nrm * th / 2
            p = dict(name=name, type="box", c=np.round(ctr, 4).tolist(), h=[round(L / 2, 4), round(Wd / 2, 4), th / 2], yaw=round(float(yaw), 2), pitch=round(float(slope), 2),
                     source=f"stationary toes on a slope, {nt} trials")
            log.append(f"{name}: slope {slope:.0f} deg toward yaw {yaw:.0f}, centre {np.round(ctr, 2).tolist()} ({nt} trials)")
        prims.append(p)


def body_points(pdir, task, n=80000):
    d = np.load(os.path.join(pdir, task + ".npz"), allow_pickle=True)
    keys = [str(k) for k in d["keys"]]
    skip = {keys.index(k) for k in ("LeftToe", "LeftToeTip", "RightToe", "RightToeTip", "LeftHandTip", "RightHandTip")}
    B = np.concatenate([d[c][:, [j for j in range(len(keys)) if j not in skip]].reshape(-1, 3) for c in d.files if c.endswith("/X")])
    return B[np.random.default_rng(0).choice(len(B), min(n, len(B)), replace=False)]


def build(root, task, survey, pdir=None):
    d = os.path.join(root, "obstacles", task); os.makedirs(d, exist_ok=True)
    v0p, gp = os.path.join(d, "geometry_v0.json"), os.path.join(d, "geometry.json")
    if not os.path.exists(v0p):
        g0 = json.load(open(gp, encoding="utf-8")) if os.path.exists(gp) else dict(task=task, version="v0: none (no obstacle)", primitives=[])
        json.dump(g0, open(v0p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    g = copy.deepcopy(json.load(open(v0p, encoding="utf-8")))
    pr = [p for p in g["primitives"]]
    pt = PATCH.get(task, {})
    pr = [p for p in pr if p["name"] not in pt.get("remove", [])]
    pr = [pt.get("replace", {}).get(p["name"], p) for p in pr]
    if "shift_y" in pt:                      # lateral move of a whole structure (per-point dy(x))
        f = pt["shift_y"]
        for p in pr:
            if p["name"] in pt.get("replace", {}):
                continue
            p = p
            if p["type"] == "box":
                p["c"][1] = round(p["c"][1] + f(p["c"][0]), 4)
            else:
                p["a"][1] = round(p["a"][1] + f(p["a"][0]), 4); p["b"][1] = round(p["b"][1] + f(p["b"][0]), 4)
    pr += pt.get("add", [])
    pl = plates(survey, task)
    pr = pr + pl
    log = []
    if pdir and os.path.exists(os.path.join(pdir, task + ".npz")):
        P, who = stationary_toes(pdir, task)
        off = toe_offset(pr, P)
        log.append(f"sole offset on the plates {off:+.3f} m (calibration of the foot model)")
        for p in pr:
            if p["name"] in FIXED_TOP.get(task, ()):
                p["fixed_top"] = True
        correct_tops(pr, P, who, off, log)
        for p in pr:
            p.pop("fixed_top", None)
        if pt.get("supports"):
            add_supports(pr, P, who, off, len(set(who)), log, body_points(pdir, task))
    g["primitives"] = pr
    g["version"] = "v1: v0 + force plates as raised blocks + data-derived corrections (tools/obstacles_v1.py)"
    g["notes_v1"] = (f"{len(pl)} force plates (top {min(p['h'][2] * 2 for p in pl):.3f}-{max(p['h'][2] * 2 for p in pl):.3f} m). " if pl else "") + pt.get("note", "")
    g["log_v1"] = log
    json.dump(g, open(gp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--points", help="human points dir (obst_points.py) for the data-derived corrections")
    ap.add_argument("--tasks", nargs="*")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    survey = json.load(open(os.path.join(a.root, "obstacles", "plates_cop.json")))
    tasks = a.tasks or sorted(survey)
    for t in tasks:
        g = build(a.root, t, survey, a.points)
        print(t, len(g["primitives"]), "primitives |", g["notes_v1"])
        for l in g["log_v1"]:
            print("    ", l)
