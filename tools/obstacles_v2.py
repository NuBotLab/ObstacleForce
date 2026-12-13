"""obstacles/<Task>/geometry_v2.json for the v2 RL benchmark scenes (decisions, see benchmark/p3_scene.py).

  * all tasks: no force plates (the plates of the capture stay in geometry.json; the retargeting moves plate stances
    onto the floor, tools/retarget.py RT_PLATES=floor)
  * ThreeStepPoleRun / FiveStepPoleRun: no fixed primitives; the 0.30 x 0.10 m stakes are placed per clip on the robot
    footholds of the plate stances (prepare_motion.py --scene v2)
  * CrouchedTraverse: bridge as deployed in the earlier stake and bridge courses (Deployment_1105 model_bridge policy_meta post_base):
    post / beam positions along the course x s (the robot path is the scaled human path), heights and sizes real
    (beam centre 1.205 m, r 0.075; posts r 0.04 up to the beam underside 1.13 m), floor bars 0.10 wide x 0.04 high,
    0.30 m long at the two inner posts and 0.40 m at the end posts, braces 0.03 m from the bar top (0.10 / 0.15 m off the
    post axis) to the post at 0.10 / 0.15 m; ramp and front leg between their (scaled) floor points and the real beam
  * GapJumpVault-L/S: the earlier gap-jump-vault course course (tkfq/make_course.py + make_wide.py, final unified obstacle): the pit is a
    no-step mat 0.05 m thick (real) between the tape lines (x s, cut back per clip where a reference sole would be in it),
    width 2.0 m x s; the obstacle is a cuboid 0.40 x 1.82 m x s (= 0.306 x 1.40 m at G1 scale 0.77) from the floor
    to the captured top (L 0.95 m, S 0.50 m, x s), centred on the captured obstacle
  * BeamTraverse-L (25 deg ramp variant, geometry_ramp25.json), BeamTraverse-S, WindowPassThrough, WallClimbOver-S:
    geometry without plates

  python obstacles_v2.py <workspace root>
"""
import copy
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OB = os.path.join(root, "obstacles")
VER = "v2: RL benchmark scene without force plates (tools/obstacles_v2.py)"


def load(task, name="geometry.json"):
    return json.load(open(os.path.join(OB, task, name), encoding="utf-8"))


def save(task, g):
    p = os.path.join(OB, task, "geometry_v2.json")
    json.dump(g, open(p, "w", encoding="utf-8"), indent=1)
    print(task, len(g["primitives"]), "primitives ->", p)


def no_plates(task, src="geometry.json", note=""):
    g = load(task, src)
    out = dict(task=task, version=VER, source=src, frame=g.get("frame", ""), notes=(g.get("notes", "") + " " + note).strip(),
               primitives=[p for p in g["primitives"] if not p["name"].startswith("plate")])
    return out


# --- stake tasks: no fixed primitives
for t in ("ThreeStepPoleRun", "FiveStepPoleRun"):
    g = no_plates(t, note="v2: stakes 0.30 m diameter x 0.10 m (the earlier stake and bridge courses) per clip on the plate-stance footholds")
    g["stakes"] = dict(diameter=0.30, height=0.10, source="one per plate stance of the capture, prepare_motion.py --scene v2")
    save(t, g)

# --- other tasks: geometry without plates
for t, src in (("BeamTraverse-Small", "geometry.json"), ("BeamTraverse-Large", "geometry_ramp25.json"),
               ("WindowPassThrough", "geometry.json"), ("WallClimbOver-Small", "geometry.json"),
               ("BeamTraverse-Large", "geometry.json")):
    g = no_plates(t, src)
    if t == "BeamTraverse-Large" and src == "geometry.json":
        json.dump(g, open(os.path.join(OB, t, "geometry_v2_orig_ramp.json"), "w", encoding="utf-8"), indent=1)
        continue
    save(t, g)

# --- CrouchedTraverse: the earlier stake and bridge courses deployed bridge
g0 = load("CrouchedTraverse")
P = {p["name"]: p for p in g0["primitives"]}
BEAM_Z, BEAM_R, POST_R, POST_TOP = 1.205, 0.075, 0.04, 1.13
BAR_W, BAR_H, BRACE_T = 0.10, 0.04, 0.03
MID = dict(bar_len=0.30, brace_d=0.10, brace_h=0.10)
END = dict(bar_len=0.40, brace_d=0.15, brace_h=0.15)
prims = []
b = P["beam"]
prims.append(dict(name="beam", type="cap", a=[b["a"][0], b["a"][1], BEAM_Z], b=[b["b"][0], b["b"][1], BEAM_Z], r=BEAM_R,
                  zreal=True, sreal=True))
posts = sorted([k for k in P if k.startswith("post")], key=lambda k: P[k]["a"][0])
for j, k in enumerate(posts):
    p = P[k]; i = k[4:]
    x, y = p["a"][0], p["a"][1]
    prims.append(dict(name=k, type="cap", a=[x, y, 0.0], b=[x, y, POST_TOP], r=POST_R, zreal=True, sreal=True))
    d = END if j in (0, len(posts) - 1) else MID
    prims.append(dict(name=f"bar{i}", type="box", c=[x, y, BAR_H / 2], h=[BAR_W / 2, d["bar_len"] / 2, BAR_H / 2], yaw=0.0,
                      zreal=True, sreal=True))
    for sgn, tag in ((1.0, "a"), (-1.0, "b")):
        prims.append(dict(name=f"brace{tag}{i}", type="seg", a=[x, y, BAR_H], a_off=[0.0, sgn * d["brace_d"], 0.0],
                          b=[x, y, d["brace_h"]], b_off=[0.0, sgn * POST_R, 0.0], hw=BRACE_T / 2, ht=BRACE_T / 2, zreal=True, sreal=True))
# ramp: v1 box (centre, half length, pitch) -> floor point and top point; front leg as in v1 (top at the beam underside)
import math  # noqa: E402
r = P["ramp"]; ph = math.radians(r["pitch"]); L = r["h"][0]
lo = [r["c"][0] - L * math.cos(ph), r["c"][1], 0.0]
hi = [r["c"][0] + L * math.cos(ph), r["c"][1], r["c"][2] + L * math.sin(ph)]
prims.append(dict(name="ramp", type="seg", a=lo, b=hi, hw=r["h"][1], ht=r["h"][2], zreal=True, sreal=True))
fl = P["front_leg"]
prims.append(dict(name="front_leg", type="cap", a=fl["a"], b=[fl["b"][0], fl["b"][1], POST_TOP], r=fl["r"], zreal=True, sreal=True))
save("CrouchedTraverse", dict(task="CrouchedTraverse", version=VER, source="geometry.json + the earlier stake and bridge courses deployed bridge",
                              notes="the earlier stake and bridge courses Deployment_1105 bridge: beam / posts real height, positions along the course x s, "
                                    "floor bars cut to 0.30 m (inner posts) / 0.40 m (end posts), short braces; no plates",
                              primitives=prims))

# --- GapJumpVault: the earlier gap-jump-vault course course
for t, top in (("GapJumpVault-Large", 0.95), ("GapJumpVault-Small", 0.50)):
    g0 = load(t)
    P = {p["name"]: p for p in g0["primitives"]}
    pit = P["pit_zone"]
    ob = P["block"] if "block" in P else P["bar"]
    prims = [dict(name="mat", type="box", c=[pit["c"][0], pit["c"][1], 0.025], h=[pit["h"][0], 1.0, 0.025], yaw=0.0,
                  zreal=True, mat=True),
             dict(name="obstacle", type="box", c=[ob["c"][0], ob["c"][1], top / 2], h=[0.20, 0.91, top / 2], yaw=0.0)]
    save(t, dict(task=t, version=VER, source="geometry.json + the earlier gap-jump-vault course course",
                 notes=f"the earlier gap-jump-vault course course: no-step mat 0.05 m (real) over the pit between the tape lines (x s, cut back per clip); "
                       f"cuboid obstacle 0.40 x 1.82 m (x s; 0.306 x 1.40 m at G1 scale) up to the captured top {top} m (x s); no plates",
                 primitives=prims))

