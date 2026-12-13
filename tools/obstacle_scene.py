"""Obstacle geometry (obstacles/<Task>/geometry.json) -> MuJoCo scene (MJCF), at human scale or scaled to a robot.

Frame of geometry.json (= the BVH / mocap lab frame, robot-world axes): x = lab Z (along the course), y = lab X
(lateral), z = up, metres, floor at z = 0.  Primitives:
  box : c (centre), h (half sizes along the box axes), yaw (deg, about z), pitch (deg, about the box y axis,
        + raises the box +x end)
  cap : a, b (segment end points), r (radius)
  "zone": true marks a floor area that is not an obstacle (e.g. the taped pit of GapJumpVault): visual only
The retargeted robot references live in the same frame scaled by s = robot leg / human leg about the origin
(qpos x, y, z = s * lab), so a robot scene = every coordinate and size times s (`scale` below; per clip the s
stored in the reference npz).

  python obstacle_scene.py <workspace root> [--scale S | --robot G1|ZhiXinger|T800] [--tasks ...] [--reference-root <robot-directory container>]
  Reference lookup: Retargeted_Final/<robot> first, legacy Retargeted_<robot> only when the published root is absent.
  -> obstacles/<Task>/scene.xml (human scale) or obstacles/<Task>/scene_<robot>.xml (median s of that task's clips)
"""
import argparse, glob, json, os
import numpy as np


def scale_geometry(g, s):
    out = []
    for p in g["primitives"]:
        q = dict(p)
        if p["type"] == "box":
            q["c"] = [s * v for v in p["c"]]; q["h"] = [s * v for v in p["h"]]
        else:
            q["a"] = [s * v for v in p["a"]]; q["b"] = [s * v for v in p["b"]]; q["r"] = s * p["r"]
        out.append(q)
    return out


def mjcf(prims, name, rgba="0.55 0.45 0.35 1"):
    f = lambda v: " ".join(f"{x:.4f}" for x in v)
    lines = [f'<mujoco model="{name}">', '  <worldbody>',
             '    <geom name="floor" type="plane" size="0 0 0.05" rgba="0.3 0.3 0.3 1"/>']
    for p in prims:
        if p.get("zone"):
            lines.append(f'    <geom name="zone_{p["name"]}" type="box" pos="{f(p["c"])}" size="{f(p["h"])}" '
                         f'euler="{p.get("roll", 0.0):.3f} {-p.get("pitch", 0.0):.3f} {p.get("yaw", 0.0):.3f}" contype="0" conaffinity="0" rgba="0.9 0.2 0.2 0.4"/>')
        elif p["type"] == "box":
            lines.append(f'    <geom name="obst_{p["name"]}" type="box" pos="{f(p["c"])}" size="{f(p["h"])}" '
                         f'euler="{p.get("roll", 0.0):.3f} {-p.get("pitch", 0.0):.3f} {p.get("yaw", 0.0):.3f}" rgba="{rgba}"/>')
        else:
            lines.append(f'    <geom name="obst_{p["name"]}" type="capsule" fromto="{f(list(p["a"]) + list(p["b"]))}" '
                         f'size="{p["r"]:.4f}" rgba="{rgba}"/>')
    lines += ['  </worldbody>', '</mujoco>', '']
    return "\n".join(lines)


def reference_directory(root, robot, reference_root=None):
    """Explicit shared reference root > published layout > legacy layout.

    --reference-root contains per-robot directories, e.g. <reference-root>/G1/Dynamic.
    An existing published root is treated as authoritative; an incomplete published
    robot is an error rather than silently mixing in a legacy trajectory version.
    """
    shared = reference_root or os.path.join(root, "Retargeted_Release2")
    if reference_root is not None or os.path.isdir(shared):
        selected = os.path.join(shared, robot)
        if not os.path.isdir(selected):
            raise FileNotFoundError(f"Reference robot directory missing: {selected}")
        return selected
    return os.path.join(root, f"Retargeted_{robot}")


def median_scale(root, robot, task, reference_root=None):
    refs = reference_directory(root, robot, reference_root)
    dynamic = os.path.join(refs, "Dynamic")
    if not os.path.isdir(dynamic):
        raise FileNotFoundError(f"Selected reference Dynamic directory missing: {dynamic}")
    s = []
    for f in glob.glob(os.path.join(dynamic, task, "*.npz")):
        with np.load(f) as z:
            s.append(float(z["scale"]))
    return float(np.median(s)) if s else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--scale", type=float); ap.add_argument("--robot"); ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--reference-root", help="for --robot: root containing <robot>/Dynamic; overrides published/legacy lookup")
    a = ap.parse_args()
    for gf in sorted(glob.glob(os.path.join(a.root, "obstacles", "*", "geometry.json"))):
        task = os.path.basename(os.path.dirname(gf))
        if a.tasks and task not in a.tasks:
            continue
        g = json.load(open(gf, encoding="utf-8"))
        s, tag = 1.0, ""
        if a.scale:
            s, tag = a.scale, f"_s{a.scale:.3f}"
        elif a.robot:
            s, tag = median_scale(a.root, a.robot, task, a.reference_root), f"_{a.robot}"
            if s is None:
                print(task, "no references for", a.robot); continue
        out = os.path.join(os.path.dirname(gf), f"scene{tag}.xml")
        open(out, "w", encoding="utf-8").write(mjcf(scale_geometry(g, s), f"{task}{tag}"))
        print(task, f"s={s:.4f}", out)
