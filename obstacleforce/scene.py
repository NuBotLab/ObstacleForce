"""MuJoCo scene of a robot reference: the robot model plus the obstacles of the configuration scaled by the
reference's scale s (requires ``mujoco``).

The robot references and the obstacle geometry share one frame (x along the course, y lateral, z up). The references
are the human motion scaled by s = robot leg / human leg about the origin, so the obstacles are scaled by the same s.
Primitives of geometry.json: box (center c, half sizes h, yaw / pitch / roll in degrees) and cap (capsule from a
to b with radius r). Primitives with ``zone`` (e.g. the taped pit of GapJumpVault) are drawn without collision.
"""
from __future__ import annotations

import numpy as np


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _euler_xyz_quat(rx, ry, rz):
    """Quaternion (w, x, y, z) of MJCF euler="rx ry rz" in degrees with the default intrinsic xyz sequence."""
    q = np.array([1.0, 0, 0, 0])
    for ax, a in zip(range(3), np.deg2rad([rx, ry, rz])):
        e = np.zeros(4)
        e[0] = np.cos(a / 2)
        e[1 + ax] = np.sin(a / 2)
        q = _qmul(q, e)
    return q


def scale_primitives(geometry, s):
    out = []
    for p in geometry["primitives"]:
        q = dict(p)
        if p["type"] == "box":
            q["c"] = [s * v for v in p["c"]]
            q["h"] = [s * v for v in p["h"]]
        else:
            q["a"] = [s * v for v in p["a"]]
            q["b"] = [s * v for v in p["b"]]
            q["r"] = s * p["r"]
        out.append(q)
    return out


def build_model(robot_xml, geometry=None, scale=1.0, plates=True):
    """Compile robot + floor + scaled obstacles. Returns (model, data)."""
    import mujoco

    spec = mujoco.MjSpec.from_file(robot_xml)
    wb = spec.worldbody
    floor = wb.add_geom()
    floor.name, floor.type, floor.size = "floor", mujoco.mjtGeom.mjGEOM_PLANE, [0, 0, 0.05]
    floor.rgba = [0.35, 0.35, 0.35, 1]
    for p in scale_primitives(geometry, scale) if geometry else []:
        if not plates and p["name"].startswith("plate"):
            continue
        g = wb.add_geom()
        g.name = "obstacle_" + p["name"]
        g.rgba = [0.9, 0.3, 0.2, 0.35] if p.get("zone") else [0.62, 0.52, 0.40, 1]
        if p.get("zone"):
            g.contype, g.conaffinity = 0, 0
        if p["type"] == "box":
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos, g.size = p["c"], p["h"]
            g.quat = _euler_xyz_quat(p.get("roll", 0.0), -p.get("pitch", 0.0), p.get("yaw", 0.0))
        else:
            g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            g.fromto = list(p["a"]) + list(p["b"])
            g.size = [p["r"], 0, 0]
    model = spec.compile()
    return model, mujoco.MjData(model)


def check_joint_order(model, joint_names):
    """The reference joints must follow the model joints (after the free joint)."""
    import mujoco

    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, model.njnt)]
    if names != [str(n) for n in joint_names]:
        raise ValueError("joint order of the reference differs from the model")
