"""Collision model of the real ladder hook (robots/hook/hook10-19.STEP, SolidWorks 2024;
used on the real Unitree G1 for OverheadLadder).  One 27.3 mm aluminium plate (~0.30 kg): mount flange, straight shank,
C-shaped seat (inner radius 30 mm, band ~12 mm, eccentric outer edge to ~42 mm) ending in a rounded tip (r 9 mm).
Dimensions measured from the STEP (mesh + circle fit): STEP y' runs from the mount (y' = 12.5 mm)
to the hook end (y' = -164 mm), the seat centre is at (y', z') = (-116, -22) mm, the shank at z' = 8..20 mm.

Hook-local frame on the hand body (wrist_yaw link):  u = along the hand axis x (u = mount_x + (12.5 mm - y')),
v = curl side (seat centre on +v), w = plate normal (= the rung direction when hooked).
add_hook(body, mount_x, normal, curl, prefix) adds boxes / a capsule named <prefix>_hook<i>_collision.
"""
import numpy as np
import mujoco

MM = 1e-3
T_HALF = 27.3 / 2 * MM          # plate half thickness (along w)
R_IN, R_OUT = 30.0 * MM, 42.0 * MM
SEAT_YZ = (-116.0, -22.0)       # STEP (y', z') of the seat centre, mm
ARC = (90.0, 252.0, 18.0)       # seat band from the shank (90 deg) round the top to the tip (252 deg), step (deg, STEP y'z' plane)
TIP_YZ, TIP_R = (-128.0, -58.0), 9.0 * MM


def _uv(mount_x, y, z):
    """STEP (y', z') in mm -> hook-local (u, v) in m."""
    return mount_x + (12.5 - y) * MM, -z * MM


def hook_boxes(mount_x):
    """[(kind, centre_uvw, R_cols_in_uvw (3x3), size)] in the hook-local frame."""
    out = []
    I = np.eye(3)
    # mount flange y' -10..12.5, z' -22..20 ; shank y' -120..-10, z' 8..20
    for (y0, y1, z0, z1) in ((-10.0, 12.5, -22.0, 20.0), (-120.0, -10.0, 8.0, 20.0)):
        (ua, va), (ub, vb) = _uv(mount_x, y1, z0), _uv(mount_x, y0, z1)
        out.append(("box", np.array([(ua + ub) / 2, (va + vb) / 2, 0.0]), I, np.array([abs(ub - ua) / 2, abs(vb - va) / 2, T_HALF])))
    uc, vc = _uv(mount_x, *SEAT_YZ)
    rm, rh = (R_IN + R_OUT) / 2, (R_OUT - R_IN) / 2
    a0, a1, da = ARC
    for a in np.arange(a0, a1 - 1e-6, da):
        ph = np.deg2rad(a + da / 2)
        # STEP direction (cos, sin) in (y', z') -> (u, v) direction (-cos, -sin)
        er = np.array([-np.cos(ph), -np.sin(ph), 0.0]); et = np.array([np.sin(ph), -np.cos(ph), 0.0])
        c = np.array([uc, vc, 0.0]) + rm * er
        out.append(("box", c, np.stack([er, et, [0, 0, 1.0]], 1), np.array([rh, rm * np.tan(np.deg2rad(da / 2)) + 0.5 * MM, T_HALF])))
    ut, vt = _uv(mount_x, *TIP_YZ)
    out.append(("cap", np.array([ut, vt, 0.0]), I, np.array([TIP_R, T_HALF, 0.0])))
    return out


def add_hook(body, mount_x, normal, curl, prefix, rgba=(0.75, 0.75, 0.78, 1.0)):
    """Add the hook collision geoms to an MjSpec body (hand frame: x = hand axis; normal, curl unit vectors normal to x)."""
    x = np.array([1.0, 0, 0]); w = np.asarray(normal, float); w = w - (w @ x) * x; w /= np.linalg.norm(w)
    v = np.asarray(curl, float); v = v - (v @ x) * x - (v @ w) * w; v /= np.linalg.norm(v)
    w = np.cross(x, v)                              # right-handed (the plate is symmetric in w, the sign is free)
    B = np.stack([x, v, w], 1)                      # hook-local (u, v, w) -> hand frame
    for i, (kind, c, R, size) in enumerate(hook_boxes(mount_x)):
        g = body.add_geom(); g.name = f"{prefix}_hook{i}_collision"; g.rgba = list(rgba)

        if kind == "box":
            g.pos = list(B @ c); q = np.zeros(4); mujoco.mju_mat2Quat(q, (B @ R).flatten()); g.quat = list(q)
            g.type = mujoco.mjtGeom.mjGEOM_BOX; g.size = list(size)
        else:                                       # capsule along w (the rounded tip)
            a, b = B @ (c - size[1] * np.array([0, 0, 1.0])), B @ (c + size[1] * np.array([0, 0, 1.0]))
            g.type = mujoco.mjtGeom.mjGEOM_CAPSULE; g.fromto = list(a) + list(b); g.size = [size[0], 0, 0]


# mounting: the seat opening faces the palm (a Unitree G1 hook), i.e. the curl side v = palm normal,
# plate normal w = x cross v.  Palm normal in the wrist_yaw frame: G1 -y (left) / +y (right) (mjlab G1 hand mesh: thin
# along y, finger tips at y -0.035 / +0.035); ZhiXinger-Pro: the URDF has no hand mesh -> same convention assumed (zero
# pose: wrist frame = world axes as G1, palms facing the body).  Grip statistics of the references (OverheadLadder-S/L,
# /tmp/p3ana/grip_axis2.py): the reference hand roll is weakly determined (~50 % of the grips within 30 deg of the
# principal rung direction), so the policy has to align the hook with the wrist DOF.
MOUNT = {
    "G1": dict(mount_x=0.0415, hands={
        "left_wrist_yaw_link": dict(normal=(0.0, 0.0, 1.0), curl=(0.0, -1.0, 0.0)),
        "right_wrist_yaw_link": dict(normal=(0.0, 0.0, 1.0), curl=(0.0, 1.0, 0.0))}),
    "ZhiXinger": dict(mount_x=0.03, hands={
        "L_wrist_yaw_link": dict(normal=(0.0, 0.0, 1.0), curl=(0.0, -1.0, 0.0)),
        "R_wrist_yaw_link": dict(normal=(0.0, 0.0, 1.0), curl=(0.0, 1.0, 0.0))}),
}
MOUNT["ZhiXingerLite"] = MOUNT["ZhiXinger"]     # Z2 Lite: same wrist frames as Z2_pro; mount position assumed the same
HAND_GEOMS = {"G1": ("left_hand_collision", "right_hand_collision")}


def hook_spec(spec, robot):
    """Replace the hand collision geoms of a robot spec by the hook (in place); returns the spec."""
    mt = MOUNT[robot]
    for hb, hm in mt["hands"].items():
        b = spec.body(hb)
        for g in list(b.geoms):
            if g.name in HAND_GEOMS.get(robot, ()) or (robot != "G1" and "_collision" in g.name):   # Lite: also *_collision_hand
                spec.delete(g)
        add_hook(b, mt["mount_x"], hm["normal"], hm["curl"], hb)
    return spec
