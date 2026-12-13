"""mjlab-ready MJCF for ZhiXinger (Z2_pro) and T800 from the retargeting models (robots/<r>/<r>.xml, URDF collision
primitives): every geom named <body>_collision (mjlab CollisionCfg matches by name), the foot meshes replaced by sole
boxes spanning the retargeting sole corners (<side>_foot_collision), a hand capsule where the URDF has none, and the
IMU site + gyro / velocimeter sensors that the mjlab tracking observations read (imu_ang_vel, imu_lin_vel).
No bodies are added or removed: body and joint order stay those of the references.

  uv run --no-project --python 3.11 --with numpy --with scipy --with mujoco --with mink --with "qpsolvers[daqp]"
      python -I benchmark/make_mjlab_models.py <workspace root> [robot ...]
"""
import os, sys
ONLY = sys.argv[2:]    # optional robot names
import mujoco
import numpy as np

root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "tools"))
import retarget as RT  # noqa: E402

OUT = {"ZhiXinger": ("z2_pro", "z2_pro_mjlab.xml"), "ZhiXingerLite": ("z2_lite", "z2_lite_mjlab.xml"), "T800": ("t800", "t800_mjlab.xml")}
# extra hand collision (a, b, r) in the wrist_yaw frame where the URDF hand geom covers only the wrist: Z2 Lite Revo2 hand,
# fingers (fixed, open) reach x = 0.18-0.21 m, the URDF cylinder covers x = 0.05-0.10 m
HAND_EXTRA = {"ZhiXingerLite": ((0.10, 0.0, 0.0), (0.18, 0.0, 0.0), 0.03)}
SOLE_T = 0.02    # sole box thickness (m), bottom face on the sole plane of the retargeting
HAND_R = 0.035

for rb, (d, fn) in OUT.items():
    if ONLY and rb not in ONLY:
        continue
    c = RT.ROBOTS[rb]
    sp = mujoco.MjSpec.from_file(c["xml"])
    m0 = mujoco.MjModel.from_xml_path(c["xml"])
    bodies0 = [mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m0.nbody)]
    feet = {c["ankle"][0]: "left", c["ankle"][1]: "right"}
    hands = {c["hand"][0]: 0, c["hand"][1]: 1}
    seen = {}
    for b in sp.bodies:
        if b.name == "world":
            continue
        for g in list(b.geoms):
            if b.name in feet:
                sp.delete(g)          # foot mesh -> sole box below
                continue
            k = seen.get(b.name, 0); seen[b.name] = k + 1
            g.name = f"{b.name}_collision" + (f"_{k}" if k else "")
        if b.name in feet:
            S = c["sole"]
            lo, hi = S.min(0), S.max(0)
            g = b.add_geom(); g.name = f"{feet[b.name]}_foot_collision"; g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = [(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, SOLE_T / 2]
            g.pos = [(hi[0] + lo[0]) / 2, (hi[1] + lo[1]) / 2, lo[2] + SOLE_T / 2]
            g.rgba = [0.3, 0.3, 0.3, 1]
        if b.name in hands and seen.get(b.name, 0) == 0 and not len(b.geoms):
            p = c["palm"][hands[b.name]]
            g = b.add_geom(); g.name = f"{b.name}_collision"; g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            p = p if np.linalg.norm(p) > 1e-3 else np.array([0.06, 0, 0])
            g.fromto = list(0.4 * p) + list(p)      # starts clear of the forearm geom
            g.size = [HAND_R, 0, 0]
        if b.name in hands and rb in HAND_EXTRA:
            a_, b_, r_ = HAND_EXTRA[rb]
            g = b.add_geom(); g.name = f"{b.name}_collision_hand"; g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            g.fromto = list(a_) + list(b_); g.size = [r_, 0, 0]
    pel = sp.body(c["pelvis"])
    s = pel.add_site(); s.name = "imu"; s.pos = [0, 0, 0]; s.size = [0.01, 0, 0]
    for typ, nm in ((mujoco.mjtSensor.mjSENS_GYRO, "imu_ang_vel"), (mujoco.mjtSensor.mjSENS_VELOCIMETER, "imu_lin_vel")):
        se = sp.add_sensor(); se.name = nm; se.type = typ; se.objtype = mujoco.mjtObj.mjOBJ_SITE; se.objname = "imu"
    m = sp.compile()
    bodies = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
    assert bodies == bodies0, "body order changed"
    out = os.path.join(root, "robots", d, fn)
    open(out, "w", encoding="utf-8").write(sp.to_xml())
    m2 = mujoco.MjModel.from_xml_path(out)
    print(rb, out, "geoms", m2.ngeom, [mujoco.mj_id2name(m2, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(m2.ngeom)])
