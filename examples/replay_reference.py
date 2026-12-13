"""Replay a robot reference in its scaled obstacle scene with the MuJoCo viewer.

  python examples/replay_reference.py <dataset root> G1 GapJumpVault-Small_017_B [--kind Kinematic] [--no-plates]
  python examples/replay_reference.py <dataset root> G1 GapJumpVault-Small_017_B --check   (no viewer: build the
         scene, play every frame and report the lowest sole height and the largest obstacle penetration)
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import obstacleforce as of  # noqa: E402
from obstacleforce.scene import build_model, check_joint_order  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("robot", choices=of.ROBOTS)
    ap.add_argument("clip")
    ap.add_argument("--kind", default="Dynamic", choices=("Dynamic", "Kinematic"))
    ap.add_argument("--no-plates", action="store_true", help="hide the force plates")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    import mujoco

    ds = of.Dataset(a.root)
    ref = ds.reference(a.robot, a.clip, a.kind)
    conf = ds.trial(a.clip).configuration
    m, d = build_model(ds.robot_xml(a.robot), ds.geometry(conf), float(ref["scale"]), plates=not a.no_plates)
    check_joint_order(m, ref["joint_names"])
    Q, fps = ref["qpos"], float(ref["fps"])
    print(f"{a.clip} on {a.robot} ({a.kind}): {len(Q)} frames at {fps:.0f} Hz, scale {float(ref['scale']):.3f}")

    if a.check:
        obst = [i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("obstacle_")]
        robot_geoms = set(np.where(m.geom_bodyid > 0)[0])
        zmin, pen = np.inf, 0.0
        for q in Q:
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            zmin = min(zmin, float(d.xpos[1:, 2].min()))
            for c in d.contact[:d.ncon]:
                if (c.geom1 in obst and c.geom2 in robot_geoms) or (c.geom2 in obst and c.geom1 in robot_geoms):
                    pen = max(pen, -float(c.dist))
        print(f"lowest body origin {zmin:.3f} m, largest obstacle penetration {1000 * pen:.1f} mm")
        return

    import mujoco.viewer

    with mujoco.viewer.launch_passive(m, d) as v:
        t0, i = time.time(), 0
        while v.is_running():
            i = int((time.time() - t0) * fps * a.speed) % len(Q)
            d.qpos[:] = Q[i]
            mujoco.mj_forward(m, d)
            v.sync()
            time.sleep(1.0 / 120)


if __name__ == "__main__":
    main()
