#!/usr/bin/env python3
"""Replay a v2 rollout (rollout_v2.py) in its per-clip v2 scene (<clip>_scene.json: stakes, the earlier stake and bridge courses bridge, the earlier gap-jump-vault course
mat + cuboid, no force plates) with MuJoCo software rendering.  Robot visuals and helpers from render_rollout_video.py.

  python render_v2.py --root <workspace root> --task T --robot R --rollout <clip>_rollout.npz \
      --scene <clip>_scene.json --summary summary.json --output out.mp4 [--camera follow|course]
"""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_rollout_video as rv  # noqa: E402

ROBOTS = dict(rv.ROBOTS)
ABBR = rv.ABBR


def build_scene(xml, scene, width, height, mj, np, urdf=None):
    spec = mj.MjSpec.from_file(str(xml))
    visual = rv.attach_urdf_visuals(spec, spec.compile(), urdf, mj, np) if urdf else dict(mode="native benchmark MJCF display")
    body = spec.worldbody.add_body(); body.name = "replay_obstacles"
    for q in scene["prims"]:
        g = body.add_geom(); g.name = "replay_obst_" + q["name"]; g.contype = 0; g.conaffinity = 0
        g.rgba = [0.92, 0.35, 0.30, 0.85] if q.get("mat") else ([0.62, 0.48, 0.32, 1.0] if q["name"].startswith("stake") else [0.55, 0.45, 0.35, 1.0])
        g.type = {"box": mj.mjtGeom.mjGEOM_BOX, "capsule": mj.mjtGeom.mjGEOM_CAPSULE, "cylinder": mj.mjtGeom.mjGEOM_CYLINDER}[q["type"]]
        g.size = list(q["size"]); g.pos = list(q["pos"]); g.quat = list(q["quat"])
    floor = spec.worldbody.add_geom(); floor.name = "replay_floor"; floor.type = mj.mjtGeom.mjGEOM_PLANE
    floor.size = [20, 20, 0.1]; floor.rgba = [0.90, 0.92, 0.94, 1]
    light = spec.worldbody.add_light(); light.name = "replay_key_light"; light.pos = [0, -2, 6]; light.dir = [0, 0, -1]
    light.diffuse = [0.85, 0.85, 0.85]; light.ambient = [0.35, 0.35, 0.35]
    model = spec.compile(); model.vis.global_.offwidth = width; model.vis.global_.offheight = height
    model.vis.quality.shadowsize = 1024; model.vis.quality.offsamples = 0
    model.vis.headlight.ambient[:] = [0.35, 0.35, 0.35]; model.vis.headlight.diffuse[:] = [0.65, 0.65, 0.65]
    return model, visual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True); p.add_argument("--task", required=True); p.add_argument("--robot", required=True)
    p.add_argument("--rollout", type=Path, required=True); p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path); p.add_argument("--visuals", choices=["urdf", "collision"], default="urdf")
    p.add_argument("--width", type=int, default=1280); p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=30.0); p.add_argument("--threads", type=int, default=2)
    p.add_argument("--camera", choices=["follow", "course", "side"], default="follow"); p.add_argument("--distance", type=float, default=4.2)
    p.add_argument("--azimuth", type=float, default=115); p.add_argument("--elevation", type=float, default=-18)
    p.add_argument("--ffmpeg"); p.add_argument("--font", type=Path); p.add_argument("--save-preview", action="store_true")
    args = p.parse_args()
    if os.environ.get("RENDER_GL", "osmesa") == "egl":   # GPU servers without OSMesa; MUJOCO_EGL_DEVICE_ID picks the card
        os.environ.update(MUJOCO_GL="egl", OMP_NUM_THREADS="1")
    else:
        os.environ.update(MUJOCO_GL="osmesa", LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe", LP_NUM_THREADS=str(args.threads),
                          OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    import numpy as np
    import mujoco as mj
    clip = args.rollout.name.removesuffix("_rollout.npz")
    summ = json.loads(args.summary.read_text(encoding="utf-8")); row = [r for r in summ["clips"] if r["clip"] == clip][0]
    scene = json.loads(args.scene.read_text(encoding="utf-8"))
    z = np.load(args.rollout)
    rec = {k: np.array(z[k]) for k in ("root_pos", "root_quat", "joint_pos")}; fps_in = float(z["fps"])
    rv.ROBOTS.update(ROBOTS)
    xml = rv.model_path(args.root.resolve(), args.robot, args.model)
    urdf = xml.with_name(xml.name.replace("_mjlab.xml", "_float.urdf")) if args.robot != "G1" and args.visuals == "urdf" else None
    if urdf is not None and not urdf.is_file():
        urdf = None
    model, visual = build_scene(xml, scene, args.width, args.height, mj, np, urdf)
    _, addr, _ = rv.joint_layout(model, mj)
    assert rec["joint_pos"].shape[1] == len(addr)
    n_ok = sum(r["success"] for r in summ["clips"])
    info = dict(task=args.task, display_robot=ROBOTS[args.robot][0], clip=clip, success=row["success"], summary_success_count=n_ok,
                summary_total_clips=summ["n"], summary_success_rate_exact=n_ok / summ["n"], stored_fps=fps_in,
                protocol="v2 scene: " + ("; ".join(row.get("why", [])) or "task success"))
    data = mj.MjData(model); cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth = args.azimuth; cam.elevation = args.elevation; cam.distance = args.distance
    rp = rec["root_pos"]
    center = (rp.min(0) + rp.max(0)) / 2; center[2] += 0.3
    if args.camera == "course":
        cam.distance = max(args.distance, float(np.linalg.norm(np.ptp(rp, axis=0)) + 1.8) * 1.25)
    if args.camera == "side":   # looks perpendicular to the travel direction (over / around obstacles visible)
        tr = scene.get("info", {}).get("travel") or [1.0, 0.0]
        cam.azimuth = math.degrees(math.atan2(tr[1], tr[0])) + 90.0; cam.elevation = -10.0; cam.distance = max(args.distance, 5.0)
    nfr = int(math.ceil(len(rp) / fps_in * args.fps - 1e-9))
    idx = np.clip(np.floor(np.arange(nfr) * fps_in / args.fps + 0.5).astype(int), 0, len(rp) - 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(args.output.stem + ".partial.mp4")
    cmd = [rv.ffmpeg_exe(args.ffmpeg), "-hide_banner", "-loglevel", "warning", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-threads", str(args.threads), "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(tmp)]
    args.max_frames = None; args.no_overlay = False
    renderer = mj.Renderer(model, height=args.height, width=args.width)
    opt = mj.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    t0 = time.monotonic()
    for k, i in enumerate(idx):
        data.qpos[:3] = rp[i]; data.qpos[3:7] = rec["root_quat"][i] / np.linalg.norm(rec["root_quat"][i]); data.qpos[addr] = rec["joint_pos"][i]
        mj.mj_forward(model, data)
        cam.lookat[:] = rp[i] + np.array([0, 0, 0.3]) if args.camera == "follow" else (
            np.array([rp[i][0], rp[i][1], 0.6]) if args.camera == "side" else center)
        renderer.update_scene(data, camera=cam, scene_option=opt)
        rgb = rv.overlay(renderer.render(), info, int(i), args, np)
        if args.save_preview and k in (0, nfr // 2, nfr - 1):
            from PIL import Image
            Image.fromarray(rgb).save(args.output.with_suffix("." + ("first" if k == 0 else "last" if k == nfr - 1 else "middle") + ".png"))
        proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
    proc.stdin.close(); proc.wait(timeout=120); renderer.close()
    os.replace(tmp, args.output)
    print(json.dumps(dict(output=str(args.output), frames=nfr, seconds=round(time.monotonic() - t0, 1), success=row["success"], visual=visual.get("mode"))))


if __name__ == "__main__":
    main()
