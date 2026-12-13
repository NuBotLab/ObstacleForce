#!/usr/bin/env python3
"""IJRR supplementary video: one video per benchmark task, all robots side by side (2x2), each panel replays the
final tracking policy's simulation rollout of the SAME human trial in that robot's v2 scene (ObstacleForce benchmark v2:
no force plates, stakes 30x10 cm, P1 bridge, P2 GJV course, BT stiff contact).  Uses render_v2.build_scene.

  RENDER_GL=egl python render_supp_video.py --p3v2 <benchmark work dir> --out <dir> [--tasks ...] [--preview]
Writes <out>/<NN>_<Task>.mp4 (+ .json with the chosen clip and sources) and, without --tasks, <out>/all_tasks.mp4.
"""
from __future__ import annotations
import argparse, glob, json, math, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROBOT_ORDER = ["G1", "ZhiXinger", "ZhiXingerLite", "T800"]
ROBOT_NAME = {"G1": "Unitree G1", "ZhiXinger": "ZhiXinger Pro", "ZhiXingerLite": "ZhiXinger Lite", "T800": "EngineAI T800"}
TASKS = [  # (task, title, {robot: final run id}) -- final protocol of Results_IJRR/benchmark_v2/b2_final_table.md
    ("ThreeStepPoleRun", "Three-Step Pole Run (3PR)",
     {"G1": "G1@s_f", "ZhiXinger": "ZhiXinger@p1_f", "ZhiXingerLite": "ZhiXingerLite@p1_f", "T800": "T800@p1_f"}),
    ("FiveStepPoleRun", "Five-Step Pole Run (5PR)",
     {"G1": "G1@s_f", "ZhiXinger": "ZhiXinger@s_g", "ZhiXingerLite": "ZhiXingerLite@p1_f", "T800": "T800@s_f"}),
    ("CrouchedTraverse", "Crouched Traverse (CT)",
     {"G1": "G1_r2", "ZhiXinger": "ZhiXinger_r2", "ZhiXingerLite": "ZhiXingerLite_r2"}),
    ("BeamTraverse-Large", "Beam Traverse, large (BT-L)",
     {"G1": "G1@k", "ZhiXinger": "ZhiXinger@k_r2", "ZhiXingerLite": "ZhiXingerLite@k_r2", "T800": "T800@k_r2"}),
    ("BeamTraverse-Small", "Beam Traverse, small (BT-S)",
     {"G1": "G1@k", "ZhiXinger": "ZhiXinger@k", "ZhiXingerLite": "ZhiXingerLite@k", "T800": "T800@k_r2"}),
    ("GapJumpVault-Large", "Gap Jump and Vault, large (GJV-L)",
     {"G1": "G1_r2", "ZhiXinger": "ZhiXinger_r2", "ZhiXingerLite": "ZhiXingerLite"}),
    ("GapJumpVault-Small", "Gap Jump and Vault, small (GJV-S)",
     {"G1": "G1", "ZhiXinger": "ZhiXinger_r2", "ZhiXingerLite": "ZhiXingerLite", "T800": "T800_r2"}),
    ("WallClimbOver-Small", "Wall Climb Over, small (WCO-S)",
     {"G1": "G1", "ZhiXinger": "ZhiXinger", "ZhiXingerLite": "ZhiXingerLite"}),
    ("WindowPassThrough", "Window Pass Through (WPT)",
     {"G1": "G1_r2", "ZhiXinger": "ZhiXinger_r2", "ZhiXingerLite": "ZhiXingerLite_r2", "T800": "T800_r2"}),
]
ABSENT = {"CrouchedTraverse": "waist yaw only, cannot crouch forward",
          "GapJumpVault-Large": "no wrist joints for the hand vault",
          "WallClimbOver-Small": "no wrist joints for the hand support"}

W, H, TOP = 1920, 1080, 64           # canvas; title bar height
PW, PH = W // 2, (H - TOP) // 2      # panel 960 x 508
DIST = {"CrouchedTraverse": 4.6, "GapJumpVault-Large": 4.4, "GapJumpVault-Small": 4.2, "BeamTraverse-Large": 4.2,
        "BeamTraverse-Small": 4.2}      # camera distance at robot scale 0.75 (others 3.8)


def build_scene(r2, rv, xml, scene, width, height, mj, np, urdf):
    """render_v2.build_scene with a sky gradient and a directional sun instead of the spot light"""
    spec = mj.MjSpec.from_file(str(xml))
    if urdf:
        rv.attach_urdf_visuals(spec, spec.compile(), urdf, mj, np)
    tex = spec.add_texture(); tex.name = "supp_sky"; tex.type = mj.mjtTexture.mjTEXTURE_SKYBOX
    tex.builtin = mj.mjtBuiltin.mjBUILTIN_GRADIENT; tex.rgb1 = [0.80, 0.87, 0.95]; tex.rgb2 = [0.98, 0.99, 1.0]
    tex.width = 512; tex.height = 3072
    body = spec.worldbody.add_body(); body.name = "replay_obstacles"
    for q in scene["prims"]:
        g = body.add_geom(); g.name = "replay_obst_" + q["name"]; g.contype = 0; g.conaffinity = 0
        g.rgba = [0.92, 0.35, 0.30, 0.85] if q.get("mat") else ([0.62, 0.48, 0.32, 1.0] if q["name"].startswith("stake") else [0.55, 0.45, 0.35, 1.0])
        g.type = {"box": mj.mjtGeom.mjGEOM_BOX, "capsule": mj.mjtGeom.mjGEOM_CAPSULE, "cylinder": mj.mjtGeom.mjGEOM_CYLINDER}[q["type"]]
        g.size = list(q["size"]); g.pos = list(q["pos"]); g.quat = list(q["quat"])
    ft = spec.add_texture(); ft.name = "supp_floor"; ft.type = mj.mjtTexture.mjTEXTURE_2D
    ft.builtin = mj.mjtBuiltin.mjBUILTIN_CHECKER; ft.rgb1 = [0.80, 0.82, 0.85]; ft.rgb2 = [0.74, 0.76, 0.79]
    ft.width = 256; ft.height = 256
    fm = spec.add_material(); fm.name = "supp_floor"; fm.texrepeat = [1, 1]; fm.texuniform = True
    fm.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "supp_floor"
    floor = spec.worldbody.add_geom(); floor.name = "replay_floor"; floor.type = mj.mjtGeom.mjGEOM_PLANE
    floor.size = [15, 15, 0.1]; floor.material = "supp_floor"
    sun = spec.worldbody.add_light(); sun.name = "supp_sun"; sun.pos = [0, 0, 10]; sun.dir = [0.35, 0.45, -1.0]
    sun.type = mj.mjtLightType.mjLIGHT_DIRECTIONAL; sun.castshadow = False
    sun.diffuse = [0.55, 0.55, 0.55]; sun.ambient = [0.28, 0.28, 0.28]; sun.specular = [0.2, 0.2, 0.2]
    model = spec.compile(); model.vis.global_.offwidth = width; model.vis.global_.offheight = height
    model.vis.quality.shadowsize = 4096; model.vis.quality.offsamples = 4
    model.vis.headlight.ambient[:] = [0.12, 0.12, 0.12]; model.vis.headlight.diffuse[:] = [0.30, 0.30, 0.30]
    model.vis.map.shadowclip = 0.4
    for i in range(model.nlight):   # robot MJCFs bring their own spot lights (G1): keep only the sun
        if mj.mj_id2name(model, mj.mjtObj.mjOBJ_LIGHT, i) != "supp_sun":
            model.light_active[i] = 0
    return model


def resolve(p3v2, task, rid):
    """summary.json dir of one final run (q/results first, then work/rollouts_v2)."""
    hits = glob.glob(f"{p3v2}/q/results/{task}_{rid}/rollouts_v2/{task}/*/summary.json") or \
        glob.glob(f"{p3v2}/work/rollouts_v2/{task}_{rid}/{task}/*/summary.json")
    assert len(hits) == 1, (task, rid, hits)
    return Path(hits[0]).parent


def pick_clip(task, dirs, root):
    """{robot: clip}: one trial that succeeds on as many robots as possible (prefer subjects A/B, then the smallest
    worst-case path deviation); a robot that fails on it shows its own successful trial instead (hard cases, 5PR)."""
    summ = {r: {c["clip"]: c for c in json.loads((d / "summary.json").read_text())["clips"]} for r, d in dirs.items()}
    need = {"ThreeStepPoleRun": 3, "FiveStepPoleRun": 5}.get(task, 0)   # 5PR_011_B has only 3 stakes in its scene
    def full(r, k):
        if not need:
            return True
        sc = json.loads((root / "motions_v2" / dirs[r].name / task / f"{k}_scene.json").read_text())
        return len(sc.get("stakes") or []) == need
    ok = {r: {k for k, c in s.items() if c["success"] and full(r, k)} for r, s in summ.items()}
    assert all(ok.values()), task
    dev = lambda r, k: float(summ[r][k].get("path_dev_m", 0.0) or 0.0)
    def key(clip):
        on = [r for r in ok if clip in ok[r]]
        return (-len(on), clip.rsplit("_", 1)[1] not in ("A", "B"), max(dev(r, clip) for r in on), clip)
    main_clip = sorted(set().union(*ok.values()), key=key)[0]
    clips = {}
    for r in dirs:
        clips[r] = main_clip if main_clip in ok[r] else sorted(
            ok[r], key=lambda k: (k.rsplit("_", 1)[1] != main_clip.rsplit("_", 1)[1], dev(r, k), k))[0]
    return main_clip, clips, len(set.intersection(*ok.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p3v2", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="*"); ap.add_argument("--clip", help="force a clip id (single task only)")
    ap.add_argument("--fps", type=float, default=30.0); ap.add_argument("--preview", action="store_true",
                                                                       help="only write first/middle/last PNG")
    args = ap.parse_args()
    if os.environ.get("RENDER_GL") == "egl":
        os.environ.update(MUJOCO_GL="egl", OMP_NUM_THREADS="1")
    import numpy as np
    import mujoco as mj
    from PIL import Image, ImageDraw, ImageFont
    import render_v2 as r2
    import render_rollout_video as rv
    rv.ROBOTS.update(r2.ROBOTS)
    font = rv.font_file(None)
    fT = ImageFont.truetype(font, 30) if font else ImageFont.load_default()
    fL = ImageFont.truetype(font, 26) if font else ImageFont.load_default()
    fS = ImageFont.truetype(font, 20) if font else ImageFont.load_default()
    root = Path(args.p3v2); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    made = []
    jobs = []   # (stem, task, title, subtitle, {robot: dict(rollout, scene, end, label, failed)}, absent reason, meta)
    for n, (task, title, runs) in enumerate(TASKS, 1):
        if args.tasks and task not in args.tasks:
            continue
        dirs = {r: resolve(root, task, rid) for r, rid in runs.items()}
        clip, clips, n_common = pick_clip(task, dirs, root)
        if args.clip:
            clip = args.clip; clips = {r: clip for r in dirs}
        same = len(set(clips.values())) == 1
        spec = {}
        for r, d in dirs.items():
            z = np.load(d / f"{clips[r]}_rollout.npz")
            spec[r] = dict(z=z, end=len(z["root_pos"]), failed=False,
                           scene=json.loads((root / "motions_v2" / d.name / task / f"{clips[r]}_scene.json").read_text()),
                           label=ROBOT_NAME[r] + ("" if same else f"  (trial {clips[r].rsplit('_', 2)[1]})"))
        sub = (f"Same human trial ({clip.rsplit('_', 2)[1]}) on every robot" if same else
               "Same human trial where the policy succeeds, otherwise another trial") + " · tracking policies in simulation"
        jobs.append((f"{n:02d}_{task}", task, title, sub, spec, ABSENT.get(task, ""),
                     dict(task=task, clip=clip, clips=clips, n_clips_success_on_all=n_common,
                          sources={r: str(d) for r, d in dirs.items()})))
    for n, (task, title) in enumerate(FAIL_TASKS, len(TASKS) + 1):
        if args.tasks and task not in args.tasks:
            continue
        src = root / "supp_video" / "hand_src"
        clip = json.loads((src / "chosen.json").read_text())[task]
        geo = json.loads((root / "obstacles" / task / "geometry.json").read_text())
        spec, meta = {}, {}
        for r in ("G1", "ZhiXinger", "ZhiXingerLite"):
            d = src / task / r
            z = np.load(d / f"{clip}_rollout.npz"); m = np.load(d / f"{clip}_motion.npz")
            row = [c for c in json.loads((d / "summary.json").read_text())["clips"] if c["clip"] == clip][0]
            assert not row["success"] and int(z["fail_step"]) == row["fail_step"] > 0
            drops = np.flatnonzero(np.diff(z["ref_step"]) < 0)          # automatic reset after the failure
            end = min(int(drops[0] + 1) if len(drops) else len(z["root_pos"]), int(z["fail_step"]))
            scale = float(np.array(m["scale"]).reshape(-1)[0])
            rp = np.array(z["root_pos"])[:end]
            spec[r] = dict(z=z, end=end, failed=True, label=ROBOT_NAME[r],
                           scene=geo_scene(geo, scale, rp[-1, :2] - rp[0, :2], mj, np))
            meta[r] = dict(checkpoint=json.loads((d / "summary.json").read_text())["checkpoint"],
                           source=(d / "source.txt").read_text().strip(), fail_step=row["fail_step"],
                           clip_steps=row["clip_steps"])
        sub = f"Not learned: 0 % success on every robot · same human trial ({clip.rsplit('_', 2)[1]}) · earlier training runs"
        jobs.append((f"{n:02d}_{task}", task, title, sub, spec, "no wrist joints for the hand support",
                     dict(task=task, clip=clip, unsolved=True, panels=meta)))

    opt = mj.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    for stem, task, title, sub, spec, absent, meta in jobs:
        panels = {}
        for r, s in spec.items():
            z, scene = s["z"], s["scene"]
            xml = rv.model_path(root.resolve(), r, None)
            urdf = xml.with_name(xml.name.replace("_mjlab.xml", "_float.urdf")) if r != "G1" else None
            urdf = urdf if urdf is not None and urdf.is_file() else None
            model = build_scene(r2, rv, xml, scene, PW, PH, mj, np, urdf)
            _, addr, _ = rv.joint_layout(model, mj)
            cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
            tr = scene.get("info", {}).get("travel") or [1.0, 0.0]
            cam.azimuth = math.degrees(math.atan2(tr[1], tr[0])) + 90.0; cam.elevation = -16.0
            cam.distance = DIST.get(task, 3.8) * float(scene.get("scale", 0.75)) / 0.75
            e = s["end"]
            panels[r] = dict(model=model, data=mj.MjData(model), cam=cam, addr=addr, rp=np.array(z["root_pos"])[:e],
                             rq=np.array(z["root_quat"])[:e], jp=np.array(z["joint_pos"])[:e],
                             fps=float(np.array(z["fps"]).reshape(-1)[0]), ren=mj.Renderer(model, height=PH, width=PW),
                             scale=scene.get("scale"), label=s["label"], failed=s["failed"])
        dur = max(len(p["rp"]) / p["fps"] for p in panels.values()) + (1.5 if any(s["failed"] for s in spec.values()) else 0)
        nfr = int(math.ceil(dur * args.fps))
        canvas0 = Image.new("RGB", (W, H), (24, 28, 36)); d0 = ImageDraw.Draw(canvas0)
        d0.text((24, 14), title, font=fT, fill=(245, 248, 252))
        d0.text((W - 150, 20), sub, font=fS, fill=(200, 210, 222), anchor="ra")
        for i, r in enumerate(ROBOT_ORDER):
            if r in panels:
                continue
            x0, y0 = (i % 2) * PW, TOP + (i // 2) * PH
            d0.rectangle((x0, y0, x0 + PW - 1, y0 + PH - 1), fill=(48, 52, 60))
            d0.text((x0 + PW // 2, y0 + PH // 2 - 22), ROBOT_NAME[r], font=fL, fill=(225, 230, 238), anchor="mm")
            d0.text((x0 + PW // 2, y0 + PH // 2 + 18), "not included: " + absent, font=fS, fill=(185, 192, 202), anchor="mm")
        base = np.asarray(canvas0).copy()
        frames = [0, nfr // 2, nfr - 1] if args.preview else range(nfr)
        proc = None
        if not args.preview:
            cmd = [rv.ffmpeg_exe(None), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                   "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                   str(out / f"{stem}.mp4")]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for k in frames:
            t = k / args.fps
            img = base.copy()
            over = {}
            for i, r in enumerate(ROBOT_ORDER):
                if r not in panels:
                    continue
                p = panels[r]; jr = int(round(t * p["fps"])); j = min(jr, len(p["rp"]) - 1)
                over[r] = p["failed"] and jr >= len(p["rp"]) - 1
                p["data"].qpos[:3] = p["rp"][j]; p["data"].qpos[3:7] = p["rq"][j] / np.linalg.norm(p["rq"][j])
                p["data"].qpos[p["addr"]] = p["jp"][j]
                mj.mj_forward(p["model"], p["data"])
                p["cam"].lookat[:] = [p["rp"][j][0], p["rp"][j][1], 0.55 * float(p["scale"] or 0.75) / 0.75]
                p["ren"].update_scene(p["data"], camera=p["cam"], scene_option=opt)
                x0, y0 = (i % 2) * PW, TOP + (i // 2) * PH
                img[y0:y0 + PH, x0:x0 + PW] = p["ren"].render()
            im = Image.fromarray(img); dr = ImageDraw.Draw(im, "RGBA")
            for i, r in enumerate(ROBOT_ORDER):
                if r in panels:
                    x0, y0 = (i % 2) * PW, TOP + (i // 2) * PH
                    lab = panels[r]["label"]
                    dr.rectangle((x0 + 12, y0 + 12, x0 + 22 + int(dr.textlength(lab, font=fL)), y0 + 50),
                                 fill=(15, 20, 28, 190))
                    dr.text((x0 + 17, y0 + 15), lab, font=fL, fill=(245, 248, 252))
                    if over.get(r):
                        dr.rectangle((x0 + 2, y0 + 2, x0 + PW - 3, y0 + PH - 3), outline=(200, 30, 30, 255), width=5)
                        tw = int(dr.textlength("FAILED (episode terminated)", font=fL))
                        dr.rectangle((x0 + PW // 2 - tw // 2 - 12, y0 + PH - 62, x0 + PW // 2 + tw // 2 + 12, y0 + PH - 20),
                                     fill=(200, 30, 30, 230))
                        dr.text((x0 + PW // 2, y0 + PH - 41), "FAILED (episode terminated)", font=fL,
                                fill=(255, 255, 255), anchor="mm")
            dr.text((W - 24, 20), f"t = {t:4.1f} s", font=fS, fill=(200, 210, 222), anchor="ra")
            if args.preview:
                im.save(out / f"{stem}.{['first', 'middle', 'last'][list(frames).index(k)]}.png")
            else:
                proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
        if proc:
            proc.stdin.close(); proc.wait()
            made.append(out / f"{stem}.mp4")
        for p in panels.values():
            p["ren"].close()
        meta["duration_s"] = round(dur, 2)
        (out / f"{stem}.json").write_text(json.dumps(meta, indent=1))
        print(stem, meta["clip"], f"{dur:.1f}s", flush=True)
    if made and not args.tasks:
        lst = out / "concat.txt"; lst.write_text("".join(f"file '{m.name}'\n" for m in made))
        subprocess.run([rv.ffmpeg_exe(None), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-c", "copy", str(out / "all_tasks.mp4")], check=True)
        print("all_tasks.mp4")


FAIL_TASKS = [  # not learned by any robot; replay the earlier (v1h / night, ~15k iterations) policies until they fail
    ("WallClimbOver-Large", "Wall Climb Over, large (WCO-L)"),
    ("PitDropClimb-Small", "Pit Drop and Climb, small (PDC-S)"),
    ("PitDropClimb-Large", "Pit Drop and Climb, large (PDC-L)"),
    ("OverheadLadder-Small", "Overhead Ladder, small (OHL-S)"),
    ("OverheadLadder-Large", "Overhead Ladder, large (OHL-L)"),
]


def geo_scene(geo, scale, travel, mj, np):
    """obstacles/<task>/geometry.json at the motion scale -> render prims (same conversion as
    render_rollout_video.build_scene / p3_multiclip.obstacle_spec_fn)"""
    prims = []
    for p in geo["primitives"]:
        if p.get("zone"):
            continue
        if p["type"] == "box":
            q = np.zeros(4); mj.mju_euler2Quat(q, np.deg2rad([p.get("roll", 0), -p.get("pitch", 0), p.get("yaw", 0)]), "xyz")
            prims.append(dict(name=p["name"], type="box", size=(scale * np.asarray(p["h"])).tolist(),
                              pos=(scale * np.asarray(p["c"])).tolist(), quat=q.tolist()))
        else:
            a, b = scale * np.asarray(p["a"], float), scale * np.asarray(p["b"], float)
            v = b - a; L = float(np.linalg.norm(v)); q = np.zeros(4)
            mj.mju_quatZ2Vec(q, v / L)
            prims.append(dict(name=p["name"], type="capsule", size=[scale * p["r"], L / 2, 0],
                              pos=((a + b) / 2).tolist(), quat=q.tolist()))
    return dict(prims=prims, scale=scale, info=dict(travel=[float(travel[0]), float(travel[1])]))


if __name__ == "__main__":
    main()
