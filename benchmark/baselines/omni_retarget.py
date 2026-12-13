"""Public baseline: OmniRetarget (interaction-preserving retargeting, arXiv 2509.26633) via the MIT re-implementation
github.com/project-instinct/omniretargeting (commit 6518c36), applied to the dataset with the SAME scale as the
released references (s = robot leg / human leg of the clip) and the task's obstacle geometry as terrain.

Inputs : Human metrics/Data/<Task>/BVH/<clip>.bvh (lafan1-style BVH reader of the package: Y-up cm -> Z-up m, x =
         lab Z, y = lab X, i.e. the frame of the released references), obstacles/<Task>/geometry.json (+ floor).
Mapping: the package's G1 LAFAN1 mapping (pelvis, hips, knees, ankles, toes, shoulders, elbows, wrists, waist),
         the same anatomical choice for ZhiXinger / T800 (their own link names).
Output : Retargeted_<robot>_omni/<Task>/<clip>.npz  (qpos (T, 7+nj) wxyz in OUR joint order, fps, scale,
         joint_names) at 30 fps (the package's per-frame SQP; the human motion is resampled 120 -> 30 fps).

  python omni_retarget.py <workspace root> <omniretargeting repo> --robot G1 [--tasks ...] [--clips ...] [--fps 30]
"""
import argparse, glob, json, os, sys, tempfile, time, traceback
import numpy as np

ROOT_HELP = "workspace root"
MAP = {  # source joint (alternatives) -> robot link, offset in the link frame
    "G1": {"pelvis": "pelvis", "hip": ("left_hip_roll_link", "right_hip_roll_link"), "knee": ("left_knee_link", "right_knee_link"),
           "ankle": ("left_ankle_roll_link", "right_ankle_roll_link"), "ankle_off": 0.03, "toe_off": 0.12,
           "shoulder": ("left_shoulder_roll_link", "right_shoulder_roll_link"), "elbow": ("left_elbow_link", "right_elbow_link"),
           "wrist": ("left_wrist_yaw_link", "right_wrist_yaw_link"), "spine": "waist_roll_link"},
    "ZhiXinger": {"pelvis": "base_link", "hip": ("L_hip_roll_link", "R_hip_roll_link"), "knee": ("L_knee_link", "R_knee_link"),
                  "ankle": ("L_ankle_roll_link", "R_ankle_roll_link"), "ankle_off": 0.048, "toe_off": 0.155,
                  "shoulder": ("L_shoulder_roll_link", "R_shoulder_roll_link"), "elbow": ("L_elbow_link", "R_elbow_link"),
                  "wrist": ("L_wrist_yaw_link", "R_wrist_yaw_link"), "spine": "waist_roll_link"},
    # Z2 Lite = Z2 Pro link names, Lite sole (tools/retarget.py: ankle 0.045 m above the sole, toe 0.13 m)
    "ZhiXingerLite": {"pelvis": "base_link", "hip": ("L_hip_roll_link", "R_hip_roll_link"), "knee": ("L_knee_link", "R_knee_link"),
                      "ankle": ("L_ankle_roll_link", "R_ankle_roll_link"), "ankle_off": 0.045, "toe_off": 0.13,
                      "shoulder": ("L_shoulder_roll_link", "R_shoulder_roll_link"), "elbow": ("L_elbow_link", "R_elbow_link"),
                      "wrist": ("L_wrist_yaw_link", "R_wrist_yaw_link"), "spine": "waist_roll_link"},
    "T800": {"pelvis": "LINK_BASE", "hip": ("LINK_HIP_ROLL_L", "LINK_HIP_ROLL_R"), "knee": ("LINK_KNEE_PITCH_L", "LINK_KNEE_PITCH_R"),
             "ankle": ("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R"), "ankle_off": 0.067, "toe_off": 0.15,
             "shoulder": ("LINK_SHOULDER_ROLL_L", "LINK_SHOULDER_ROLL_R"), "elbow": ("LINK_ELBOW_PITCH_L", "LINK_ELBOW_PITCH_R"),
             "wrist": ("LINK_ELBOW_YAW_L", "LINK_ELBOW_YAW_R"), "spine": "LINK_WAIST_YAW",
             # LINK_WRIST_END_* hang on fixed joints (merged away by the URDF loader) -> parent link + the fixed-joint offset
             "wrist_off": ((0.029436, 0.0124855, -0.13222151), (0.029436, -0.0124855, -0.13222151))},
}
SRC = {"pelvis": ("Hips",), "hipL": ("LeftUpLeg",), "hipR": ("RightUpLeg",), "kneeL": ("LeftLeg",), "kneeR": ("RightLeg",),
       "ankleL": ("LeftFoot",), "ankleR": ("RightFoot",), "toeL": ("LeftToe", "LeftToeBase"), "toeR": ("RightToe", "RightToeBase"),
       "shL": ("LeftArm",), "shR": ("RightArm",), "elL": ("LeftForeArm",), "elR": ("RightForeArm",), "wrL": ("LeftHand",),
       "wrR": ("RightHand",), "spine": ("Spine", "Spine1")}


def urdf_for(root, robot, repo):
    if robot == "G1":
        return os.path.join(repo, "robot_models", "unitree_g1", "g1_29dof_popsicle.urdf")
    src = {"ZhiXinger": os.path.join(root, "robots", "z2_pro", "z2_pro_float.urdf"),
           "ZhiXingerLite": os.path.join(root, "robots", "z2_lite", "z2_lite_float.urdf"), "T800": os.path.join(root, "robots", "t800", "t800_float.urdf")}[robot]
    out = src.replace("_float.urdf", "_omni.urdf")
    if not os.path.exists(out):   # fixed-base copy (the package adds its own floating base)
        import re
        u = open(src, encoding="utf-8").read()
        u = re.sub(r'\s*<link name="world"/>\s*<joint name="floating_base_joint" type="floating">.*?</joint>', "", u, count=1, flags=re.S)
        u = re.sub(r'\s*<mujoco>.*?</mujoco>', "", u, count=1, flags=re.S)
        open(out, "w", encoding="utf-8").write(u)
    return out


def mapping(robot, names):
    m = MAP[robot]
    pick = lambda alts: next((a for a in alts if a in names), None)
    out = {}
    def put(key, link, off=(0.0, 0.0, 0.0)):
        n = pick(SRC[key])
        if n is not None:
            out[n] = {"robot_link": link, "offset": list(off)}
    put("pelvis", m["pelvis"]); put("spine", m["spine"])
    for k, sd in enumerate("LR"):
        put("hip" + sd, m["hip"][k]); put("knee" + sd, m["knee"][k])
        put("ankle" + sd, m["ankle"][k], (0.0, 0.0, m["ankle_off"])); put("toe" + sd, m["ankle"][k], (m["toe_off"], 0.0, 0.0))
        put("sh" + sd, m["shoulder"][k]); put("el" + sd, m["elbow"][k]); put("wr" + sd, m["wrist"][k], m["wrist_off"][k] if "wrist_off" in m else (0.0, 0.0, 0.0))
    return out


def terrain_mesh(root, task, path):
    import trimesh
    parts = [trimesh.creation.box(extents=[40.0, 40.0, 0.1], transform=trimesh.transformations.translation_matrix([0, 0, -0.05]))]
    gp = os.path.join(root, "obstacles", task, "geometry.json")
    if os.path.exists(gp):
        for p in json.load(open(gp, encoding="utf-8"))["primitives"]:
            if p.get("zone"):
                continue
            if p["type"] == "box":
                a, b = np.deg2rad(p.get("yaw", 0.0)), -np.deg2rad(p.get("pitch", 0.0))
                T = trimesh.transformations.euler_matrix(np.deg2rad(p.get("roll", 0.0)), b, a, "rxyz"); T[:3, 3] = p["c"]
                parts.append(trimesh.creation.box(extents=2 * np.array(p["h"]), transform=T))
            else:
                a, b = np.array(p["a"]), np.array(p["b"])
                L = np.linalg.norm(b - a)
                c = trimesh.creation.capsule(height=L, radius=p["r"], count=[12, 12])
                z = np.array([0, 0, 1.0]); d = (b - a) / max(L, 1e-9)
                R = trimesh.geometry.align_vectors(z, d)
                R[:3, 3] = (a + b) / 2
                c.apply_transform(R); parts.append(c)
    trimesh.util.concatenate(parts).export(path)
    return path


def terrain_mesh_scene(scene_json, path):
    """v2 benchmark: the clip's v2 scene (benchmark/p3_scene.py, ROBOT scale, motion frame): no force plates,
    stakes, the earlier stake and bridge courses bridge, the earlier gap-jump-vault course course -- the SAME scene our references are trained in (+ floor)."""
    import trimesh
    sc = json.load(open(scene_json, encoding="utf-8"))
    parts = [trimesh.creation.box(extents=[40.0, 40.0, 0.1], transform=trimesh.transformations.translation_matrix([0, 0, -0.05]))]
    for q in sc["prims"]:
        T = trimesh.transformations.quaternion_matrix(q["quat"]); T[:3, 3] = q["pos"]
        s = np.asarray(q["size"], float)
        if q["type"] == "box":
            m = trimesh.creation.box(extents=2 * s[:3])
        elif q["type"] == "capsule":
            m = trimesh.creation.capsule(height=2 * s[1], radius=s[0], count=[12, 12])
        else:
            m = trimesh.creation.cylinder(radius=s[0], height=2 * s[1], sections=24)
        m.apply_transform(T); parts.append(m)
    trimesh.util.concatenate(parts).export(path)
    return path


def run_clip(root, repo, robot, clip, fps, out_root):
    from omniretargeting.core import OmniRetargeter
    from omniretargeting.data_sources.lafan1 import Lafan1DataSource
    import mujoco
    task = clip.rsplit("_", 2)[0]
    ref = np.load(os.path.join(root, f"Retargeted_{robot}{os.environ.get('OMNI_REF_SUFFIX', '')}", "Dynamic", task, clip + ".npz"))  # env OMNI_REF_SUFFIX (Lite: _v1)
    s = float(ref["scale"]); our_names = [str(x) for x in ref["joint_names"]]
    md = Lafan1DataSource(motion_file=os.path.join(root, "Human metrics", "Data", task, "BVH", clip + ".bvh")).load()
    md = md.resample(fps).scaled(s)
    jm = mapping(robot, md.target_names)
    tmp = tempfile.mkdtemp(prefix="omni_")
    import trimesh
    sdir = os.environ.get("OMNI_SCENE_DIR", "")   # v2 scenes (motions_v2/<robot>/<Task>/<clip>_scene.json)
    if sdir:
        terrain_mesh_scene(os.path.join(sdir, robot, task, clip + "_scene.json"), os.path.join(tmp, "terrain.obj"))
    else:
        terr = terrain_mesh(root, task, os.path.join(tmp, "terrain_human.obj"))
        tm = trimesh.load(terr, force="mesh"); tm.apply_scale(s); tm.export(os.path.join(tmp, "terrain.obj"))
    prof = json.load(open(os.path.join(repo, "robot_models", "unitree_g1", "unitree_g1.json")))
    rcfg = dict(prof["retargeting"])
    ret = OmniRetargeter(robot_urdf_path=urdf_for(root, robot, repo), terrain_mesh_path=os.path.join(tmp, "terrain.obj"), joint_mapping=jm,
                         robot_height=None, source_target_names=md.target_names,
                         base_orientation={"pelvis": "Hips", "left_hip": "LeftUpLeg", "right_hip": "RightUpLeg",
                                           "spine": "Spine1" if "Spine1" in md.target_names else "Spine"},
                         retargeting=rcfg)
    sc, motion = ret.retarget_motion(md, framerate=fps, visualize_trajectory=False, enable_scene_scaling=False)
    jn = list(ret.get_joint_names())
    idx = [jn.index(n) for n in our_names]
    q = np.concatenate([motion[:, :7], motion[:, 7:][:, idx]], 1)
    od = os.path.join(out_root, task); os.makedirs(od, exist_ok=True)
    np.savez_compressed(os.path.join(od, clip + ".npz"), qpos=q, fps=np.array(float(fps)), scale=np.array(s), joint_names=np.array(our_names),
                        source="omniretargeting 6518c36 (project-instinct), G1 profile retargeting settings")
    return len(q)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("repo"); ap.add_argument("--robot", required=True)
    ap.add_argument("--tasks", nargs="*"); ap.add_argument("--clips", nargs="*"); ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out"); ap.add_argument("--shard", default="0/1", help="i/n: process every n-th clip starting at i")
    ap.add_argument("--reverse", action="store_true", help="walk the shard from its end (helper process for a running shard)")
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    out_root = a.out or os.path.join(a.root, f"Retargeted_{a.robot}_omni")
    files = sorted(glob.glob(os.path.join(a.root, f"Retargeted_{a.robot}{os.environ.get('OMNI_REF_SUFFIX', '')}", "Dynamic", "*", "*.npz")))
    clips = [os.path.basename(f)[:-4] for f in files]
    if a.tasks:
        clips = [c for c in clips if c.rsplit("_", 2)[0] in a.tasks]
    if a.clips:
        clips = [c for c in clips if c in a.clips]
    i, n = map(int, a.shard.split("/"))
    clips = clips[i::n]
    if a.reverse:
        clips = clips[::-1]
    for c in clips:
        if os.path.exists(os.path.join(out_root, c.rsplit("_", 2)[0], c + ".npz")):
            continue
        t0 = time.time()
        try:
            T = run_clip(a.root, a.repo, a.robot, c, a.fps, out_root)
            print(json.dumps(dict(robot=a.robot, clip=c, frames=T, sec=round(time.time() - t0))), flush=True)
        except Exception as ex:  # noqa: BLE001
            print(json.dumps(dict(robot=a.robot, clip=c, error=repr(ex), tb=traceback.format_exc()[-500:])), flush=True)
