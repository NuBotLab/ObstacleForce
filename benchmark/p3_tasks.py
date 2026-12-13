"""mjlab motion-tracking tasks (public BeyondMimic re-implementation, mjlab 1.6.0) for the three robots of the dataset.

The task, rewards, observations, terminations, domain randomisation and PPO settings are mjlab's G1 tracking
defaults unchanged; per robot only what the recipe itself defines per robot is set:
  * actuators: position actuators, armature-based gains as the mjlab G1 recipe (stiffness = armature * (2 pi 10 Hz)^2,
    damping = 2 * 2.0 * armature * 2 pi 10 Hz, action scale 0.25 * effort / stiffness).  ZhiXinger / T800 publish no
    rotor inertias, so armature = 1.45e-4 * effort limit (least-squares fit to the G1 motors: 25 / 88 / 139 N.m ->
    0.0036 / 0.0102 / 0.0251 kg m^2); effort limits from the URDFs.
  * collisions: every robot geom against the terrain / obstacles, no self-collision for all three robots (the
    ZhiXinger / T800 URDF collision primitives overlap; G1 switched to mjlab's FULL_COLLISION_WITHOUT_SELF so the
    three are treated alike); contact buffer nconmax 64.
  * tracked bodies (the 14 of the G1 recipe, same anatomical choice), anchor = torso, end effectors = ankles + wrists,
    foot geoms (friction randomisation), torso (COM randomisation), self-collision sensor on the pelvis subtree.
Tasks: P3-Tracking-Flat-<robot> (flat ground).

  python train_p3.py P3-Tracking-Flat-T800 --env.commands.motion.motion-file <motion.npz> --env.scene.num-envs 4096
"""
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import FULL_COLLISION_WITHOUT_SELF
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.spec_config import CollisionCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.envs import mdp as mjlab_mdp

# dataset root (robot models and obstacles in the layout of the release)
P3 = os.environ.get("OBSTACLEFORCE_DATA") or os.environ.get("P3_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NAT = 10 * 2.0 * 3.1415926535
ZETA = 2.0
ARM_PER_NM = 1.45e-4
NCONMAX = 160     # contacts per world (G1 default 35; robot on ladders / platforms with hands and feet needs more)
NJMAX = 800       # constraint rows per world (G1 default 250)

ROBOT = {
    "ZhiXinger": dict(
        xml="robots/ZhiXinger/model/z2_pro_mjlab.xml", urdf="robots/ZhiXinger/model/z2_pro_float.urdf", pelvis="base_link", torso="waist_roll_link",
        bodies=("base_link", "L_hip_roll_link", "L_knee_link", "L_ankle_roll_link", "R_hip_roll_link", "R_knee_link", "R_ankle_roll_link",
                "waist_roll_link", "L_shoulder_roll_link", "L_elbow_link", "L_wrist_yaw_link", "R_shoulder_roll_link", "R_elbow_link", "R_wrist_yaw_link"),
        ee=("L_ankle_roll_link", "R_ankle_roll_link", "L_wrist_yaw_link", "R_wrist_yaw_link")),
    "ZhiXingerLite": dict(
        xml="robots/ZhiXingerLite/model/z2_lite_mjlab.xml", urdf="robots/ZhiXingerLite/model/z2_lite_float.urdf", pelvis="base_link", torso="waist_roll_link",
        bodies=("base_link", "L_hip_roll_link", "L_knee_link", "L_ankle_roll_link", "R_hip_roll_link", "R_knee_link", "R_ankle_roll_link",
                "waist_roll_link", "L_shoulder_roll_link", "L_elbow_link", "L_wrist_yaw_link", "R_shoulder_roll_link", "R_elbow_link", "R_wrist_yaw_link"),
        ee=("L_ankle_roll_link", "R_ankle_roll_link", "L_wrist_yaw_link", "R_wrist_yaw_link")),
    "T800": dict(
        xml="robots/T800/model/t800_mjlab.xml", urdf="robots/T800/model/t800_float.urdf", pelvis="LINK_BASE", torso="LINK_WAIST_YAW",
        bodies=("LINK_BASE", "LINK_HIP_ROLL_L", "LINK_KNEE_PITCH_L", "LINK_ANKLE_ROLL_L", "LINK_HIP_ROLL_R", "LINK_KNEE_PITCH_R", "LINK_ANKLE_ROLL_R",
                "LINK_WAIST_YAW", "LINK_SHOULDER_ROLL_L", "LINK_ELBOW_PITCH_L", "LINK_WRIST_END_L", "LINK_SHOULDER_ROLL_R", "LINK_ELBOW_PITCH_R", "LINK_WRIST_END_R"),
        ee=("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R", "LINK_WRIST_END_L", "LINK_WRIST_END_R")),
}
FOOT = r"^(left|right)_foot_collision$"


# the ZhiXinger / Lite / T800 foot collision boxes are only 2 cm thick.  Landing hard on a beam / stake /
# box (soft contacts, 1-2 m/s) the box sinks > half way into the obstacle, the box-box contact normal flips and the
# foot stays INSIDE the obstacle (penetration audit: BT 4-12 cm).  P3_FOOT_HALF=<h> makes every thinner foot box h
# half-thick, grown UPWARD (the sole stays where it is; floor contact, standing height and references unchanged).
FOOT_HALF = float(os.environ.get("P3_FOOT_HALF", "0"))


def _robot_spec(xml):
    sp = mujoco.MjSpec.from_file(xml)
    if FOOT_HALF > 0:
        for g in sp.geoms:
            if (g.name or "").endswith("foot_collision") and g.type == mujoco.mjtGeom.mjGEOM_BOX and g.size[2] < FOOT_HALF:
                R = np.zeros(9); q = np.asarray(g.quat, float); mujoco.mju_quat2Mat(R, q / np.linalg.norm(q))
                g.pos = np.asarray(g.pos, float) + R.reshape(3, 3)[:, 2] * (FOOT_HALF - g.size[2])
                g.size = [g.size[0], g.size[1], FOOT_HALF]
    return sp
# hook end-effector variants (the real ladder hook of a Unitree G1, robots/hook/hook10-19.STEP, benchmark/hook_geom.py):
# same robots, hand collision geoms -> hook; motions of the base robot (motions_v1/<X>Hook -> <X>); OverheadLadder only.
# ZhiXingerHook: robots/z2_pro/z2_pro_hook_mjlab.xml (benchmark/make_hook_model.py); G1Hook: mjlab's G1 spec + hook_spec
ROBOT["ZhiXingerHook"] = dict(ROBOT["ZhiXinger"], xml="robots/z2_pro/z2_pro_hook_mjlab.xml")
ROBOT["ZhiXingerLiteHook"] = dict(ROBOT["ZhiXingerLite"], xml="robots/z2_lite/z2_lite_hook_mjlab.xml")   # HOOK_TASKS = ("OverheadLadder-Large", "OverheadLadder-Small")
HOOK_ROBOTS = ()   # hook end-effector variants (robots with a ladder hook) are not part of the released benchmark


def efforts(urdf):
    out = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        lim = j.find("limit")
        if j.get("type") in ("revolute", "continuous") and lim is not None and lim.get("effort"):
            out[j.get("name")] = float(lim.get("effort"))
    return out


def robot_cfg(rb):
    c = ROBOT[rb]
    xml = os.path.join(P3, c["xml"])
    eff = efforts(os.path.join(P3, c["urdf"]))
    m = mujoco.MjModel.from_xml_path(xml)
    joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
    groups = {}
    for j in joints:
        groups.setdefault(eff[j], []).append(j)
    acts, scale = [], {}
    for e, names in sorted(groups.items()):
        arm = ARM_PER_NM * e
        kp, kd = arm * NAT ** 2, 2.0 * ZETA * arm * NAT
        acts.append(BuiltinPositionActuatorCfg(target_names_expr=tuple(f"^{n}$" for n in names), stiffness=kp, damping=kd,
                                               effort_limit=e, armature=arm))
        for n in names:
            scale[f"^{n}$"] = 0.25 * e / kp
    # standing start: zero joint angles, base height so that the soles touch the floor
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    zmin = min(d.geom_xpos[g][2] - m.geom_size[g][2] for g in range(m.ngeom)
               if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").endswith("foot_collision"))
    z0 = float(d.qpos[2] - zmin + 0.005)
    init = EntityCfg.InitialStateCfg(pos=(0, 0, z0), joint_pos={".*": 0.0}, joint_vel={".*": 0.0})
    # no self-collision (the vendor collision primitives overlap in many poses); every geom collides with the
    # terrain / obstacles; G1 uses mjlab's FULL_COLLISION_WITHOUT_SELF for the same rule
    coll = CollisionCfg(geom_names_expr=(".*_collision",), contype=0, conaffinity=1,
                        condim={FOOT: 3, ".*_collision": 1}, priority={FOOT: 1, ".*": 0}, friction={FOOT: (0.6,)})
    if BODY_FRIC > 0:   # trial: hands / limbs / torso with friction (mjlab's recipe: frictionless except the feet)
        coll = CollisionCfg(geom_names_expr=(".*_collision",), contype=0, conaffinity=1,
                            condim={FOOT: 3, ".*_collision": 3}, priority={FOOT: 1, ".*": 0},
                            friction={FOOT: (0.6,), ".*_collision": (BODY_FRIC,)})
    cfg = EntityCfg(init_state=init, collisions=(coll,), spec_fn=lambda: _robot_spec(xml),
                    articulation=EntityArticulationInfoCfg(actuators=tuple(acts), soft_joint_pos_limit_factor=0.9))
    return cfg, scale


# trial (env P3_BODY_FRIC=<mu>): every robot geom gets friction mu (condim 3) instead of frictionless contacts;
# default 0 = unchanged recipe
BODY_FRIC = float(os.environ.get("P3_BODY_FRIC", "0") or 0)


def _nan_reset(cfg):
    # mjlab's own NaN/Inf termination: a world whose physics state blows up is reset instead of crashing the run
    cfg.terminations["nan"] = TerminationTermCfg(func=mjlab_mdp.nan_detection)
    return cfg


def tracking_env_cfg(rb, play=False):
    if rb == "G1Hook":
        import hook_geom
        cfg = tracking_env_cfg("G1", play=play)
        ent = cfg.scene.entities["robot"]; base_fn = ent.spec_fn
        ent.spec_fn = lambda: hook_geom.hook_spec(base_fn(), "G1")
        return cfg
    if rb == "G1":
        cfg = unitree_g1_flat_tracking_env_cfg(play=play)
        cfg.scene.entities["robot"].collisions = (FULL_COLLISION_WITHOUT_SELF,)
        if BODY_FRIC > 0:   # trial, see robot_cfg
            FT = r"^(left|right)_foot[1-7]_collision$"
            cfg.scene.entities["robot"].collisions = (CollisionCfg(
                geom_names_expr=(".*_collision",), contype=0, conaffinity=1, condim={FT: 3, ".*_collision": 3},
                priority={FT: 1, ".*": 0}, friction={FT: (0.6,), ".*_collision": (BODY_FRIC,)}),)
        cfg.sim.nconmax = NCONMAX; cfg.sim.njmax = NJMAX
        return _nan_reset(cfg)
    c = ROBOT[rb]
    cfg = make_tracking_env_cfg()
    ent, scale = robot_cfg(rb)
    cfg.scene.entities = {"robot": ent}
    cfg.scene.sensors = (ContactSensorCfg(name="self_collision",
                                          primary=ContactMatch(mode="subtree", pattern=c["pelvis"], entity="robot"),
                                          secondary=ContactMatch(mode="subtree", pattern=c["pelvis"], entity="robot"),
                                          fields=("found", "force"), reduce="none", num_slots=1, history_length=4),)
    act = cfg.actions["joint_pos"]; assert isinstance(act, JointPositionActionCfg)
    act.scale = scale
    mc = cfg.commands["motion"]; assert isinstance(mc, MotionCommandCfg)
    mc.anchor_body_name = c["torso"]; mc.body_names = c["bodies"]
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT
    cfg.events["base_com"].params["asset_cfg"].body_names = (c["torso"],)
    cfg.terminations["ee_body_pos"].params["body_names"] = c["ee"]
    cfg.viewer.body_name = c["torso"]
    cfg.sim.nconmax = NCONMAX; cfg.sim.njmax = NJMAX
    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        mc.pose_range = {}; mc.velocity_range = {}; mc.sampling_mode = "start"
    return _nan_reset(cfg)


for _rb in ("G1", "ZhiXinger", "ZhiXingerLite", "T800"):
    _rl = unitree_g1_tracking_ppo_runner_cfg(); _rl.experiment_name = f"p3_tracking_{_rb.lower()}"
    register_mjlab_task(task_id=f"P3-Tracking-Flat-{_rb}", env_cfg=tracking_env_cfg(_rb), play_env_cfg=tracking_env_cfg(_rb, play=True),
                        rl_cfg=_rl, runner_cls=MotionTrackingOnPolicyRunner)


# ----------------------------------------------------------------------------- per-task benchmark (multi-clip + obstacles)
# P3-<Task>-<robot>: all clips of the task (P3_MOTIONS/<robot>/<Task>/*_motion.npz, prepare_motion.py: standing still at
# both ends), the task's obstacles scaled per clip.  Episode length 20 s (clips are 5-30 s; adaptive start sampling).
import dataclasses  # noqa: E402

from mjlab.managers.event_manager import EventTermCfg  # noqa: E402

from p3_multiclip import MultiClipCommandCfg, obstacle_entity_cfg, obstacle_fields  # noqa: E402

TASKS = ("BeamTraverse-Large", "BeamTraverse-Small", "CrouchedTraverse", "FiveStepPoleRun", "GapJumpVault-Large", "GapJumpVault-Small",
         "OverheadLadder-Large", "OverheadLadder-Small", "PitDropClimb-Large", "PitDropClimb-Small", "ThreeStepPoleRun",
         "WallClimbOver-Large", "WallClimbOver-Small", "WindowPassThrough")
MOTIONS = os.environ.get("P3_MOTIONS", os.path.expanduser("~/obstacleforce_work/motions_still"))


def task_env_cfg(rb, task, play=False):
    cfg = tracking_env_cfg(rb, play=play)
    old = cfg.commands["motion"]
    kw = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.init}
    kw["motion_file"] = os.path.join(MOTIONS, rb, task)
    cfg.commands["motion"] = MultiClipCommandCfg(**kw)
    geo = os.path.join(P3, "obstacles", task, os.environ.get("P3_GEO", "geometry.json"))  # env P3_GEO: geometry variant (default unchanged)
    if os.path.exists(geo):
        cfg.scene.entities = {**cfg.scene.entities, "obstacles": obstacle_entity_cfg(geo)}
        cfg.events["obstacle_fields"] = EventTermCfg(func=obstacle_fields, mode="startup", params={})
    if not play:
        cfg.episode_length_s = 20.0
    # trial (env P3_TERM_XY=<m>): also end the episode when the anchor falls behind / ahead of the reference
    # horizontally by more than <m> (mjlab's tracking recipe checks the height only); default off = unchanged recipe
    xy = float(os.environ.get("P3_TERM_XY", "0") or 0)
    if xy > 0:
        cfg.terminations["anchor_xy"] = TerminationTermCfg(func=bad_anchor_xy, params={"command_name": "motion", "threshold": xy})
    return cfg


def bad_anchor_xy(env, command_name: str, threshold: float):
    c = env.command_manager.get_term(command_name)
    return (c.anchor_pos_w[:, :2] - c.robot_anchor_pos_w[:, :2]).norm(dim=-1) > threshold


for _rb in ("G1", "ZhiXinger", "ZhiXingerLite", "T800"):
    for _t in TASKS:
        _rl = unitree_g1_tracking_ppo_runner_cfg(); _rl.experiment_name = f"p3_{_t}_{_rb}"
        register_mjlab_task(task_id=f"P3-{_t}-{_rb}", env_cfg=task_env_cfg(_rb, _t), play_env_cfg=task_env_cfg(_rb, _t, play=True),
                            rl_cfg=_rl, runner_cls=MotionTrackingOnPolicyRunner)

for _rb in HOOK_ROBOTS:
    for _t in HOOK_TASKS:
        _rl = unitree_g1_tracking_ppo_runner_cfg(); _rl.experiment_name = f"p3_{_t}_{_rb}"
        register_mjlab_task(task_id=f"P3-{_t}-{_rb}", env_cfg=task_env_cfg(_rb, _t), play_env_cfg=task_env_cfg(_rb, _t, play=True),
                            rl_cfg=_rl, runner_cls=MotionTrackingOnPolicyRunner)
