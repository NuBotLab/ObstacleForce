"""Derived Z2_pro model for MuJoCo: floating base, joint-name typos fixed, compiled to MJCF.
Source URDF (unchanged): robots/z2_pro_src/z2_pro_urdf/z2_pro.urdf  ->  robots/z2_pro/z2_pro_float.urdf, z2_pro.xml
  uv run --no-project --python 3.11 --with mujoco python -I tools/make_z2_model.py <workspace root>
"""
import os, re, shutil, sys
import mujoco

root = sys.argv[1]
src = os.path.join(root, "robots", "z2_pro_src", "z2_pro_urdf")
dst = os.path.join(root, "robots", "z2_pro")
os.makedirs(dst, exist_ok=True)
if not os.path.isdir(os.path.join(dst, "meshes")):
    shutil.copytree(os.path.join(src, "meshes"), os.path.join(dst, "meshes"))
u = open(os.path.join(src, "z2_pro.urdf"), encoding="utf-8").read()
u = u.replace('name="L_wrist_yaw_link" type="revolute"', 'name="L_wrist_yaw_joint" type="revolute"')
u = u.replace('name="R_ankle_pitch_link" type="revolute"', 'name="R_ankle_pitch_joint" type="revolute"')
u = re.sub(r'(<robot[^>]*>)', r'''\1
  <mujoco><compiler meshdir="." balanceinertia="true" discardvisual="true" fusestatic="false"/></mujoco>
  <link name="world"/>
  <joint name="floating_base_joint" type="floating"><parent link="world"/><child link="base_link"/></joint>''', u, count=1)
open(os.path.join(dst, "z2_pro_float.urdf"), "w", encoding="utf-8").write(u)
m = mujoco.MjModel.from_xml_path(os.path.join(dst, "z2_pro_float.urdf"))
mujoco.mj_saveLastXML(os.path.join(dst, "z2_pro.xml"), m)
print("nq", m.nq, "nv", m.nv, "nbody", m.nbody, "mass %.2f" % m.body_subtreemass[1], "joints", m.njnt)
