"""Derived ZhiXinger-Lite (Z2 Lite, 29 DOF + Revo2 hands) model for MuJoCo.
Source (unchanged): robots/z2_lite_src/z2_lite_hand_29_20261104_2/assembly_urdf/assembly.urdf
  -> robots/z2_lite/z2_lite_float.urdf, z2_lite.xml
Changes: floating base; the Revo2 finger joints are fixed (the benchmark, like G1 / ZhiXinger-Pro / T800, has no
finger DOF -- the hand is one rigid body in its zero (open) pose); visuals discarded.
  uv run --no-project --python 3.11 --with mujoco python -I tools/make_z2_lite_model.py <workspace root>
"""
import os, re, shutil, sys
import mujoco

root = sys.argv[1]
src = os.path.join(root, "robots", "z2_lite_src", "z2_lite_hand_29_20261104_2", "assembly_urdf")
dst = os.path.join(root, "robots", "z2_lite")
os.makedirs(dst, exist_ok=True)
if not os.path.isdir(os.path.join(dst, "meshes")):
    shutil.copytree(os.path.join(src, "meshes"), os.path.join(dst, "meshes"))
u = open(os.path.join(src, "assembly.urdf"), encoding="utf-8").read()
u = re.sub(r'<joint name="(revo2_[^"]*)" type="revolute"', r'<joint name="\1" type="fixed"', u)
u = re.sub(r'<mujoco>.*?</mujoco>', '', u, flags=re.S)
u = re.sub(r'(<robot[^>]*>)', r'''\1
  <mujoco><compiler meshdir="." balanceinertia="true" discardvisual="true" fusestatic="false"/></mujoco>
  <link name="world"/>
  <joint name="floating_base_joint" type="floating"><parent link="world"/><child link="base_link"/></joint>''', u, count=1)
open(os.path.join(dst, "z2_lite_float.urdf"), "w", encoding="utf-8").write(u)
m = mujoco.MjModel.from_xml_path(os.path.join(dst, "z2_lite_float.urdf"))
mujoco.mj_saveLastXML(os.path.join(dst, "z2_lite.xml"), m)
print("nq", m.nq, "nv", m.nv, "nbody", m.nbody, "mass %.2f" % m.body_subtreemass[1], "joints", m.njnt)
