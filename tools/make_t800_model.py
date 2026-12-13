"""Derived EngineAI T800 model for MuJoCo: floating base, mesh paths made relative (.obj instead of
the ROS package .dae), compiled to MJCF.  Source (unchanged): robots/t800_src/.../t800/urdf/serial_t800.urdf
  -> robots/t800/t800_float.urdf, robots/t800/t800.xml, robots/t800/meshes/*.obj
  uv run --no-project --python 3.11 --with mujoco python -I tools/make_t800_model.py <workspace root>
"""
import os, re, shutil, sys
import mujoco

root = sys.argv[1]
src = os.path.join(root, "robots", "t800_src", "engineai_robotics_description-master", "t800")
dst = os.path.join(root, "robots", "t800")
os.makedirs(os.path.join(dst, "meshes"), exist_ok=True)
for f in os.listdir(os.path.join(src, "meshes")):
    if f.lower().endswith(".obj"):
        shutil.copy2(os.path.join(src, "meshes", f), os.path.join(dst, "meshes", f))
u = open(os.path.join(src, "urdf", "serial_t800.urdf"), encoding="utf-8").read()
u = re.sub(r'filename="package://[^"]*/meshes/([^"/]+)\.(dae|DAE|stl|STL|obj)"', r'filename="meshes/\1.obj"', u)
u = re.sub(r'(<robot[^>]*>)', r'''\1
  <mujoco><compiler meshdir="." balanceinertia="true" discardvisual="true" fusestatic="false"/></mujoco>
  <link name="world"/>
  <joint name="floating_base_joint" type="floating"><parent link="world"/><child link="LINK_BASE"/></joint>''', u, count=1)
open(os.path.join(dst, "t800_float.urdf"), "w", encoding="utf-8").write(u)
m = mujoco.MjModel.from_xml_path(os.path.join(dst, "t800_float.urdf"))
mujoco.mj_saveLastXML(os.path.join(dst, "t800.xml"), m)
print("nq", m.nq, "nv", m.nv, "nbody", m.nbody, "mass %.2f" % m.body_subtreemass[1], "joints", m.njnt)
