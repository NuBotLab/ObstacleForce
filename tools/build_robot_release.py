"""ObstacleForce release, robot side + benchmark.  Run after tools/build_human_release.py.

  python -I -X utf8 tools/build_robot_release.py [--out release_ObstacleForce]

robots/<Robot>/model/                       MJCF / URDF + meshes (G1: BSD-3 notice; T800: source note)
robots/<Robot>/{Kinematic,Dynamic}/<Task>/  release-2 references (Retargeted_Release2), retarget_summary.csv
benchmark/                                  simulation-benchmark references + per-trial scenes (benchmark set,
                                            from NuBot_retargeted/P3_2 retarget_benchmark_v2), protocol.csv, success.csv
Removed trials (FiveStepPoleRun_011_B) are skipped everywhere.  Finally SHA256SUMS.txt over the whole release.
"""
import argparse, csv, hashlib, os, shutil, zipfile

P3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOVED = ("FiveStepPoleRun_011_B",)
BENCH_EXCLUDED = ("ThreeStepPoleRun_004_A", "ThreeStepPoleRun_022_C", "ThreeStepPoleRun_025_C")
MODELS = {  # release name: (source dir, files / dirs to copy)
    "G1": ("robots/G1", ["README.txt", "g1.xml", "g1_mjlab_full.xml", "assets"]),
    "ZhiXinger": ("robots/z2_pro", ["z2_pro.xml", "z2_pro_float.urdf", "z2_pro_mjlab.xml", "meshes"]),
    "ZhiXingerLite": ("robots/z2_lite", ["z2_lite.xml", "z2_lite_float.urdf", "z2_lite_mjlab.xml", "meshes"]),
    "T800": ("robots/t800", ["t800.xml", "t800_float.urdf", "t800_mjlab.xml", "meshes"]),
}
G1_LICENSE = """The Unitree G1 model files in this folder (MJCF and meshes) come from mjlab 1.6.0 (asset_zoo/robots/unitree_g1),
which derives them from MuJoCo Menagerie / unitree_ros g1_description.

BSD 3-Clause License
Copyright (c) 2016-2022, HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:
1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
   disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
   products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
T800_SOURCE = """EngineAI T800 model: converted from the URDF and meshes published by EngineAI Robotics in
https://github.com/engineai-robotics/engineai_robotics_description (t800).  t800_float.urdf = floating-base URDF,
t800_mjlab.xml / t800.xml = MuJoCo models used for the retargeting and the simulation benchmark.
Copyright of the original model files remains with EngineAI Robotics.
"""
ZX_SOURCE = """ZhiXinger {v}: in-house humanoid of the authors' laboratory.  {u} = floating-base URDF, {m} / {x} = MuJoCo
models used for the retargeting and the simulation benchmark.  Released with the dataset under CC BY 4.0.
"""
PROTOCOL = [  # task, robot, benchmark reference set, scene variant, final run (see Results_IJRR/benchmark_v2/b2_final_table.md)
    ("ThreeStepPoleRun", "G1", "v2s", "G1@s", "s_f"), ("ThreeStepPoleRun", "ZhiXinger", "v2p1", "ZhiXinger@p1", "p1_f"),
    ("ThreeStepPoleRun", "ZhiXingerLite", "v2p1", "ZhiXingerLite@p1", "p1_f"), ("ThreeStepPoleRun", "T800", "v2p1", "T800@p1", "p1_f"),
    ("FiveStepPoleRun", "G1", "v2s", "G1@s", "s_f"), ("FiveStepPoleRun", "ZhiXinger", "v2s", "ZhiXinger@s", "s_g"),
    ("FiveStepPoleRun", "ZhiXingerLite", "v2p1", "ZhiXingerLite@p1", "p1_f"), ("FiveStepPoleRun", "T800", "v2s", "T800@s", "s_f"),
] + [(t, r, "v2", f"{r}@k", "k") for t in ("BeamTraverse-Large", "BeamTraverse-Small") for r in ("G1", "ZhiXinger", "ZhiXingerLite", "T800")] \
  + [(t, r, "v2", r, "default") for t, rs in (("CrouchedTraverse", ("G1", "ZhiXinger", "ZhiXingerLite")),
                                              ("GapJumpVault-Large", ("G1", "ZhiXinger", "ZhiXingerLite")),
                                              ("GapJumpVault-Small", ("G1", "ZhiXinger", "ZhiXingerLite", "T800")),
                                              ("WallClimbOver-Small", ("G1", "ZhiXinger", "ZhiXingerLite")),
                                              ("WindowPassThrough", ("G1", "ZhiXinger", "ZhiXingerLite", "T800"))) for r in rs]


def removed(name):
    return any(c in name for c in REMOVED)


def copy_tree(src, dst):
    for dp, _, fs in os.walk(src):
        for f in fs:
            if f.endswith((".bak",)) or ".bak_" in f or removed(f):
                continue
            s = os.path.join(dp, f); d = os.path.join(dst, os.path.relpath(s, src))
            os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copy2(s, d)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(P3, "release_ObstacleForce"))
    a = ap.parse_args()
    out = a.out
    assert os.path.isdir(os.path.join(out, "human")), "run tools/build_human_release.py first"
    # robots
    for rb, (src, items) in MODELS.items():
        md = os.path.join(out, "robots", rb, "model"); os.makedirs(md, exist_ok=True)
        for it in items:
            s = os.path.join(P3, src, it)
            if os.path.isdir(s):
                copy_tree(s, os.path.join(md, it))
            else:
                shutil.copy2(s, md)
        if rb == "G1":
            open(os.path.join(md, "LICENSE.unitree_g1"), "w", encoding="utf-8").write(G1_LICENSE)
        elif rb == "T800":
            open(os.path.join(md, "SOURCE.txt"), "w", encoding="utf-8").write(T800_SOURCE)
        else:
            v, b = ("Pro", "z2_pro") if rb == "ZhiXinger" else ("Lite", "z2_lite")
            open(os.path.join(md, "SOURCE.txt"), "w", encoding="utf-8").write(
                ZX_SOURCE.format(v=v, u=b + "_float.urdf", m=b + "_mjlab.xml", x=b + ".xml"))
        rel = os.path.join(P3, "Retargeted_Release2", rb)
        for sub in ("Kinematic", "Dynamic"):
            copy_tree(os.path.join(rel, sub), os.path.join(out, "robots", rb, sub))
        shutil.copy2(os.path.join(rel, "retarget_summary.csv"), os.path.join(out, "robots", rb))
    # benchmark
    bz = os.path.join(P3, "NuBot_retargeted", "P3_2_robot_retarget.zip")
    bd = os.path.join(out, "benchmark")
    with zipfile.ZipFile(bz) as z:
        for n in z.namelist():
            if not n.startswith("retarget_benchmark_v2/") or n.endswith("/") or removed(n):
                continue
            d = os.path.join(bd, n[len("retarget_benchmark_v2/"):])
            os.makedirs(os.path.dirname(d), exist_ok=True)
            with z.open(n) as fi, open(d, "wb") as fo:
                shutil.copyfileobj(fi, fo)
    with open(os.path.join(bd, "protocol.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "robot", "reference_set", "scene_dir", "final_run", "excluded_trials"])
        for t, r, ref, sc, run in PROTOCOL:
            w.writerow([t, r, f"{r}/{ref}", f"scenes/{sc}", run, " ".join(c for c in BENCH_EXCLUDED if c.startswith(t + "_"))])
    shutil.copy2(os.path.join(P3, "Results_IJRR", "benchmark_v2", "b2_final_table.md"), os.path.join(bd, "results_success_rates.md"))
    # checksums
    lines = []
    for dp, _, fs in os.walk(out):
        for f in sorted(fs):
            if f == "SHA256SUMS.txt":
                continue
            p = os.path.join(dp, f); h = hashlib.sha256()
            with open(p, "rb") as fi:
                for b in iter(lambda: fi.read(1 << 20), b""):
                    h.update(b)
            lines.append(f"{h.hexdigest()}  {os.path.relpath(p, out).replace(os.sep, '/')}")
    open(os.path.join(out, "SHA256SUMS.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(sorted(lines, key=lambda s: s[66:])) + "\n")
    print(f"robots + benchmark written; {len(lines)} files in SHA256SUMS.txt")


if __name__ == "__main__":
    main()
