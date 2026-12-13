"""Prepare the tracking-benchmark motions of one configuration and robot from the released dataset, as listed in
<dataset>/benchmark/protocol.csv (reference set, scene set and excluded trials).

  python benchmark/prepare_from_release.py <dataset root> <motions dir> --configuration ThreeStepPoleRun --robot G1

Writes <motions dir>/<Robot>[@variant]/<Configuration>/<trial>_motion.npz and <trial>_scene.json (mjlab motion files
at 50 Hz that start and end standing still, see prepare_motion.py; the BeamTraverse run-up is capped at 2.8 m/s) and prints the task id for train_v2.py /
rollout_v2.py, e.g. P3v2-ThreeStepPoleRun-G1@s.
"""
import argparse
import csv
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--configuration", required=True)
    ap.add_argument("--robot", required=True, choices=("G1", "ZhiXinger", "ZhiXingerLite", "T800"))
    a = ap.parse_args()
    data = os.path.abspath(a.data)
    rows = [r for r in csv.DictReader(open(os.path.join(data, "benchmark", "protocol.csv"), encoding="utf-8-sig"))
            if r["task"] == a.configuration and r["robot"] == a.robot]
    if not rows:
        sys.exit(f"{a.configuration} on {a.robot} is not part of the benchmark (see benchmark/protocol.csv)")
    r = rows[0]
    ref_dir = os.path.join(data, "benchmark", r["reference_set"])
    scene_dir = os.path.join(data, "benchmark", r["scene_dir"])
    name = os.path.basename(r["scene_dir"])                       # <Robot>[@variant] = robot name of the task id
    excluded = set(r["excluded_trials"].split())
    clips = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(ref_dir, "Dynamic", a.configuration, "*.npz"))]
    clips = sorted(c for c in clips if c not in excluded)
    cmd = [sys.executable, os.path.join(HERE, "prepare_motion.py"), data, a.out, "--robot", a.robot,
           "--reference-dir", ref_dir, "--scene-dir", scene_dir, "--out-name", name,
           "--tasks", a.configuration, "--clips", *clips]
    # BeamTraverse: the run-up is played at most at 2.8 m/s (prepare_motion.cap_speed), as for the paper
    env = dict(os.environ, P3_VMAX="2.8" if a.configuration.startswith("BeamTraverse") else "0", P3_SLOW="1")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, env=env)
    print(f"{len(clips)} trials -> {os.path.join(a.out, name, a.configuration)}")
    print(f"task id: P3v2-{a.configuration}-{name}")


if __name__ == "__main__":
    main()
