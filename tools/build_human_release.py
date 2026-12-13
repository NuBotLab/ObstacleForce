"""ObstacleForce release, human side.

  uv run --no-project --python 3.11 --with numpy --with scipy --with mujoco --with mink --with "qpsolvers[daqp]"
     python -I -X utf8 tools/build_human_release.py [--out release_ObstacleForce] [--clips ...] [--workers 10]

Writes <out>/
  subjects.csv  tasks.csv  trials.csv
  obstacles/<Task>/geometry.json, scene.xml           reconstructed obstacle geometry (human scale, lab frame)
  human/<Task>/<clip>/
      motion.bvh          the solved skeleton (unchanged copy; lab frame, Y up, cm)
      forces_120hz.csv    every plate on the BVH clock: F (N) and CoP (m) in the lab frame + data source per frame
      forces_1000hz.csv   the raw 1000 Hz plate stream (plate-local axes) with the BVH frame of every sample
      contacts.csv        foot / hand contact labels, plate under each foot, fully-measured flag, total measured GRF
      events.json         alignment, plate runs and their foot, event table entries, CoP corrections, masses
      qc.json             quality-control record and applied repairs
The contact labels, plate runs and the BVH <-> plate alignment are produced by the SAME functions as the robot
references (tools/retarget.py: plate_contacts with QC align_k, 1000 Hz stream offset, CoP foot labels, lift trim).
"""
from __future__ import annotations

import argparse, csv, glob, json, os, shutil, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

P3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(P3, "tools"))
import retarget as R  # noqa: E402

R.OBST["on"] = True        # same as the release-2 run (--obstacles): raised plates of the geometry count as support

SUBJECTS = [  # trial-ID letter C = two different persons (S3, S4)
    dict(subject="S1", code="A", sex="male", age=27, height_cm=178, body_mass_kg=72, mass_dynamics_kg=75.3,
         note="mass_dynamics_kg = quiet-standing plate load (158 trials)"),
    dict(subject="S2", code="B", sex="male", age=27, height_cm=178, body_mass_kg=72, mass_dynamics_kg=72.0, note=""),
    dict(subject="S3", code="C", sex="male", age=34, height_cm=164, body_mass_kg=62, mass_dynamics_kg=62.0,
         note="all tasks except BeamTraverse-Large/-Small and CrouchedTraverse"),
    dict(subject="S4", code="C", sex="male", age=26, height_cm=181, body_mass_kg=101.5, mass_dynamics_kg=101.5,
         note="BeamTraverse-Large/-Small and CrouchedTraverse only"),
]
S4_TASKS = ("BeamTraverse-Large", "BeamTraverse-Small", "CrouchedTraverse")
TASK_TEXT = {
    "ThreeStepPoleRun": "run across three stepping stakes",
    "FiveStepPoleRun": "run across five stepping stakes",
    "CrouchedTraverse": "crouched walk under a low bridge between posts",
    "BeamTraverse-Large": "walk up a ramp and along a raised narrow beam (large)",
    "BeamTraverse-Small": "walk up a ramp and along a raised narrow beam (small)",
    "GapJumpVault-Large": "jump a gap, then vault a box with one hand (large)",
    "GapJumpVault-Small": "jump a gap, then jump over a low box (small)",
    "WallClimbOver-Large": "climb over a wall with hand support (large)",
    "WallClimbOver-Small": "climb over a wall with hand support (small)",
    "PitDropClimb-Large": "drop into a pit and climb out (large)",
    "PitDropClimb-Small": "drop into a pit and climb out (small)",
    "WindowPassThrough": "pass through a window opening",
    "OverheadLadder-Large": "traverse an overhead ladder (large)",
    "OverheadLadder-Small": "traverse an overhead ladder (small)",
}


def subject_of(clip):
    task, code = clip.rsplit("_", 2)[0], clip.rsplit("_", 1)[1]
    if code == "C":
        return "S4" if task in S4_TASKS else "S3"
    return {"A": "S1", "B": "S2"}[code]


def lab_from_robot(v):
    """robot world (x along, y lateral, z up) -> lab (X lateral, Y up, Z along)"""
    v = np.asarray(v, float)
    return np.stack([v[..., 1], v[..., 2], v[..., 0]], -1)


def fmt(x, nd=4):
    return "" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def raw_1000(root, task, clip, k, off):
    """raw 1000 Hz rows -> header, rows with the BVH frame appended"""
    trial = clip.rsplit("_", 1)[0]
    p = os.path.join(root, "Human metrics", "Data", task, "CSV", trial + "_ForcePlate_CleanUp.csv")
    if not os.path.exists(p):
        return None, None
    rows = R._read_rows(p)
    W = len(rows[0])
    out = []
    ids = None
    for r in rows[1:]:
        if len(r) < W - 1 or not r[0]:
            continue
        try:
            v = [float(x) if x != "" else np.nan for x in r[:W - 1]]
        except ValueError:
            continue
        if ids is None:
            pm = R.plate_map(root, clip)
            ids = [pm.get(int(v[j]), int(v[j])) for j in range(3, len(v) - 8, 9)]
        out.append(v)
    A = np.array(out)
    hdr = ["sample", "time_s", "mocap_frame", "bvh_frame"]
    for pid in ids:
        hdr += [f"p{pid}_{c}" for c in ("Fx", "Fy", "Fz", "Mx", "My", "Mz", "CoPx", "CoPy")]
    body = []
    t0 = A[0, 1]
    for v in A:
        mf = int(v[2])
        line = [str(int(v[0])), f"{(v[1] - t0) / 1000.0:.3f}", str(mf), str(mf - off + k)]
        for j in range(3, len(v) - 8, 9):
            line += [fmt(x, 5) for x in v[j + 1:j + 9]]
        body.append(line)
    return hdr, body


def work(job):
    clip, out_root = job
    try:
        return _work(clip, out_root)
    except Exception as e:  # noqa: BLE001
        import traceback
        return dict(clip=clip, error=repr(e), tb=traceback.format_exc()[-1500:])


def _work(clip, out_root):
    root = P3
    task = clip.rsplit("_", 2)[0]
    d = os.path.join(out_root, "human", task, clip)
    os.makedirs(d, exist_ok=True)
    bvh = os.path.join(root, "Human metrics", "Data", task, "BVH", clip + ".bvh")
    shutil.copy2(bvh, os.path.join(d, "motion.bvh"))
    H, FP, dt = R.human_keys(bvh)
    H_cop = {k_: H[k_].copy() for k_ in ("lank", "rank", "ltoe", "rtoe")}
    fps = 1.0 / dt
    T = len(H["hips"])
    st, sup = R.human_stances(H, FP, dt, R.raised_plates(root, task))
    ct = R.human_contacts(H, FP, dt, st, sup)
    hd = R.human_hands(H, FP, dt, task)
    ct2, grf, pinfo = R.plate_contacts(root, task, clip, ct, hd, fps, H_cop)
    k = pinfo.get("align")
    off = R.stream_offset(root, clip)
    q = R.qc_row(root, clip)
    obstacle = (q.get("obstacle_plates") or "").split()

    # ---- forces_120hz.csv: every plate on the BVH clock (BVH frame = mocap frame + k)
    PL = R.merged_plates(root, task, clip)
    pids = sorted(PL)
    hdr = ["frame", "time_s"]
    for pid in pids:
        hdr += [f"p{pid}_{c}" for c in ("Fx", "Fy", "Fz", "CoPx", "CoPy", "CoPz", "src")]
    rows = []
    for t in range(T):
        line = [str(t), f"{t * dt:.4f}"]
        for pid in pids:
            m = t - k if k is not None else -1
            dd = PL[pid]
            if k is None or m < 0 or m >= len(dd["fz"]) or dd["src"][m] == 0:
                line += [""] * 6 + ["0"]
                continue
            fx, fy, fz = dd["fxyz_lab"][m]           # lab axes; fz (vertical) = lab Y
            cop = dd["cop_lab"][m]
            vert = dd["fz"][m]
            line += [fmt(fx, 2), fmt(vert, 2), fmt(fz, 2), fmt(cop[0]), fmt(cop[1]), fmt(cop[2]), str(int(dd["src"][m]))]
        rows.append(line)
    with open(os.path.join(d, "forces_120hz.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)

    # ---- forces_1000hz.csv
    if k is not None:
        h1, b1 = raw_1000(root, task, clip, k, off)
        if h1:
            with open(os.path.join(d, "forces_1000hz.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f); w.writerow(h1); w.writerows(b1)

    # ---- contacts.csv
    plate_of = np.full((T, 2), -1, int)
    for r_ in pinfo.get("loaded_runs", []):
        for kk in r_["feet"]:
            plate_of[r_["a"]:r_["b"] + 1, kk] = r_["plate"]
    meas = np.isfinite(grf[:, 2])
    G = lab_from_robot(grf)
    with open(os.path.join(d, "contacts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "left_foot", "right_foot", "left_hand", "right_hand", "left_foot_plate",
                    "right_foot_plate", "fully_measured", "grf_X", "grf_Y", "grf_Z"])
        for t in range(T):
            w.writerow([t, f"{t * dt:.4f}", int(ct2[t, 0]), int(ct2[t, 1]), int(hd[t, 0]), int(hd[t, 1]),
                        plate_of[t, 0], plate_of[t, 1], int(meas[t])] + [fmt(x, 2) for x in G[t]])

    # ---- events.json / qc.json
    sid = subject_of(clip)
    srow = next(s for s in SUBJECTS if s["subject"] == sid)
    mass, msrc = R.human_mass(root, clip)
    ev = dict(
        clip=clip, task=task, subject=sid, fps=round(fps, 3), frames=T,
        body_mass_kg=srow["body_mass_kg"], mass_used_for_dynamics_kg=mass,
        alignment=dict(bvh_frame_minus_mocap_frame=k, source=pinfo.get("align_src"),
                       stream_offset_1000hz_frames=off,
                       note="forces_120hz rows are already on the BVH clock; forces_1000hz.csv carries bvh_frame"),
        plates=[int(p) for p in pids], plates_carrying_obstacles=[int(p) for p in obstacle],
        plate_runs=[dict(plate=r_["plate"], feet=["LR"[x] for x in r_["feet"]], start_frame=r_["a"], end_frame=r_["b"])
                    for r_ in pinfo.get("loaded_runs", [])],
        event_table=[dict(foot=f_, plate=p_, mocap_frame=fr_) for f_, p_, fr_ in R.parse_supplement(root, task, clip)],
        cop_corrections=pinfo.get("cop_overrides", []), table_motion_conflicts=pinfo.get("conflicts", []),
        fully_measured_frames=int(meas.sum()), vertical_from_1000hz_pct=pinfo.get("vertical_from_1000hz_pct"),
    )
    json.dump(ev, open(os.path.join(d, "events.json"), "w", encoding="utf-8"), indent=1)
    keep = ("bvh_frames", "bvh_dur_s", "lead_frozen", "tail_frozen", "held_frames_moving", "max_joint_step_m",
            "csv_framecount", "csv_rows", "force_rows", "force_mocap_first", "force_mocap_last", "plates_loaded",
            "standing_N", "align_iou", "align_k", "issues", "static_plates", "obstacle_plates")
    fixes = [r_ for r_ in FIXES if r_.get("clip") == clip]
    json.dump(dict(clip=clip, qc={k_: q.get(k_) for k_ in keep}, repairs=fixes), open(os.path.join(d, "qc.json"), "w",
              encoding="utf-8"), indent=1)
    return dict(clip=clip, task=task, subject=sid, frames=T, duration_s=round(T * dt, 2), plates=len(pids),
                plate_runs=len(pinfo.get("loaded_runs", [])), fully_measured_frames=int(meas.sum()),
                contact_frames=int((ct2.any(1) | hd.any(1)).sum()), align_k=k, stream_offset=off)


FIXES = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(P3, "release_ObstacleForce"))
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    clips = a.clips or sorted(os.path.basename(p)[:-4] for p in
                              glob.glob(os.path.join(P3, "Human metrics", "Data", "*", "BVH", "*.bvh")))
    rel = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(P3, "Retargeted_Release2", "G1", "Dynamic", "*", "*.npz"))}
    assert set(clips) <= rel, sorted(set(clips) - rel)[:5]
    os.makedirs(a.out, exist_ok=True)
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        res = list(ex.map(work, [(c, a.out) for c in clips], chunksize=2))
    bad = [r for r in res if "error" in r]
    for r in bad:
        print("ERROR", r["clip"], r["error"], r.get("tb", ""), flush=True)
    good = [r for r in res if "error" not in r]
    if a.clips:
        print(json.dumps(good, indent=1)); return
    # ---- tables
    with open(os.path.join(a.out, "trials.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(good[0]))
        w.writeheader(); w.writerows(good)
    with open(os.path.join(a.out, "subjects.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(SUBJECTS[0]) + ["trials"])
        w.writeheader()
        for s in SUBJECTS:
            w.writerow(dict(s, trials=sum(r["subject"] == s["subject"] for r in good)))
    with open(os.path.join(a.out, "tasks.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "description", "trials", "S1", "S2", "S3", "S4", "duration_min", "plates"])
        for task in sorted({r["task"] for r in good}):
            rr = [r for r in good if r["task"] == task]
            w.writerow([task, TASK_TEXT.get(task, ""), len(rr)] + [sum(r["subject"] == s for r in rr) for s in
                       ("S1", "S2", "S3", "S4")] + [round(sum(r["duration_s"] for r in rr) / 60, 2), max(r["plates"] for r in rr)])
    for task in sorted({r["task"] for r in good}):
        od = os.path.join(a.out, "obstacles", task); os.makedirs(od, exist_ok=True)
        for fn in ("geometry.json", "scene.xml"):
            src = os.path.join(P3, "obstacles", task, fn)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(od, fn))
    print(f"{len(good)} trials written, {len(bad)} errors; {sum(r['duration_s'] for r in good) / 60:.1f} min")


def _init():
    p = os.path.join(P3, "QC", "fix_log_20261130.csv")
    if os.path.exists(p):
        FIXES.extend(csv.DictReader(open(p, encoding="utf-8-sig")))


if __name__ == "__main__":
    main()
