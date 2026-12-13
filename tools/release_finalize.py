"""Final touches to the ObstacleForce release. Idempotent.

  uv run --no-project --python 3.11 python -I -X utf8 tools/release_finalize.py [--root release_ObstacleForce] [--no-sums]

- S1 body mass = 75.3 kg (quiet-standing plate load, as in the paper) in subjects.csv and every events.json
- tasks.csv: configuration abbreviation (as in the paper) and task (one of the nine movement types)
- removed_trials.csv: the 19 captured trials that are not released, with the reason
- repair_log.csv: the skeleton repairs applied to every released trial (from QC/fix_log_*.csv)
- benchmark/results_success_rates.csv replaces the internal (Chinese) results_success_rates.md
- SHA256SUMS.txt regenerated
"""
from __future__ import annotations

import argparse, csv, glob, hashlib, io, json, os

P3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AB = {"ThreeStepPoleRun": "3PR", "FiveStepPoleRun": "5PR", "CrouchedTraverse": "CT", "BeamTraverse-Large": "BT-L",
      "BeamTraverse-Small": "BT-S", "GapJumpVault-Large": "GJV-L", "GapJumpVault-Small": "GJV-S",
      "WallClimbOver-Large": "WCO-L", "WallClimbOver-Small": "WCO-S", "PitDropClimb-Large": "PDC-L",
      "PitDropClimb-Small": "PDC-S", "WindowPassThrough": "WPT", "OverheadLadder-Large": "OHL-L",
      "OverheadLadder-Small": "OHL-S"}
ROBOTS = ["G1", "ZhiXinger", "ZhiXingerLite", "T800"]
T800_NA = {"GapJumpVault-Large", "WallClimbOver-Large", "WallClimbOver-Small", "PitDropClimb-Large",
           "PitDropClimb-Small", "OverheadLadder-Large", "OverheadLadder-Small", "CrouchedTraverse"}
HAND = ["WallClimbOver-Large", "PitDropClimb-Large", "PitDropClimb-Small", "OverheadLadder-Large", "OverheadLadder-Small"]

# Fig. 4 of the paper (Results_IJRR/benchmark_v2/b2_final_table.md): dataset reference / OmniRetarget, None = not trained
B2 = {
    "ThreeStepPoleRun":   [(1.00, 1.00), (1.00, 0.00), (1.00, 0.88), (1.00, 1.00)],
    "FiveStepPoleRun":    [(0.90, 0.62), (0.10, 0.00), (0.69, 0.28), (0.21, 0.00)],
    "CrouchedTraverse":   [(0.97, 0.94), (0.94, 0.00), (0.97, 0.94), None],
    "BeamTraverse-Large": [(1.00, None), (0.94, None), (1.00, None), (0.97, None)],
    "BeamTraverse-Small": [(1.00, 1.00), (1.00, 0.83), (1.00, 1.00), (1.00, 0.76)],
    "GapJumpVault-Large": [(1.00, 1.00), (0.95, 0.00), (1.00, 1.00), None],
    "GapJumpVault-Small": [(1.00, 1.00), (0.96, 0.00), (1.00, 1.00), (0.89, 0.00)],
    "WallClimbOver-Small": [(0.97, None), (1.00, None), (1.00, None), None],
    "WindowPassThrough":  [(0.97, 0.00), (0.87, 0.00), (0.97, 0.00), (0.77, 0.47)],
}

REMOVED_CAT = {  # clip -> category used in the paper (Sec. 4.1)
    "BeamTraverse-Large_008_A": "motion aborted", "BeamTraverse-Large_017_B": "motion aborted",
    "BeamTraverse-Small_002_A": "capture lost", "BeamTraverse-Small_017_B": "capture lost",
    "BeamTraverse-Small_007_A": "capture lost", "BeamTraverse-Small_015_A": "capture lost",
    "OverheadLadder-Large_210_C": "capture lost", "OverheadLadder-Large_302_C": "capture lost",
    "OverheadLadder-Large_301_C": "capture lost",
    "WindowPassThrough_033_C": "skeleton solve", "OverheadLadder-Large_209_C": "skeleton solve",
    "OverheadLadder-Large_213_C": "skeleton solve",
    "FiveStepPoleRun_024_C": "plates", "GapJumpVault-Large_002_A": "plates", "GapJumpVault-Small_007_A": "plates",
    "GapJumpVault-Small_010_A": "plates", "PitDropClimb-Large_012_C": "plates", "ThreeStepPoleRun_029_C": "plates",
    "FiveStepPoleRun_011_B": "event annotation",
}
EXTRA_REMOVED = [("FiveStepPoleRun_011_B", "no event-table entry; only three of the five stake contacts found on the plates")]


def rcsv(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))


def wcsv(p, rows, fields):
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def subject_of_code(code, task):
    if code == "A":
        return "S1"
    if code == "B":
        return "S2"
    return "S4" if task in ("BeamTraverse-Large", "BeamTraverse-Small", "CrouchedTraverse") else "S3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(P3, "release_ObstacleForce"))
    ap.add_argument("--no-sums", action="store_true")
    a = ap.parse_args()
    R = a.root

    # ---- subjects: one body mass per subject (S1 = plate-measured 75.3 kg)
    subj = rcsv(f"{R}/subjects.csv")
    for s in subj:
        if s["subject"] == "S1":
            s["body_mass_kg"] = "75.3"
            s["note"] = "body mass = quiet-standing load on the force plates"
        s.pop("mass_dynamics_kg", None)
    wcsv(f"{R}/subjects.csv", subj, ["subject", "code", "sex", "age", "height_cm", "body_mass_kg", "trials", "note"])
    n_ev = 0
    for p in glob.glob(f"{R}/human/*/*_A/events.json"):
        ev = json.load(open(p, encoding="utf-8"))
        if ev.get("body_mass_kg") != 75.3:
            ev["body_mass_kg"] = 75.3
            json.dump(ev, open(p, "w", encoding="utf-8", newline="\n"), indent=1)
            n_ev += 1

    # ---- tasks.csv: configuration name, abbreviation and task
    tasks = rcsv(f"{R}/tasks.csv")
    out = []
    for t in tasks:
        cfg = t.get("configuration") or t["task"]
        row = {"configuration": cfg, "abbrev": AB[cfg], "task": AB[cfg].split("-")[0]}
        row.update({k: v for k, v in t.items() if k not in ("configuration", "abbrev", "task")})
        out.append(row)
    wcsv(f"{R}/tasks.csv", out, ["configuration", "abbrev", "task", "description", "trials", "S1", "S2", "S3", "S4",
                                 "duration_min", "plates"])

    # ---- removed trials
    ex = rcsv(f"{P3}/QC/excluded_20261130.csv")
    rows = [(e["clip"], e["reason"]) for e in ex] + EXTRA_REMOVED
    rem = []
    for clip, reason in rows:
        cfg, num, code = clip.rsplit("_", 2)
        rem.append(dict(clip=clip, configuration=cfg, subject=subject_of_code(code, cfg),
                        category=REMOVED_CAT[clip], reason=reason))
    assert len(rem) == 19
    wcsv(f"{R}/removed_trials.csv", rem, ["clip", "configuration", "subject", "category", "reason"])

    # ---- repair log of the released trials
    rel = [r["clip"] for r in rcsv(f"{R}/trials.csv")]
    fx = {r["clip"]: r for r in rcsv(f"{P3}/QC/fix_log_20261130.csv")}
    rt = {r["clip"]: r for r in rcsv(f"{P3}/QC/fix_log_root_20261201.csv")}
    rep = []
    for c in rel:
        f, r = fx[c], rt.get(c, {})
        row = dict(clip=c, frames_before=f["frames_in"], frames_after=f["frames_out"],
                   lead_frozen_frames_cut=f["cut_lead_frames"], repeated_frames_interpolated=f["held_frames"],
                   glitches_bridged=int(f["bvh_glitches_bridged"]) + int(f["jpos_flips_bridged"]),
                   root_head_frames_replaced=r.get("head_frames_replaced", 0),
                   root_freezes_filled=r.get("freezes_filled", 0))
        row["repaired"] = int(f["modified"] == "True" or c in rt)
        rep.append(row)
    wcsv(f"{R}/repair_log.csv", rep, list(rep[0]))
    n_rep = sum(r["repaired"] for r in rep)

    # ---- benchmark success rates (English, as in Fig. 4)
    sr = []
    for cfg in AB:
        for j, rb in enumerate(ROBOTS):
            if rb == "T800" and cfg in T800_NA:
                ours, omni, status = "", "", "not applicable"
            elif cfg in HAND:
                ours, omni, status = "", "", "not learned"
            else:
                o, b = B2[cfg][j]
                ours, omni, status = f"{o:.2f}", ("" if b is None else f"{b:.2f}"), "learned"
            sr.append(dict(configuration=cfg, abbrev=AB[cfg], robot=rb, success_dataset_reference=ours,
                           success_omniretarget=omni, status=status))
    wcsv(f"{R}/benchmark/results_success_rates.csv", sr, list(sr[0]))
    md = f"{R}/benchmark/results_success_rates.md"
    if os.path.exists(md):
        os.remove(md)

    print(f"S1 events.json updated: {n_ev}; removed: {len(rem)}; repaired: {n_rep}/{len(rel)}")

    if not a.no_sums:
        files = []
        for d, _, fs in os.walk(R):
            for fn in fs:
                p = os.path.join(d, fn)
                rp = os.path.relpath(p, R).replace(os.sep, "/")
                if rp != "SHA256SUMS.txt":
                    files.append(rp)
        files.sort()
        buf, total = io.StringIO(), 0
        for rp in files:
            h = hashlib.sha256()
            with open(os.path.join(R, rp), "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            total += os.path.getsize(os.path.join(R, rp))
            buf.write(f"{h.hexdigest()}  {rp}\n")
        open(f"{R}/SHA256SUMS.txt", "w", encoding="utf-8", newline="\n").write(buf.getvalue())
        print(f"files: {len(files) + 1} (incl. SHA256SUMS.txt), {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
