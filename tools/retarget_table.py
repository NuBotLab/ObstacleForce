"""Four-robot published retarget quality table.

Reads Retargeted_Final/<robot>/retarget_summary.csv by default; falls back to
legacy Retargeted_<robot> only when the published root is absent.
  python tools/retarget_table.py <workspace root> [--reference-root <robot-directory container>]
Default output: Results_IJRR/quality/final_reference_quality_table.md.
This entry point never writes the legacy root Retargeted_summary.md.
"""
import argparse, collections, csv, os
import numpy as np

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("root", nargs="?", default=".")
ap.add_argument("--reference-root", help="root containing <robot>/retarget_summary.csv; overrides published/legacy lookup")
ap.add_argument("--out", help="explicit report path; default is Results_IJRR/quality/final_reference_quality_table.md")
args = ap.parse_args()
ROOT = args.root
REFERENCE_ROOT = args.reference_root or os.path.join(ROOT, "Retargeted_Release2")
PUBLISHED_LAYOUT = args.reference_root is not None or os.path.isdir(REFERENCE_ROOT)
OUT = args.out or os.path.join(ROOT, "Results_IJRR", "quality", "final_reference_quality_table.md")
ROBOTS = ("G1", "ZhiXinger", "ZhiXingerLite", "T800")
M = [("residual_p95_bw", "residual p95 (BW)"), ("residual_over_0p3bw_pct", "frames > 0.3 BW (%)"), ("grf_err_bw_mean", "GRF error (BW)"),
     ("flight_com_acc_err_p95", "flight COM acc. error (m/s^2)"), ("contact_slide_max_m", "contact slide (m)"), ("sole_penetration_max_mm", "sole penetration (mm)"),
     ("torque_ratio_p95", "torque ratio p95"), ("joint_speed_over_limit_pct", "joint speed > limit (%)"), ("hip_yaw_at_limit_pct", "hip yaw at limit (%)"),
     ("fid_legs_deg", "leg direction error (deg)"), ("fid_arms_deg", "arm direction error (deg)"), ("fid_trunk_deg", "trunk direction error (deg)")]
L = ["# Quality of the released robot references", "",
     ("Reference layout: `" + REFERENCE_ROOT + "`.") if PUBLISHED_LAYOUT else "Legacy layout: Retargeted_<robot>.", "",
     "## Method (`tools/retarget.py`)", "",
     "- Scale and correspondence: uniform scale by the leg-length ratio; robot hip centers on the human hip centers; common vertical datum (human ankle height in standing -> robot ankle height); feet shifted outward by the hip-width difference so that the leg shape follows the human.",
     "- Contacts: foot support from the kinematics, corrected by the plates. Plate data from the motion-capture export, frames dropped there filled with the vertical force of the 1000 Hz file. The foot on each plate follows the event table and is reassigned by the CoP when it lies within 8 cm of one foot and more than 15 cm from the other. Skeleton-plate frame alignment from the QC (align_k); the 1000 Hz frame index of shortened exports is shifted by the first-frame offset. Plate contact runs are trimmed where the foot has already lifted (lowest of ankle and toe more than 6 cm above the run minimum). Hand grasps: wrist at rest while the hips move.",
     "- Tracking targets: pelvis pose, torso orientation and the directions of thighs, shanks, upper arms and forearms (from the robot's own joints, independent of the proportions). Support feet in rolling contact (heel edge fixed at heel strike, toe edge at push-off, yaw and roll locked, 0.15 s transitions). Hand position locked during a grasp.",
     "- Joint ranges: inverse kinematics and trajectory optimization use near-human joint ranges inside the hardware ranges, which excludes the second equivalent solution of the pitch-roll-yaw chains of hips and shoulders. Foot orientation is interpolated while the toes point down (push-off) to avoid flips.",
     "- Step 1 (Kinematic/): per-frame inverse kinematics as the initial guess, then a Gauss-Newton optimization over the whole trajectory (all frames at once, banded Cholesky): tracking + posture regularization + smoothness (second differences, lower weight on legs and arms to keep fast human swings) + joint limits (active set) + no sole corner below the floor.",
     "- Step 2 (Dynamic/): the same optimization with center-of-mass dynamics: the COM acceleration must be producible by the contacts (parabola in flight, unilateral foot forces inside the friction cone, at most 0.5 BW per grasping hand). Where every supporting foot is on a plate, the COM acceleration follows the measured GRF / human mass, scaled to the robot.",
     "- Evaluation: with several contacts, the inverse dynamics takes the contact forces that explain the base wrench with the smallest joint torques relative to their limits (weight 0.05 BW), which avoids spurious internal forces. Slide = largest horizontal displacement of a contact edge from its touchdown position. Joint speed limits from the URDF (G1: per motor type).",
     "", "## Results", "",
     "Median over all trials of each configuration. vendor = G1 retargeting of the motion-capture software (same low-pass, contact labels and metrics). Residual = force on the floating base that the contact forces cannot explain in contact-consistent inverse dynamics. GRF error = difference between the vertical force the robot requires and the scaled measured force (only on frames with every supporting foot on a plate). Direction error = angle between corresponding robot and human limb segments.", ""]
for rb in ROBOTS:
    p = (os.path.join(REFERENCE_ROOT, rb, "retarget_summary.csv") if PUBLISHED_LAYOUT
         else os.path.join(ROOT, f"Retargeted_{rb}", "retarget_summary.csv"))
    if not os.path.exists(p):
        if PUBLISHED_LAYOUT:
            raise FileNotFoundError(f"Published quality CSV missing: {p}")
        L.append(f"{rb}: retarget_summary.csv missing in the legacy layout, skipped.")
        continue
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    err = [r for r in rows if r.get("error")]
    ok = [r for r in rows if not r.get("error")]
    by = collections.OrderedDict()
    for r in sorted(ok, key=lambda r: r["task"]):
        by.setdefault(r["task"], []).append(r)
    L.append(f"### {rb} ({len(ok)} trials processed, {len(err)} errors)")
    L.append(f"Source: `{p}`.")
    L.append("")
    vers = [("vendor", "vendor"), ("step1", "kinematic"), ("step2", "dynamic")] if rb == "G1" else [("step1", "kinematic"), ("step2", "dynamic")]
    L.append("| configuration | trials | scale | version | " + " | ".join(c for _, c in M) + " |")
    L.append("|---|---|---|---|" + "---|" * len(M))

    def med(rs, v, k):
        x = [float(r[f"{v}_{k}"]) for r in rs if r.get(f"{v}_{k}") not in (None, "")]
        return f"{np.median(x):.2f}" if x else ""
    for t, rs in list(by.items()) + [("all", ok)]:
        sc = np.median([float(r["scale"]) for r in rs])
        for v, lab in vers:
            vals = [med(rs, v, k) for k, _ in M]
            if any(vals):
                L.append(f"| {t} | {len(rs)} | {sc:.2f} | {lab} | " + " | ".join(vals) + " |")
    if err:
        L.append("")
        L.append("Errors: " + ", ".join(f"`{r['clip']}`" for r in err))
    L.append("")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("written " + OUT)
