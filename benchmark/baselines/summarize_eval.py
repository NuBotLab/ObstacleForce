"""Summarise eval_baseline.py outputs (eval_<name>_*of*.json in Retargeted_<robot>_<baseline>) as a baseline-vs-released
table: median over clips per robot (all tasks pooled, and per task), plus the share of clips where the baseline is better.
  python summarize_eval.py <workspace root> <baseline suffix, e.g. _omni_v1> <out.md> [--robots G1 ZhiXinger T800]
(IJRR P3 OmniRetarget comparison)"""
import argparse, glob, json, os
import numpy as np

KEYS = [("grf_err_bw_mean", "GRF error (BW, mean)", "lo"), ("residual_p95_bw", "dynamics residual p95 (BW)", "lo"),
        ("stance_foot_skate_max_m", "stance-foot skate max (m)", "lo"), ("sole_penetration_max_mm", "sole penetration max (mm)", "lo"),
        ("obst_pen_max_mm", "obstacle penetration max (mm)", "lo"), ("joint_speed_over_limit_pct", "joint speed over limit (%)", "lo"),
        ("torque_ratio_p95", "torque / limit p95", "lo"), ("fid_legs_deg", "leg fidelity (deg)", "lo"),
        ("fid_arms_deg", "arm fidelity (deg)", "lo"), ("fid_trunk_deg", "trunk fidelity (deg)", "lo")]
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("suffix"); ap.add_argument("out")
ap.add_argument("--robots", nargs="*", default=["G1", "ZhiXinger", "T800"]); ap.add_argument("--exclude", nargs="*", default=[]); ap.add_argument("--drop-clips", nargs="*", default=["FiveStepPoleRun_011_B"])  # removed from the release a = ap.parse_args()
L = [f"# Retargeting comparison: ours vs {a.suffix.strip('_')} (medians over clips; 'base better' = share of clips)\n"]
for rb in a.robots:
    d = {}
    for f in glob.glob(os.path.join(a.root, f"Retargeted_{rb}{a.suffix}", "eval_*.json")):
        d.update({k: v for k, v in json.load(open(f)).items() if "error" not in v and v["task"] not in a.exclude and k not in a.drop_clips})
    if not d:
        continue
    tasks = sorted({v["task"] for v in d.values()})
    L.append(f"\n## {rb} ({len(d)} clips, {len(tasks)} tasks)\n\n| metric | ours | baseline | base better |\n|---|---|---|---|")
    for k, name, _ in KEYS:
        o = np.array([v["released"].get(k, np.nan) for v in d.values()], float)
        b = np.array([v["baseline"].get(k, np.nan) for v in d.values()], float)
        m = np.isfinite(o) & np.isfinite(b)
        if not m.any():
            continue
        L.append(f"| {name} | {np.median(o[m]):.3g} | {np.median(b[m]):.3g} | {100 * np.mean(b[m] < o[m]):.0f}% |")
    L.append(f"\nPer task (median GRF error BW ours / base; obstacle penetration mm ours / base):\n\n| task | n | GRF ours | GRF base | obst ours | obst base |\n|---|---|---|---|---|---|")
    for t in tasks:
        vs = [v for v in d.values() if v["task"] == t]
        g = lambda side, k: np.nanmedian([v[side].get(k, np.nan) for v in vs])
        L.append(f"| {t} | {len(vs)} | {g('released', 'grf_err_bw_mean'):.3g} | {g('baseline', 'grf_err_bw_mean'):.3g} | "
                 f"{g('released', 'obst_pen_max_mm'):.3g} | {g('baseline', 'obst_pen_max_mm'):.3g} |")
open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
