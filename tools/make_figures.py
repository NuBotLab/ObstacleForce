"""IJRR / ObstacleForce paper figures and tables.

  uv run --no-project --python 3.11 --with numpy --with scipy --with pandas --with matplotlib --with mujoco --with mink
     --with "qpsolvers[daqp]" python -I -X utf8 tools/make_figures.py [fig1 fig3 fig4 fig5 tables]

Inputs: obstacles/, Human metrics/ (BVH), Results_IJRR/{human_validation,quality,b3,benchmark_v2},
release_ObstacleForce/tasks.csv.   Output: Results_IJRR/figures/*.pdf|png, Results_IJRR/tables/*.md|tex
Colours: dataviz reference palette, first three categorical slots (validated all-pairs) + its blue sequential ramp;
measured data in ink black.
"""
from __future__ import annotations

import csv, glob, json, math, os, re, sys

import numpy as np

P3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P3, "Results_IJRR")
FIG = os.path.join(RES, "figures"); TAB = os.path.join(RES, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

TASKS = ["ThreeStepPoleRun", "FiveStepPoleRun", "CrouchedTraverse", "BeamTraverse-Large", "BeamTraverse-Small",
         "GapJumpVault-Large", "GapJumpVault-Small", "WallClimbOver-Large", "WallClimbOver-Small",
         "PitDropClimb-Large", "PitDropClimb-Small", "WindowPassThrough", "OverheadLadder-Large", "OverheadLadder-Small"]
AB = {"ThreeStepPoleRun": "3PR", "FiveStepPoleRun": "5PR", "CrouchedTraverse": "CT", "BeamTraverse-Large": "BT-L",
      "BeamTraverse-Small": "BT-S", "GapJumpVault-Large": "GJV-L", "GapJumpVault-Small": "GJV-S",
      "WallClimbOver-Large": "WCO-L", "WallClimbOver-Small": "WCO-S", "PitDropClimb-Large": "PDC-L",
      "PitDropClimb-Small": "PDC-S", "WindowPassThrough": "WPT", "OverheadLadder-Large": "OHL-L",
      "OverheadLadder-Small": "OHL-S"}
ROBOTS = ["G1", "ZhiXinger", "ZhiXingerLite", "T800"]
RNAME = {"G1": "G1", "ZhiXinger": "ZhiXinger Pro", "ZhiXingerLite": "ZhiXinger Lite", "T800": "T800"}
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#9a9893"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"          # categorical slots 1-3
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
GREY = "#e4e3df"


def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "mathtext.fontset": "dejavusans", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300})
    return plt


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight")
    print("figure", name)


def md_tables(path):
    """all markdown tables of a file -> list of (heading, header, rows)"""
    out, head, cur = [], "", None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("#"):
            head = line.strip("# ").strip()
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if cur is None:
                cur = (head, cells, [])
            elif not set("".join(cells)) <= set("-: "):
                cur[2].append(cells)
        elif cur is not None:
            out.append(cur); cur = None
    if cur is not None:
        out.append(cur)
    return out


# ------------------------------------------------------------------------------------------------- figure 1
def fig1():
    plt = mpl()
    sys.path.insert(0, os.path.join(P3, "tools"))
    import retarget as R
    import fig1_side
    used = fig1_side.draw(plt, P3, R, AB, INK, save)
    print("fig1 trials:", used)


# ------------------------------------------------------------------------------------------------- figure 3
def fig3(example="GapJumpVault-Small_020_B"):
    plt = mpl()
    import pandas as pd
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.0), gridspec_kw=dict(width_ratios=[1, 1, 1.6]))
    # panel order follows the text: (a) timing and (b) CoP in Sec. 5.1, (c) force-motion trace in Sec. 5.2
    z = np.load(os.path.join(RES, "b3", "clips", example + ".npz"))
    bw = float(z["mass"]) * 9.81; fps = float(z["fps"])
    meas, phys, ct = z["meas"], z["pred_phys"], z["ct_plate"].astype(bool)
    t = np.arange(len(meas)) / fps
    tot_ok = np.all(np.isfinite(meas) | ~ct, axis=1) & ct.any(1) & ~z["hands"].astype(bool)
    tot_m = np.where(tot_ok, np.nansum(np.where(ct, meas, 0.0), 1), np.nan) / bw
    tot_p = phys.sum(1) / bw
    ax = axs[2]
    fin = np.nonzero(np.isfinite(tot_m))[0]
    sel = (t >= t[fin[0]] - 1.0) & (t <= t[fin[-1]] + 1.0)
    ax.plot(t[sel], tot_p[sel], color=C1, lw=1.0, label=r"$m(\ddot{z}_{\mathrm{COM}}+g)$ from motion")
    ax.plot(t[sel], tot_m[sel], color=INK, lw=1.0, label="force plates")
    ax.set_ylim(top=max(np.nanmax(tot_m[sel]), tot_p[sel].max()) * 1.32)
    ax.set_xlabel("time (s)"); ax.set_ylabel("vertical GRF (BW)")
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.4, columnspacing=1.0, fontsize=7.4)
    ax.set_title("(c) " + AB[example.rsplit('_', 2)[0]] + " trial", loc="left")
    ev = pd.read_csv(os.path.join(RES, "human_validation", "sync_events.csv"))
    ax = axs[0]
    on = ev["on_ms"].dropna()
    ax.hist(on[on.abs() <= 50], bins=np.arange(-50, 51, 8.33), color=SEQ[2], ec="white", lw=0.4)
    ax.text(0.02, 0.97, f"median {on.median():.1f} ms".replace("-", "−") + f"\n|Δt| > 50 ms: {100 * (on.abs() > 50).mean():.0f} %",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=INK2, linespacing=1.3)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)
    ax.axvline(on.median(), ymax=0.74, color=INK, lw=0.8, ls="--")
    ax.set_xlabel("force onset − kinematic touchdown (ms)"); ax.set_ylabel("touchdowns")
    ax.set_title(f"(a) touchdown timing, n = {len(on)}", loc="left")
    cop = pd.read_csv(os.path.join(RES, "human_validation", "cop_runs.csv"))
    ax = axs[1]
    d = cop["d_assigned"].dropna() * 100
    ax.hist(d[d <= 15], bins=np.arange(0, 15.5, 1), color=SEQ[2], ec="white", lw=0.4)
    ax.text(0.98, 0.97, f"median {d.median():.1f} cm\n> 15 cm: {100 * (d > 15).mean():.0f} %", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.5, color=INK2, linespacing=1.3)
    ax.axvline(d.median(), color=INK, lw=0.8, ls="--")
    ax.set_xlabel("CoP distance to the foot (cm)"); ax.set_ylabel("plate contacts")
    ax.set_title(f"(b) CoP at the foot, n = {len(d)}", loc="left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig3_validation")


# ------------------------------------------------------------------------------------------------- figure 4
def b2_values():
    # success rates as released in <dataset root>/benchmark/results_success_rates.csv
    p = os.path.join(P3, "release_ObstacleForce", "benchmark", "results_success_rates.csv")
    ours, omni = {}, {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if r["status"] == "learned":
            key = (r["configuration"], r["robot"])
            ours[key] = float(r["success_dataset_reference"])
            omni[key] = float(r["success_omniretarget"]) if r["success_omniretarget"] else None
    return ours, omni


def fig4():
    plt = mpl()
    ours, omni = b2_values()
    hand = ["WallClimbOver-Large", "PitDropClimb-Large", "PitDropClimb-Small", "OverheadLadder-Large", "OverheadLadder-Small"]
    order = [t for t in TASKS if t not in hand] + hand
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import FancyBboxPatch
    cmap = LinearSegmentedColormap.from_list("seq", ["#eef4fc"] + SEQ)
    nl = len(order) - len(hand)                      # rows of the learned group; a gap separates the hand group
    ypos = lambda i: i + (0.45 if i >= nl else 0.0)
    fig, axs = plt.subplots(1, 2, figsize=(5.8, 3.75), sharey=True)
    for ax, (name, vals) in zip(axs, (("Dataset references", ours), ("OmniRetarget references", omni))):
        for i, task in enumerate(order):
            for j, rb in enumerate(ROBOTS):
                key = (task, rb)
                if task in hand:
                    txt, col, tc = ("n/a", GREY, MUTED) if rb == "T800" else (("0*", "#f6f5f2", INK2) if name.startswith("Dataset") else ("–", "white", MUTED))
                elif key not in ours:
                    txt, col, tc = "n/a", GREY, MUTED
                elif vals.get(key) is None:
                    txt, col, tc = "–", "white", MUTED
                else:
                    v = vals[key]; txt = f"{v:.2f}"; col = cmap(v); tc = "white" if v > 0.55 else INK
                y = ypos(i)
                ax.add_patch(FancyBboxPatch((j + 0.06, y + 0.07), 0.88, 0.86, boxstyle="round,pad=0,rounding_size=0.12",
                                            fc=col, ec="none"))
                ax.text(j + 0.5, y + 0.5, txt, ha="center", va="center", fontsize=7, color=tc,
                        fontweight="bold" if txt not in ("n/a", "–", "0*") and float(txt) >= 0.995 else "normal")
        ax.set_xlim(0, 4); ax.set_ylim(ypos(len(order) - 1) + 1.05, -0.05)
        ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
        ax.set_xticks(np.arange(4) + 0.5); ax.set_xticklabels([RNAME[r].replace("ZhiXinger ", "ZX ") for r in ROBOTS])
        ax.set_yticks([ypos(i) + 0.5 for i in range(len(order))]); ax.set_yticklabels([AB[t] for t in order])
        ax.tick_params(length=0, pad=2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(name, pad=16, fontweight="bold", color=INK)
    # group labels to the right of the second panel
    ax = axs[1]
    for y0, y1, lab in ((0.07, nl - 0.07, "foot and low\nhand support"), (ypos(nl) + 0.07, ypos(len(order) - 1) + 0.93, "body weight\non the hands")):
        ax.plot([4.12, 4.12], [y0, y1], color=INK2, lw=0.8, clip_on=False, solid_capstyle="butt")
        ax.text(4.22, (y0 + y1) / 2, lab, rotation=90, ha="left", va="center", fontsize=6.5, color=INK2, clip_on=False,
                multialignment="center")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig4_tracking")


# ------------------------------------------------------------------------------------------------- figure 5
def fig5(example="GapJumpVault-Large_027_B"):
    plt = mpl()
    z = np.load(os.path.join(RES, "b3", "clips", example + ".npz"))
    bw = float(z["mass"]) * 9.81; fps = float(z["fps"])
    meas = z["meas"] / bw; phys = z["pred_phys"] / bw; gl = z["pred_glm"] / bw
    k = int(np.argmax(np.isfinite(meas).sum(0)))
    t = np.arange(len(meas)) / fps
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.1), gridspec_kw=dict(width_ratios=[1.7, 1]))
    ax = axs[0]
    fin = np.nonzero(np.isfinite(meas[:, k]))[0]
    sel = (t >= t[fin[0]] - 0.6) & (t <= t[fin[-1]] + 0.6)
    ax.plot(t[sel], phys[sel, k], color=C1, lw=0.9, label="physics baseline")
    ax.plot(t[sel], gl[sel, k], color=C2, lw=0.9, label="GroundLinkNet")
    ax.plot(t[sel], meas[sel, k], color=INK, lw=1.3, label="force plate")
    ax.set_ylim(top=max(np.nanmax(meas[sel, k]), phys[sel, k].max(), gl[sel, k].max()) * 1.3)
    ax.set_xlabel("time (s)"); ax.set_ylabel(("left" if k == 0 else "right") + " foot vertical GRF (BW)")
    ax.legend(frameon=False, loc="upper left", ncol=3, handlelength=1.4, columnspacing=1.0)
    ax.set_title(f"(a) {AB[example.rsplit('_', 2)[0]]} trial", loc="left")
    head, hdr, rows = md_tables(os.path.join(RES, "b3", "summary.md"))[0]
    lab = {"single support": "single support", "double support": "double support", "landing (0.1 s)": "landing (0.1 s)"}
    ph = [(lab[r[0]], float(r[2]), float(r[4])) for r in rows if r[0] in lab]
    ax = axs[1]
    x = np.arange(len(ph)); w = 0.36
    ax.bar(x - w / 2 - 0.01, [p[1] for p in ph], w, color=C1, label="physics baseline")
    ax.bar(x + w / 2 + 0.01, [p[2] for p in ph], w, color=C2, label="GroundLinkNet")
    for xi, p in zip(x, ph):
        ax.text(xi - w / 2, p[1] + 0.03, f"{p[1]:.2f}", ha="center", fontsize=6.5, color=INK)
        ax.text(xi + w / 2, p[2] + 0.03, f"{p[2]:.2f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([p[0] for p in ph]); ax.set_ylabel("per-foot RMSE (BW)")
    ax.set_ylim(top=max(max(p[1], p[2]) for p in ph) * 1.18)
    ax.legend(frameon=False, loc="upper left", handlelength=1.0, handleheight=0.8, borderaxespad=0.2)
    ax.set_title("(b) all trials", loc="left")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig5_grf_estimation")


# ------------------------------------------------------------------------------------------------- tables
def write_table(name, header, rows, caption):
    md = [f"<!-- {caption} -->", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    open(os.path.join(TAB, name + ".md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$").replace("×", r"$\times$")
    tex = [r"\begin{table}[t]", r"\centering", r"\caption{" + esc(caption) + "}", r"\small",
           r"\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}", r"\toprule", " & ".join(esc(h) for h in header) + r" \\",
           r"\midrule"] + [" & ".join(esc(c) for c in r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")
    print("table", name)


def obstacle_dims(task):
    g = json.load(open(os.path.join(P3, "obstacles", task, "geometry.json"), encoding="utf-8"))
    import mujoco
    prims = [p for p in g["primitives"] if not p.get("zone") and not p["name"].startswith("plate")]
    if not prims:      # 3PR / 5PR: the force plates on the floor are the stakes
        return None
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for p in prims:
        if p["type"] == "box":
            c, h = np.array(p["c"], float), np.array(p["h"], float)
            q = np.zeros(4)   # same rotation as retarget.obstacle_model / render_rollout_video.build_scene
            mujoco.mju_euler2Quat(q, np.deg2rad([p.get("roll", 0.0), -p.get("pitch", 0.0), p.get("yaw", 0.0)]), "xyz")
            Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, q); Rm = Rm.reshape(3, 3)
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
            pts = c + corners @ Rm.T
            lo = np.minimum(lo, pts.min(0)); hi = np.maximum(hi, pts.max(0))
        else:
            a, b = np.array(p["a"], float), np.array(p["b"], float)
            lo = np.minimum(lo, np.minimum(a, b) - p["r"]); hi = np.maximum(hi, np.maximum(a, b) + p["r"])
    return hi - np.maximum(lo, [-np.inf, -np.inf, 0.0])


def tables():
    # table 2: tasks
    tc = os.path.join(P3, "release_ObstacleForce", "tasks.csv")
    rows = []
    if os.path.exists(tc):
        for r in csv.DictReader(open(tc, encoding="utf-8")):
            r["task"] = r.get("configuration") or r["task"]
            d = obstacle_dims(r["task"])
            rows.append([AB[r["task"]], r["task"], "stakes = force plates on the floor" if d is None else f"{d[0]:.1f} × {d[1]:.1f} × {d[2]:.2f}", r["plates"], r["S1"], r["S2"],
                         r["S3"], r["S4"], r["trials"], r["duration_min"]])
        rows.sort(key=lambda x: TASKS.index(x[1]))
        tot = ["Total", "", "", "", *[sum(int(r[i]) for r in rows) for i in range(4, 9)], round(sum(float(r[9]) for r in rows), 1)]
        write_table("table2_tasks", ["", "Task", "Obstacle extent L × W × H (m)", "Plates", "S1", "S2", "S3", "S4", "Trials",
                                     "Duration (min)"], rows + [tot],
                    "Tasks and trials. Obstacle extent: bounding box of the reconstructed obstacle geometry (force plates excluded).")
    # table 3: reference quality, dataset / OmniRetarget
    tabs = md_tables(os.path.join(RES, "quality", "omni_v1_vs_release2_four_robots.md"))
    keep = ["GRF error (BW, mean)", "dynamics residual p95 (BW)", "stance-foot skate max (m)", "sole penetration max (mm)",
            "obstacle penetration max (mm)", "joint speed over limit (%)", "torque / limit p95", "leg fidelity (deg)",
            "arm fidelity (deg)", "trunk fidelity (deg)"]
    rows = []
    per_task = {}
    for head, hdr, rr in tabs:
        rb = head.split(" ")[0]
        if hdr[0] == "metric":
            d = {r[0]: (r[1], r[2]) for r in rr}
            rows.append([RNAME[rb]] + [f"{d[k][0]} / {d[k][1]}" for k in keep])
        elif hdr[0] == "task":
            for r in rr:
                per_task[(r[0], rb)] = r
    write_table("table3_quality", ["Robot", "GRF err. (BW)", "Residual p95 (BW)", "Skate (m)", "Sole pen. (mm)",
                                   "Obst. pen. (mm)", "Joint speed > limit (%)", "Torque/limit p95", "Leg (°)", "Arm (°)",
                                   "Trunk (°)"], rows,
                "Robot reference quality, median over all trials: dataset references / OmniRetarget.")
    # table S1: per task
    v1 = md_tables(os.path.join(RES, "human_validation", "summary.md"))
    sync = {r[0]: r for h, hd, rr in v1 if hd[:2] == ["task", "touchdowns"] for r in rr}
    newton = {r[0]: r for h, hd, rr in v1 if hd[:3] == ["task", "frames", "RMSE_BW"] for r in rr}
    b3 = {r[0]: r for h, hd, rr in md_tables(os.path.join(RES, "b3", "summary.md")) if hd[0] == "task" and len(hd) == 5 for r in rr}
    cov = force_coverage()
    rows = []
    for task in TASKS:
        s, nw, b = sync.get(task), newton.get(task), b3.get(task)
        rows.append([AB[task], s[2] if s else "", nw[2] if nw else "", cov.get(task, "")]
                    + [per_task[(task, rb)][2] if (task, rb) in per_task else "" for rb in ROBOTS]
                    + [per_task[(task, rb)][4] if (task, rb) in per_task else "" for rb in ROBOTS]
                    + ([b[2], b[3]] if b else ["", ""]))
    write_table("tableS1_per_task", ["Task", "Touchdown sync (ms)", "Newton RMSE (BW)", "Force coverage (%)"]
                + [f"GRF err. {RNAME[r]} (BW)" for r in ROBOTS] + [f"Obst. pen. {RNAME[r]} (mm)" for r in ROBOTS]
                + ["B3 physics (BW)", "B3 GroundLinkNet (BW)"], rows,
                "Per-task results: human-side validation (median touchdown sync, Newton RMSE), reference quality "
                "(median GRF error and obstacle penetration of the dataset references) and GRF estimation from motion "
                "(per-foot RMSE, hand-support frames excluded).")


def force_coverage():
    """Median per configuration of the share of contact frames (any foot or hand in contact) that are fully measured,
    from the released human/<Task>/<trial>/contacts.csv."""
    import glob
    import pandas as pd
    root = os.environ.get("OBSTACLEFORCE_DATA", os.path.join(P3, "release_ObstacleForce"))
    out = {}
    for task in TASKS:
        v = []
        for f in glob.glob(os.path.join(root, "human", task, "*", "contacts.csv")):
            d = pd.read_csv(f, usecols=["left_foot", "right_foot", "left_hand", "right_hand", "fully_measured"])
            c = int((d[["left_foot", "right_foot", "left_hand", "right_hand"]].sum(axis=1) > 0).sum())
            if c:
                v.append(100.0 * d["fully_measured"].sum() / c)
        if v:
            out[task] = f"{float(np.median(v)):.1f}"
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["fig1", "fig3", "fig4", "fig5", "tables"]
    for w in which:
        globals()[w]()
