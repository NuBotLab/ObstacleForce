"""Plot the plate forces, the contact labels and the pelvis height of one trial.

  python examples/plot_trial.py <dataset root> GapJumpVault-Small_017_B [--out trial.png]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import obstacleforce as of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("clip")
    ap.add_argument("--out", help="save the figure instead of showing it")
    a = ap.parse_args()

    import matplotlib
    if a.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds = of.Dataset(a.root)
    tr = ds.trial(a.clip)
    mass = ds.body_mass(a.clip)
    bw = mass * 9.81
    f, c = tr.forces, tr.contacts
    t = f["time_s"]
    names, X = tr.joint_positions()

    fig, axs = plt.subplots(3, 1, figsize=(8, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
    for p in tr.plates:
        fy = f[f"p{p}_Fy"]
        if np.nanmax(np.nan_to_num(fy)) > 50:
            axs[0].plot(t, fy / bw, lw=1, label=f"plate {p}")
    grf = c["grf_Y"] / bw
    axs[0].plot(t, grf, "k", lw=1.6, label="measured GRF (fully measured frames)")
    axs[0].set_ylabel("vertical force (BW)")
    axs[0].legend(fontsize=7, ncol=3, frameon=False)
    axs[0].set_title(f"{a.clip}  ({tr.events['subject']}, {mass:.1f} kg)")

    for k, (col, y) in enumerate((("left_foot", 3), ("right_foot", 2), ("left_hand", 1), ("right_hand", 0))):
        on = c[col] > 0.5
        axs[1].fill_between(t, y + 0.1, y + 0.9, where=on, step="mid", color=f"C{k}", lw=0)
    axs[1].set_yticks([0.5, 1.5, 2.5, 3.5])
    axs[1].set_yticklabels(["right hand", "left hand", "right foot", "left foot"])
    axs[1].set_ylim(0, 4)

    axs[2].plot(t, X[:, names.index("Hips"), 1], "k", lw=1)
    axs[2].set_ylabel("pelvis height (m)")
    axs[2].set_xlabel("time (s)")
    fig.tight_layout()
    if a.out:
        fig.savefig(a.out, dpi=150)
        print("saved", a.out)
    else:
        plt.show()


if __name__ == "__main__":
    main()
