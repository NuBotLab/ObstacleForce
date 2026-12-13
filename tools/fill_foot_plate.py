"""Fill the foot_plate field (T x 2, force plate under each foot, -1 = none) of every released robot reference from the
plate assignment of the human data (human/<Task>/<trial>/contacts.csv: left_foot_plate, right_foot_plate).  The
references share the frame clock of the human trial.: the field was -1 everywhere in the first build.

  uv run --no-project --python 3.11 --with numpy --with pandas python -I tools/fill_foot_plate.py <dataset root> [--dry]
"""
import glob, os, sys
import numpy as np
import pandas as pd


def main():
    root = sys.argv[1]
    dry = "--dry" in sys.argv
    cache, n = {}, 0
    for f in sorted(glob.glob(os.path.join(root, "robots", "*", "*", "*", "*.npz"))):
        task, clip = os.path.basename(os.path.dirname(f)), os.path.basename(f)[:-4]
        if clip not in cache:
            c = pd.read_csv(os.path.join(root, "human", task, clip, "contacts.csv"), usecols=["left_foot_plate", "right_foot_plate"])
            cache[clip] = c[["left_foot_plate", "right_foot_plate"]].to_numpy().astype(np.int64)
        fp = cache[clip]
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        if len(d["qpos"]) != len(fp):
            raise SystemExit(f"frame count differs: {f} {len(d['qpos'])} vs {len(fp)}")
        n += 1
        if dry:
            continue
        d["foot_plate"] = fp
        tmp = f[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, **d)
        os.replace(tmp, f)
    print(f"{n} references {'checked' if dry else 'written'}")


if __name__ == "__main__":
    main()
