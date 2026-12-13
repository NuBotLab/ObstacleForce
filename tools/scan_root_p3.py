"""Scan BVH (human) and jpos (vendor G1) root tracks for teleports: frame-0 jumps, a jump right after a held
(frozen) run, and implausible root speeds.  -> stdout
  uv run --no-project --python 3.11 --with numpy --with scipy python -I tools/scan_root_p3.py <root> [human m/s threshold]
"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fix_p3 as F

ROOT = sys.argv[1]
THR = float(sys.argv[2]) if len(sys.argv) > 2 else 9.0
for bvh in sorted(glob.glob(os.path.join(ROOT, "Human metrics", "Data", "*", "BVH", "*.bvh"))):
    clip = os.path.basename(bvh)[:-4]
    B = F.read_bvh(bvh); D = B["data"]
    fps = 1.0 / float(B["ft"].split()[-1])
    root = D[:, B["pos"][:3]] / 100.0
    sp = np.linalg.norm(np.diff(root, axis=0), axis=1) * fps
    same = np.all(np.abs(np.diff(D, axis=0)) < 1e-9, axis=1)
    out = []
    for f in np.where(sp > THR)[0]:
        h = 0
        while f - 1 - h >= 0 and same[f - 1 - h]:
            h += 1
        out.append(f"{f}:{sp[f]:.0f}m/s hold{h}")
    if out:
        print(clip, len(D), " ".join(out[:8]), flush=True)
