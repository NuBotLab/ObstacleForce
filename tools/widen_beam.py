"""BeamTraverse geometry v1.1 (decision): the beam becomes a flat-top square beam 0.35 m wide (human
scale), as the custom-built props will be.  Top height, length, line (yaw), ramp, posts / legs and plates unchanged.
  BeamTraverse-Large: log (capsule r 0.075, top 1.284 m) -> box 0.35 m wide x 0.15 m deep, same axis and top.
  BeamTraverse-Small: square beam 0.15 m -> 0.35 m wide, same top 0.955 m and depth.
The v1 geometry is kept as geometry_v1_narrow.json (input of this script).
  python tools/widen_beam.py <workspace root> [width_m]
"""
import json, math, os, shutil, sys

root = sys.argv[1]
W = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
for task in ("BeamTraverse-Large", "BeamTraverse-Small"):
    d = os.path.join(root, "obstacles", task)
    src = os.path.join(d, "geometry_v1_narrow.json")
    if not os.path.exists(src):
        shutil.copyfile(os.path.join(d, "geometry.json"), src)
    g = json.load(open(src, encoding="utf-8"))
    out = []
    for p in g["primitives"]:
        if p["name"] == "beam":
            if p["type"] == "cap":                     # log -> flat-top box on the same axis, same top
                (ax, ay, az), (bx, by, bz), r = p["a"], p["b"], p["r"]
                L = math.hypot(bx - ax, by - ay)
                q = dict(name="beam", type="box", c=[(ax + bx) / 2, (ay + by) / 2, (az + bz) / 2 + r - r],
                         h=[L / 2, W / 2, r], yaw=math.degrees(math.atan2(by - ay, bx - ax)))
                q["c"][2] = (az + bz) / 2 + r - q["h"][2]  # top = axis + r (as the log)
            else:
                q = dict(p); q["h"] = [p["h"][0], W / 2, p["h"][2]]
            q["source"] = f"v1.1: flat-top beam {W:.2f} m wide (custom props); was: " + p.get("source", p["type"])
            out.append(q)
        else:
            out.append(p)
    g["primitives"] = out
    g["version"] = f"v1.1: v1 with the beam widened to a {W:.2f} m flat-top square beam (tools/widen_beam.py); v1 kept as geometry_v1_narrow.json"
    json.dump(g, open(os.path.join(d, "geometry.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    b = [p for p in out if p["name"] == "beam"][0]
    print(task, "beam", {k: b[k] for k in ("c", "h", "yaw") if k in b}, "top %.3f" % (b["c"][2] + b["h"][2]))
