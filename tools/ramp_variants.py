"""BeamTraverse ramp variants (decision; the default geometry.json is NOT changed):
  geometry_rampw.json : ramp board widened to W (default 0.60 m), slope unchanged.
  geometry_ramp25.json: ramp board W wide AND slope lowered to A (default 25 deg); the high end (where it meets the beam)
                        stays, the low end moves back along the run-up; force plates now under the board are dropped.
Used with env P3_GEO=<file> (retarget.py --obstacles and benchmark/p3_tasks.py); for the 25 deg variant the human motion is
remapped onto the new ramp by retarget.py (env RT_RAMP_REMAP=1).
  python tools/ramp_variants.py <workspace root> [W] [A]
"""
import json, math, os, sys

root = sys.argv[1]
W = float(sys.argv[2]) if len(sys.argv) > 2 else 0.60
A = float(sys.argv[3]) if len(sys.argv) > 3 else 25.0


def top_line(p):
    """(x_lo, x_hi, z(x)) of the ramp top surface centre line (box pitched about y, rising towards +x)."""
    P = math.radians(p["pitch"]); cx, cz = p["c"][0], p["c"][2]; h0, h2 = p["h"][0], p["h"][2]
    tx, tz = cx - h2 * math.sin(P), cz + h2 * math.cos(P)          # centre of the top face
    return tx - h0 * math.cos(P), tx + h0 * math.cos(P), (lambda x: tz + (x - tx) * math.tan(P))


for task in ("BeamTraverse-Large", "BeamTraverse-Small"):
    d = os.path.join(root, "obstacles", task)
    g = json.load(open(os.path.join(d, "geometry.json"), encoding="utf-8"))
    rp = [p for p in g["primitives"] if p["name"] == "ramp"][0]
    # widened
    gw = json.loads(json.dumps(g)); r = [p for p in gw["primitives"] if p["name"] == "ramp"][0]
    r["h"][1] = W / 2; r["source"] = f"variant: board widened to {W:.2f} m (was {2 * rp['h'][1]:.2f}); " + rp.get("source", "")
    gw["version"] = g["version"] + f" | variant rampw: ramp board {W:.2f} m wide (tools/ramp_variants.py)"
    json.dump(gw, open(os.path.join(d, "geometry_rampw.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    # widened + lower slope, same high end
    x_lo, x_hi, z = top_line(rp); z_hi = z(x_hi); Q = math.radians(A)
    nx_lo = x_hi - z_hi / math.tan(Q); h0 = (x_hi - nx_lo) / 2 / math.cos(Q); h2 = rp["h"][2]
    tx = (x_hi + nx_lo) / 2; tz = z_hi / 2
    g2 = json.loads(json.dumps(gw)); prims = []
    for p in g2["primitives"]:
        if p["name"] == "ramp":
            p = dict(p, c=[tx + h2 * math.sin(Q), p["c"][1], tz - h2 * math.cos(Q)], h=[h0, W / 2, h2], pitch=A)
            p["source"] = f"variant: {W:.2f} m wide, slope {A:.0f} deg (was {rp['pitch']:.1f}), high end kept at x {x_hi:.2f} z {z_hi:.3f}, low end x {nx_lo:.2f} (was {x_lo:.2f})"
        elif p["name"].startswith("plate") and p["type"] == "box" and nx_lo - 0.3 < p["c"][0] < x_lo + 0.3:
            print(task, "drop", p["name"], "(under the new ramp)"); continue
        prims.append(p)
    g2["primitives"] = prims
    g2["version"] = g["version"] + f" | variant ramp{A:.0f}: ramp {W:.2f} m wide, {A:.0f} deg, same high end (tools/ramp_variants.py)"
    json.dump(g2, open(os.path.join(d, f"geometry_ramp{A:.0f}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{task}: old ramp x {x_lo:.2f}..{x_hi:.2f} slope {rp['pitch']:.1f}; new x {nx_lo:.2f}..{x_hi:.2f} slope {A:.0f}, top z {z_hi:.3f}, length {2*h0:.2f} m")
