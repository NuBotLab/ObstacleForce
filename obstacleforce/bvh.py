"""Minimal BVH reader and forward kinematics (numpy only)."""
from __future__ import annotations

import numpy as np


def load_bvh(path):
    """Return (joints, channels, frame_time).

    joints: list of dicts with ``name``, ``parent`` (index, -1 for the root), ``offset`` (cm) and ``channels``.
    End sites are included as joints named ``<parent>_end`` without channels.
    channels: (T, C) array of the channel values (positions in cm, rotations in degrees).
    """
    lines = open(path, encoding="utf-8").read().split("\n")
    joints, stack, i = [], [], 0
    while not lines[i].strip().startswith("MOTION"):
        t = lines[i].split()
        if t and t[0] in ("ROOT", "JOINT"):
            joints.append(dict(name=t[1], parent=stack[-1] if stack else -1, offset=np.zeros(3), channels=[]))
        elif t and t[0] == "End":
            joints.append(dict(name=joints[stack[-1]]["name"] + "_end", parent=stack[-1], offset=np.zeros(3),
                               channels=[]))
        elif t and t[0] == "{":
            stack.append(len(joints) - 1)
        elif t and t[0] == "}":
            stack.pop()
        elif t and t[0] == "OFFSET":
            joints[-1]["offset"] = np.array(list(map(float, t[1:4])))
        elif t and t[0] == "CHANNELS":
            joints[-1]["channels"] = t[2:]
        i += 1
    nf = int(lines[i + 1].split()[1])
    dt = float(lines[i + 2].split()[2])
    data = np.array([list(map(float, ln.split())) for ln in lines[i + 3:i + 3 + nf] if ln.strip()])
    return joints, data, dt


def _rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3))
    if axis == "X":
        R[:, 0, 0] = 1; R[:, 1, 1] = c; R[:, 1, 2] = -s; R[:, 2, 1] = s; R[:, 2, 2] = c
    elif axis == "Y":
        R[:, 1, 1] = 1; R[:, 0, 0] = c; R[:, 0, 2] = s; R[:, 2, 0] = -s; R[:, 2, 2] = c
    else:
        R[:, 2, 2] = 1; R[:, 0, 0] = c; R[:, 0, 1] = -s; R[:, 1, 0] = s; R[:, 1, 1] = c
    return R


def forward_kinematics(joints, data):
    """Global joint positions (T, J, 3) in the BVH frame and units (laboratory frame, Y up, cm)."""
    n = len(data)
    P, G, col = {}, {}, 0
    for j, J in enumerate(joints):
        R = np.tile(np.eye(3), (n, 1, 1))
        pos = np.tile(J["offset"], (n, 1))
        for c in J["channels"]:
            v = data[:, col]
            col += 1
            if c.endswith("position"):
                pos[:, "XYZ".index(c[0])] = v
            else:
                R = R @ _rot(c[0], np.deg2rad(v))
        if J["parent"] < 0:
            G[j], P[j] = R, pos
        else:
            p = J["parent"]
            P[j] = P[p] + np.einsum("nij,nj->ni", G[p], pos)
            G[j] = G[p] @ R
    return np.stack([P[j] for j in range(len(joints))], 1)
