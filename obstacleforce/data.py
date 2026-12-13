"""Loaders for the ObstacleForce dataset (numpy only).

    import obstacleforce as of
    ds = of.Dataset("/path/to/ObstacleForce")
    trial = ds.trial("GapJumpVault-Small_017_B")
    trial.forces["p3_Fy"]          # vertical force of plate 3 on the motion clock (N)
    trial.joint_positions()        # (T, J, 3) skeleton joint positions in m, laboratory frame (Y up)
    ref = ds.reference("G1", "GapJumpVault-Small_017_B", kind="Dynamic")
    ref["qpos"]                    # (T, 7 + n): base position, base quaternion (w, x, y, z), joint angles
"""
from __future__ import annotations

import csv
import hashlib
import json
import os

import numpy as np

from .bvh import forward_kinematics, load_bvh

ROBOTS = ("G1", "ZhiXinger", "ZhiXingerLite", "T800")
ROBOT_XML = {"G1": "g1_mjlab_full.xml", "ZhiXinger": "z2_pro_mjlab.xml", "ZhiXingerLite": "z2_lite_mjlab.xml",
             "T800": "t800_mjlab.xml"}


def read_csv(path):
    """CSV file -> dict of columns. Numeric columns become float arrays (empty cells = nan)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    out = {}
    for j, h in enumerate(head):
        col = [r[j] if j < len(r) else "" for r in body]
        try:
            out[h] = np.array([float(v) if v != "" else np.nan for v in col])
        except ValueError:
            out[h] = np.array(col, dtype=object)
    return out


def read_table(path):
    """CSV file -> list of row dicts (strings)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class Trial:
    """One human trial: ``human/<Configuration>/<trial>/``."""

    def __init__(self, root, clip, configuration):
        self.clip = clip
        self.configuration = configuration
        self.dir = os.path.join(root, "human", configuration, clip)
        self._cache = {}

    def _get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @property
    def events(self):
        return self._get("events", lambda: json.load(open(os.path.join(self.dir, "events.json"), encoding="utf-8")))

    @property
    def qc(self):
        return self._get("qc", lambda: json.load(open(os.path.join(self.dir, "qc.json"), encoding="utf-8")))

    @property
    def forces(self):
        """Per-plate forces and CoP on the motion clock (120 Hz), laboratory frame: ``p<id>_Fx/Fy/Fz`` (N, Fy
        vertical), ``p<id>_CoPx/CoPy/CoPz`` (m) and the source flag ``p<id>_src``."""
        return self._get("f120", lambda: read_csv(os.path.join(self.dir, "forces_120hz.csv")))

    @property
    def forces_1000hz(self):
        """Raw 1000 Hz plate stream in plate-local axes with ``mocap_frame`` and ``bvh_frame`` of every sample."""
        return self._get("f1000", lambda: read_csv(os.path.join(self.dir, "forces_1000hz.csv")))

    @property
    def contacts(self):
        """Foot and hand contact labels, plate under each foot, ``fully_measured`` and the total measured GRF."""
        return self._get("contacts", lambda: read_csv(os.path.join(self.dir, "contacts.csv")))

    @property
    def plates(self):
        return [int(k[1:-3]) for k in self.forces if k.startswith("p") and k.endswith("_Fy")]

    def bvh(self):
        """(joints, channels, frame_time) of ``motion.bvh``."""
        return self._get("bvh", lambda: load_bvh(os.path.join(self.dir, "motion.bvh")))

    def joint_positions(self):
        """(names, positions): skeleton joint positions (T, J, 3) in m, laboratory frame (X lateral, Y up, Z along
        the course)."""
        joints, data, _ = self.bvh()
        return [j["name"] for j in joints], forward_kinematics(joints, data) / 100.0

    def vertical_grf(self):
        """Sum of the vertical plate forces per frame (N). Includes the static load of plates that carry an
        obstacle, see ``contacts['grf_Y']`` for the measured GRF with that load removed."""
        f = self.forces
        return np.nansum(np.stack([f[f"p{p}_Fy"] for p in self.plates], 1), 1)


class Dataset:
    """Root folder of the dataset (the folder that contains ``README.md`` and ``trials.csv``)."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        if not os.path.exists(os.path.join(self.root, "trials.csv")):
            raise FileNotFoundError(f"trials.csv not found in {self.root}")
        self.trials = read_table(os.path.join(self.root, "trials.csv"))
        self.subjects = {r["subject"]: r for r in read_table(os.path.join(self.root, "subjects.csv"))}
        self.configurations = read_table(os.path.join(self.root, "tasks.csv"))
        self._by_clip = {r["clip"]: r for r in self.trials}

    def clips(self, configuration=None, subject=None):
        return [r["clip"] for r in self.trials
                if (configuration is None or r["task"] == configuration) and (subject is None or r["subject"] == subject)]

    def trial(self, clip):
        return Trial(self.root, clip, self._by_clip[clip]["task"])

    def body_mass(self, clip):
        return float(self.subjects[self._by_clip[clip]["subject"]]["body_mass_kg"])

    def reference(self, robot, clip, kind="Dynamic"):
        """Robot reference as a dict of arrays (``qpos``, ``fps``, ``joint_names``, ``scale``, contact labels)."""
        assert robot in ROBOTS and kind in ("Kinematic", "Dynamic")
        p = os.path.join(self.root, "robots", robot, kind, self._by_clip[clip]["task"], clip + ".npz")
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def reference_report(self, robot, clip, kind=None):
        """Quality report of a trial. Both references share one report file, stored next to the dynamic reference:
        its "step1" entry holds the metrics of the kinematic and "step2" those of the dynamic reference. kind=None
        returns the whole report, kind="Kinematic" or "Dynamic" only the metrics of that reference."""
        p = os.path.join(self.root, "robots", robot, "Dynamic", self._by_clip[clip]["task"], clip + "_report.json")
        rep = json.load(open(p, encoding="utf-8"))
        if kind is None:
            return rep
        key = {"Kinematic": "step1", "Dynamic": "step2"}.get(kind)
        if key is None:
            raise ValueError(f"kind must be None, 'Kinematic' or 'Dynamic', got {kind!r}")
        return rep[key]

    def robot_xml(self, robot):
        return os.path.join(self.root, "robots", robot, "model", ROBOT_XML[robot])

    def geometry(self, configuration):
        """Obstacle geometry of a configuration (human scale, robot frame: x along the course, z up, m)."""
        return json.load(open(os.path.join(self.root, "obstacles", configuration, "geometry.json"), encoding="utf-8"))

    def verify(self, progress=True):
        """Check every file against SHA256SUMS.txt. Returns the list of files that are missing or differ."""
        bad = []
        lines = open(os.path.join(self.root, "SHA256SUMS.txt"), encoding="utf-8").read().splitlines()
        for i, line in enumerate(lines):
            digest, rel = line.split("  ", 1)
            p = os.path.join(self.root, rel)
            if not os.path.exists(p):
                bad.append(rel)
                continue
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != digest:
                bad.append(rel)
            if progress and (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(lines)} files checked")
        return bad
