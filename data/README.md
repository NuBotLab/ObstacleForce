# ObstacleForce

Human obstacle traversal with synchronized ground reaction forces and force-informed humanoid references.

ObstacleForce contains 465 trials (103 min) of four subjects in nine obstacle-traversal tasks and 14 configurations,
captured with a 60-camera optical motion capture system (120 Hz) synchronized with nine force plates (1000 Hz)
placed at the footholds on and around the obstacles. Every trial comes with its reconstructed obstacle geometry,
contact labels and events, and with kinematic and dynamic references for four humanoid robots (Unitree G1,
ZhiXinger Pro, ZhiXinger Lite, EngineAI T800) and robot-scaled MuJoCo scenes.

- Paper: *ObstacleForce: Human Obstacle Traversal with Ground Reaction Forces and Force-Informed Humanoid
  References* (citation below)
- Data and code: https://github.com/cattt36/ObstacleForce (data in release v1.0; loaders, examples, processing,
  validation and benchmark in the repository)

## Download

Release v1.0 of the GitHub repository holds `human.zip`, `obstacles.zip`, `robots.zip`, `benchmark.zip` and the
top-level files. `python download_data.py <folder>` in the repository downloads and checks all of them and unzips
the archives into one folder, which gives the layout below. By hand: unzip all archives next to the top-level files,
then run `sha256sum -c SHA256SUMS.txt`.

## Layout

```
ObstacleForce/
  README.md  LICENSE  SHA256SUMS.txt
  subjects.csv  tasks.csv  trials.csv          metadata
  removed_trials.csv  repair_log.csv           data cleaning record
  human/<Configuration>/<trial>/               motion, forces, contacts, events, quality record
  obstacles/<Configuration>/                   obstacle geometry and MuJoCo scene (human scale)
  robots/<Robot>/                              robot model and references
  benchmark/                                   references, scenes, protocol and results of the tracking benchmark
```

Folder names under `human/`, `obstacles/`, `robots/` and `benchmark/scenes/` are the configuration names of
`tasks.csv` (e.g. `BeamTraverse-Large`). A **task** is one of the nine movement types (3PR, 5PR, CT, BT, GJV, WCO,
PDC, WPT, OHL), a **configuration** one of its 14 variants (BT, GJV, WCO, PDC and OHL in a large (L) and a small (S)
version).

## Trials, subjects and configurations

- **Trial ID** `<Configuration>_<nnn>_<code>`, e.g. `GapJumpVault-Small_017_B`. The code letter is the capture-session
  code. Code C belongs to two different persons: S4 in BeamTraverse-Large/-Small and CrouchedTraverse, S3 in all
  other configurations. Use the `subject` column of `trials.csv`.
- `subjects.csv`: subject, session code, sex, age, height, body mass, number of trials.
- `tasks.csv`: configuration, abbreviation used in the paper, task, description, trials per subject, duration and
  number of force plates.
- `trials.csv`: one row per trial with configuration, subject, frames, duration, number of plates and plate runs,
  frames with fully measured support and with contact, and the alignment values (`align_k`, `stream_offset`, see
  `events.json`).
- `removed_trials.csv`: the 19 captured trials that are not released, with the reason.
- `repair_log.csv`: the skeleton repairs applied to every released trial (frozen lead-in frames cut, repeated
  frames interpolated, short glitches bridged, root jumps repaired). `repaired = 1` for 335 of the 465 trials.

## Coordinate frames, units and clocks

| Data | Frame | Units |
|---|---|---|
| Human data (BVH, forces, CoP, contacts) | laboratory: X lateral, **Y up**, Z along the course | BVH in cm, forces in N, CoP in m |
| Raw 1000 Hz plate stream | plate-local axes | N, N m, m |
| Robot references, obstacle geometry, scenes | right-handed: **x along the course** (= lab Z), y lateral (= lab X), **z up** | m, rad |

Rows of `forces_120hz.csv` and `contacts.csv` are BVH frames (120 Hz). Every sample of `forces_1000hz.csv` carries
the BVH frame it belongs to (`bvh_frame`).

## Human trial folder `human/<Configuration>/<trial>/`

| File | Content |
|---|---|
| `motion.bvh` | solved skeleton, 120 Hz, lab frame |
| `forces_120hz.csv` | per plate `p<id>_Fx, p<id>_Fy` (vertical), `p<id>_Fz, p<id>_CoPx, p<id>_CoPy, p<id>_CoPz` in the lab frame and the source flag `p<id>_src`: 0 = no data, 1 = export of the motion capture software at the motion frame rate, 2 = vertical force filled from the 1000 Hz stream (horizontal components empty) |
| `forces_1000hz.csv` | raw plate stream: `p<id>_Fx … p<id>_Mz, p<id>_CoPx, p<id>_CoPy` in plate-local axes, with `mocap_frame` and `bvh_frame` |
| `contacts.csv` | left/right foot and hand contact (0/1), plate under each foot (−1 = none), `fully_measured` (every supporting foot on a loaded plate and no hand contact) and the total measured GRF in the lab frame on those frames |
| `events.json` | body mass, alignment (BVH frame − mocap frame, 1000 Hz stream offset), plate runs with the assigned foot, event-table entries from the capture (each foot contact on a plate: `foot`, `plate`, `mocap_frame`), CoP-based foot corrections, plates that carry part of an obstacle |
| `qc.json` | quality-control record and the repairs applied to the trial |

Plates listed in `plates_carrying_obstacles` (`events.json`) carry part of an obstacle. The per-plate forces in
`forces_120hz.csv` and `forces_1000hz.csv` include its static load, which is subtracted in the total measured GRF
of `contacts.csv`.

Plate ids are the same in all files of a trial (`forces_120hz.csv`, `forces_1000hz.csv`, `contacts.csv`, `events.json`,
`geometry.json`). In OverheadLadder-Small trials 102–140, the motion-capture export omits plate 3 of the raw plate
stream and numbers plates 4–8 as 3–7. The ids of the raw stream and of the event table of these trials are mapped to
the export numbering.

## Obstacles `obstacles/<Configuration>/`

`geometry.json`: the obstacle primitives of the course reconstructed from the motion and the force plates (robot
frame, human scale, m), boxes (`type` = `box`, center `c`, half-size `h`, `yaw`, optionally `pitch` or `roll`) and
capsules (`type` = `cap`, end points `a`, `b`, radius `r`), with notes on the reconstruction.
BeamTraverse-Large/-Small: the beam in `geometry.json` is widened to a 0.35 m flat-top beam for the robots (used by
all robot references, scenes and the benchmark). `geometry_v1_narrow.json` holds the beam at capture, a log of
0.15 m diameter (BT-L) or a beam 0.15 m wide (BT-S).
`scene.xml`: MuJoCo scene of the course at human scale (in ThreeStepPoleRun and FiveStepPoleRun the raised force
plates are the only obstacles).

## Robot references `robots/<Robot>/`

`<Robot>` is `G1`, `ZhiXinger` (Pro), `ZhiXingerLite` or `T800`.

- `model/`: MJCF, URDF and meshes. The `*_mjlab.xml` files are the models used for retargeting and simulation.
- `Kinematic/<Configuration>/<trial>.npz`: kinematic reference.
- `Dynamic/<Configuration>/<trial>.npz`: dynamic reference, whose contact forces follow the measured forces.
- `<trial>_report.json` next to each dynamic reference: quality metrics of the trial, `step1` for the kinematic and
  `step2` for the dynamic reference (one shared file, so `Kinematic/` holds no reports). `retarget_summary.csv`: the same
  metrics for all trials, with the prefix `step1_` for the kinematic and `step2_` for the dynamic reference
  (G1 additionally `vendor_` for the retargeting of the motion capture software).

Fields of the `.npz` files:

| Field | Shape | Content |
|---|---|---|
| `qpos` | T × (7 + n) | base position (m), base orientation as quaternion (w, x, y, z), joint angles (rad) in the order of `joint_names` |
| `fps` | – | frame rate (120) |
| `joint_names` | n | joint names of the model |
| `scale` | – | ratio of robot to human leg length used to scale the motion and the obstacles |
| `foot_contact`, `hand_contact` | T × 2 | contact labels (left, right) |
| `foot_planted` | T × 2 | stance phase of each foot in the human motion |
| `foot_support` | T × 2 | height of the supporting surface under each foot (m) |
| `foot_plate` | T × 2 | force plate under each foot (−1 = none), the plate ids of `contacts.csv` |

The T800 has no wrists and only waist yaw. Its references are released for all trials, but the configurations with
hand support (GJV-L, WCO-L/S, PDC-L/S, OHL-L/S) and CT are not applicable to it.

## Tracking benchmark `benchmark/`

- `protocol.csv`: for every configuration and robot, the reference set and the scene set used, and the trials
  excluded from the benchmark (three 3PR trials whose simulation scenes contain extra stakes).
- `<Robot>/<set>/{Kinematic,Dynamic}/`: references prepared for the benchmark. In simulation the force plates are
  replaced by the floor and the stake stances of 3PR and 5PR are placed on stakes of 0.30 m diameter and 0.10 m
  height. In `v2s` and `v2p1` the flight phases of 3PR and 5PR are shortened to the stake gaps listed in the
  Supplementary Material of the paper. These references come from an earlier processing pass than those in
  `robots/`.
- `scenes/<Robot>[@variant]/<Configuration>/<trial>_scene.json`: the scene of every trial.
- `results_success_rates.csv`: success rate per configuration and robot for policies trained on the dataset
  references and on OmniRetarget references, as reported in the paper.

## Checksums

`SHA256SUMS.txt` lists the SHA-256 of every file. Verify with `sha256sum -c SHA256SUMS.txt` in the dataset root.

## Licences

Data: CC BY 4.0 (`LICENSE`). Unitree G1 model files: BSD-3-Clause (`robots/G1/model/LICENSE.unitree_g1`).
EngineAI T800 model files: converted from EngineAI's public description repository (upstream commit `1d2d760`,
no licence file upstream, copyright with EngineAI Robotics, see `robots/T800/model/SOURCE.txt`). ZhiXinger Pro and Lite models: CC BY 4.0. Code: MIT (GitHub repository).

## Ethics

Ethical approval for the experimental procedures and protocols was obtained from the Ethics Committee of Xiangya
Hospital, Central South University (Ethics Review Number: 2021111249). All participants gave informed consent,
including consent to the public release of their anonymized data.

## Citation

```
<BibTeX of the paper>
```
