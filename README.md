# ObstacleForce

Dataset and code of ObstacleForce: loaders and examples, the processing that built the release, the technical
validation, and the benchmarks of the paper *ObstacleForce: Human Obstacle Traversal with Ground Reaction Forces and
Force-Informed Humanoid References*.

- Dataset (CC BY 4.0): release [v1.0](https://github.com/cattt36/ObstacleForce/releases/tag/v1.0) of this repository,
  3.1 GB, documented in [data/README.md](data/README.md)
- Code licence: MIT

## Download the dataset

```
python download_data.py ObstacleForce                       # all archives, about 3.1 GB download, 5.4 GB unpacked
python download_data.py ObstacleForce --only human obstacles  # human data and obstacles only
```

The script needs only the Python standard library. It checks every download against `data/ASSETS_SHA256.txt`,
resumes interrupted downloads and unzips the archives into one folder (`--verify` also checks every unpacked file
against `SHA256SUMS.txt`). The release assets can also be downloaded by hand from the release page and unzipped
into one folder. `data/` holds the dataset README, licence and trial tables for browsing.

## Install

```
pip install -r requirements.txt          # loaders, examples, processing, validation
```

The tracking benchmark additionally needs [mjlab](https://github.com/mujocolab/mjlab) 1.6.0 with a CUDA GPU.

## Quick start

```python
import obstacleforce as of

ds = of.Dataset("/path/to/ObstacleForce")            # folder with README.md and trials.csv
print(ds.clips("GapJumpVault-Small", subject="S2")[:3])

trial = ds.trial("GapJumpVault-Small_017_B")
trial.forces["p3_Fy"]                                # vertical force of plate 3 on the 120 Hz motion clock (N)
trial.contacts["fully_measured"]                     # frames on which every supporting foot stands on a plate
names, X = trial.joint_positions()                   # skeleton joint positions (T, J, 3), m, lab frame (Y up)

ref = ds.reference("G1", "GapJumpVault-Small_017_B", kind="Dynamic")
ref["qpos"]                                          # base position, base quaternion (w, x, y, z), joint angles
```

Examples:

```
python examples/plot_trial.py <dataset> GapJumpVault-Small_017_B          # plate forces, contacts, pelvis height
python examples/replay_reference.py <dataset> G1 GapJumpVault-Small_017_B  # MuJoCo viewer, robot in its scaled scene
python examples/verify_checksums.py <dataset>                             # check SHA256SUMS.txt
```

The file formats, frames and units are documented in the README of the dataset.

## Repository layout

| Folder | Content |
|---|---|
| `obstacleforce/` | loaders (`Dataset`, `Trial`), BVH reader and forward kinematics, MuJoCo scene of a robot reference |
| `examples/` | the examples above |
| `tools/` | processing, validation, GRF-estimation benchmark and figures (see below) |
| `benchmark/` | tracking benchmark (mjlab), OmniRetarget baseline, rendering |
| `figures/` | TikZ source of Fig. 2 |
| `data/` | dataset README, licence, subject, task and trial tables, checksums of the release assets |
| `download_data.py` | download of the dataset from the release |

### Processing (`tools/`)

These scripts built the release from the exports of the motion capture software (BVH, joint CSV with the plate
data at the motion frame rate, 1000 Hz plate files and the event tables), which they expect in a workspace folder
(`Human metrics/Data/<Configuration>/`, `Supplement/<Configuration>.csv`, `QC/`, `obstacles/`, `robots/`).

| Step | Scripts |
|---|---|
| Quality control and repair of the skeleton | `qc_p3.py`, `fix_p3.py`, `scan_root_p3.py`, `fix_root_p3.py`, `bvh_fk.py` |
| Force streams | `scan_stream_lag.py` (offset of the 1000 Hz stream), `plate_survey.py` (plate surfaces from the CoP) |
| Obstacle geometry | `obstacles_v1.py`, `widen_beam.py`, `ramp_variants.py`, `check_obstacles_human.py`, `plot_obstacles.py`, `obstacle_scene.py` (MuJoCo scenes), `obstacles_v2.py` (benchmark scenes) |
| Robot models | `make_z2_model.py`, `make_z2_lite_model.py`, `make_t800_model.py` |
| Robot references | `retarget.py`: contact labels from the plates, kinematic and dynamic whole-trajectory optimization, quality metrics. `fit_obstacles.py --check`, `obst_pen_diag.py`: obstacle penetration |
| Release | `build_human_release.py`, `build_robot_release.py`, `release_finalize.py` |

### Validation and GRF estimation (`tools/`)

| Paper | Scripts |
|---|---|
| Sec. 5.1–5.2, human side (plates, synchronization, CoP, flight, Newton, impulse) | `validate_human.py`, `validate_human_report.py` |
| Sec. 5.3, reference quality | metrics of `retarget.py`, `retarget_table.py`, OmniRetarget comparison in `benchmark/baselines/` |
| Sec. 6.2, GRF from motion | `b3_physics.py` (physics baseline), `b3_groundlink.py` (GroundLinkNet, needs the [GroundLink](https://github.com/hanxingjian/GroundLink) code and checkpoint in `external/GroundLink`), `b3_report.py` |
| Figures and tables | `make_figures.py`, `fig1_side.py` |

### Tracking benchmark (`benchmark/`)

See [benchmark/README.md](benchmark/README.md). The benchmark runs directly on the released dataset.

## Citation

```
<BibTeX of the paper, added on publication>
```
