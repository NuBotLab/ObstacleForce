# Tracking benchmark

One tracking policy per configuration and robot, trained with the motion tracking task of
[mjlab](https://github.com/mujocolab/mjlab) 1.6.0 (BeyondMimic reward) and extended by the path and task terms of
the paper (Supplementary Material, Table S2). The benchmark scenes contain no force plates. 3PR and 5PR use stakes of
0.30 m diameter and 0.10 m height, CT a bridge with posts, GJV a no-step mat and a box, and BT a stiff foot contact.

Everything below runs on the released dataset (`<dataset>` = the folder with `trials.csv`).

## 1. Prepare the motions of one cell

```
python benchmark/prepare_from_release.py <dataset> <motions> --configuration ThreeStepPoleRun --robot G1
```

This reads `<dataset>/benchmark/protocol.csv` (reference set, scene set and excluded trials of every cell), crops
each reference to a start and an end at rest, writes 50 Hz mjlab motion files with the released per-trial scene to
`<motions>/<Robot>[@variant]/<Configuration>/` and prints the task id, e.g. `P3v2-ThreeStepPoleRun-G1@s`. The
suffix of the robot name selects the scene set (`@s`, `@p1`: stake gaps as in the Supplementary Material, `@k`:
stiff contact on the BT ramp and beam).

## 2. Train

```
export OBSTACLEFORCE_DATA=<dataset>  P3V2_MOTIONS=<motions>
python benchmark/train_v2.py P3v2-ThreeStepPoleRun-G1@s --env.scene.num-envs 4096 \
    --agent.max-iterations 20000 --agent.logger tensorboard --log-root <runs>
```

The policies of the paper were first trained on the tracking task `P3-<Configuration>-<Robot>`
(`train_p3.py`, mjlab tracking reward on the same references) and then continued on the task `P3v2-...`, 19k–42k
iterations in total. During training, every 2000 iterations were evaluated with step 3, and the best checkpoint was
kept.

## 3. Evaluate

```
python benchmark/rollout_v2.py P3v2-ThreeStepPoleRun-G1@s <runs>/.../model_N.pt <rollouts>
```

One deterministic rollout per trial from the first frame of its reference, without pushes, observation noise or
initial perturbations. A rollout succeeds when the robot does not fall, ends standing at the end of the course,
keeps its pelvis on the reference path and fulfils the task condition (every stake stepped on in 3PR and 5PR, the
bridge passed on the same side of every post in CT, the no-step mat never touched in GJV). The summary line gives
the success rate of the cell. The success rates of the paper are in `<dataset>/benchmark/results_success_rates.csv`.

## Files

| File | Content |
|---|---|
| `prepare_from_release.py` | step 1 for one cell of `protocol.csv` |
| `prepare_motion.py`, `export_motion.py` | cropping, start and end at rest, 50 Hz mjlab motion files |
| `p3_scene.py` | per-trial benchmark scenes (stakes, bridge, gap course) from `geometry_v2.json` |
| `p3_tasks.py`, `p3_multiclip.py` | mjlab tracking tasks of the four robots, multi-clip motion command, obstacle entity |
| `p3_v2.py` | benchmark tasks `P3v2-<Configuration>-<Robot>` with the path and task terms |
| `train_p3.py`, `train_v2.py` | training entry points |
| `rollout_v2.py` | evaluation with the task success criteria |
| `make_mjlab_models.py`, `hook_geom.py` | mjlab models of ZhiXinger and T800 (as released in `robots/<Robot>/model/`) |
| `baselines/omni_retarget.py` | OmniRetarget references with the dataset's scale and obstacles ([omniretargeting](https://github.com/project-instinct/omniretargeting), commit 6518c36) |
| `baselines/eval_baseline.py`, `baselines/summarize_eval.py` | the same quality metrics for a baseline and the dataset references |
| `visualization/` | replay of rollouts in their scenes (MuJoCo rendering) |
