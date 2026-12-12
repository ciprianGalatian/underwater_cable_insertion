# Residual reinforcement learning for subsea connector insertion in steady currents

Code, trained policies and evaluation data of the AIAS3 semester project at Aalborg University (Esbjerg), autumn 2026.

A 7-DoF Sawyer arm on a docked underwater vehicle picks a cable-terminated connector from a parking tray and inserts it
into a receptacle, in MuJoCo. The baseline controller re-implements the plug-in controller of an I-AUV panel
intervention (Palomeras et al., 2016): waypoint following with position-based visual servoing, a spring compliance
in the plug-in and joint PD servos, with no integral action. In a steady current it is left with a sideways error of a
few millimetres, and the insertion fails. A residual policy, trained with TD3, adds small corrections to the
controller's command: a pose offset, the speed of the plan and the servo stiffness. Its last layer starts at zero, so
before training it is exactly the baseline.

- Report: *[link to be added]*
- Video (baseline against the residual policy): *[link to be added]*

## Results

Test on 11 scene layouts that were never used in training or validation (88 episodes per condition, 176 in the
trained current). Success rate of the insertion:

| Condition | Baseline | Residual policy (seed 1) |
|---|---|---|
| Trained current, 0.30–0.50 m/s | 54.0 % | **88.6 %** |
| Calm water | 100 % | 84.1 % |
| Current 0.55–0.60 m/s (above the training range) | 25.0 % | **79.5 %** |
| Current with surface waves | 51.1 % | **86.4 %** |
| Current with placement and hardware errors | 37.5 % | **87.5 %** |
| Current, out-of-distribution layouts and errors | 27.3 % | **78.4 %** |
| Current, harder out-of-distribution | 22.7 % | **70.5 %** |
| Current with fast gusts | 71.6 % | 77.3 % (not significant) |
| All modelled disturbances, floating vehicle | 27.3 % | 26.1 % |

Significance is tested with an exact sign-flip test over the layouts. The second training run (seed 2) and the
ablation study are in the report and in `logs/ablation_report*.txt`.

## Repository layout

```
sim/                 simulation: scene builder, physics, disturbances, baseline controller, environment, stability monitor
config/              scene.yaml (reference work site), disturbances.yaml, task.yaml (default task),
                     task_rb_narrow.yaml (the task of the report), task_rb_final.yaml (first runs, appendix B),
                     scenes/ (14 standard scenes), layouts/ (train 24, val 8, test 12; test_012 is excluded)
model/               MuJoCo model (Sawyer from MuJoCo Menagerie, vehicle, tray, receptacle) and meshes
models/              Narrow1/best.zip and Narrow2/best.zip: the two trained policies (seed 1 is the selected one),
                     and validation.csv of the runs shown in the report
outputs/evaluation/  episodes.csv of every test evaluation in the report (baseline and policy on the same episodes)
logs/                ablation_report.txt (seed 1) and ablation_report_both.txt (both seeds) with all test statistics
report_figures/      scripts that make the figures of the report from outputs/, models/ and logs/

train.py             train the residual policy (TD3, Stable-Baselines3)
evaluate.py          run the baseline and the policies on the same test episodes -> outputs/evaluation/<name>/episodes.csv
ablation.py          evaluation-time ablations (outputs, phases, size, noise, inputs); no retraining
stats.py             paired statistics over the layouts (exact sign-flip test, bootstrap intervals, Holm correction)
ablation_report.py   tables of the ablation study and the robustness tests
metrics.py           secondary metrics (sideways error at the insertion, task stages, stability classes)
ars.py               loads exported policies for the evaluation workers
run.py               run the baseline and look at it (viewer, or a video without a screen)
check.py             check that a scene is usable (physics, reachability, camera, cable against beam theory)
editor.py            scene editor; rebuilds model/scene.xml from config/scene.yaml
layouts.py           make the scene layouts; check_test_layouts.py re-applies the acceptance rule to the test pool
record_report_video.py  video: the modelled disturbances, then the baseline against the policy
```

## Installation

Linux with Python 3.12 (used with MuJoCo 3, Stable-Baselines3 2.9.2 and PyTorch 2.15). A GPU is used for training
if available; evaluation runs on CPU cores.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python check.py --scene s01          # checks the reference scene
```

Without a screen, MuJoCo renders off-screen with EGL (`libegl1`), and `--render` writes an MP4 instead of opening a
window. The video script uses `ffmpeg` for H.264 output if it is installed.

## Quick start

```bash
python run.py --record                              # one baseline episode on the reference scene -> outputs/videos/
CABLE_TASK=config/task_rb_narrow.yaml python run.py --scene test_004 --profile narrow \
    --disturbances steady_current --episodes 3     # the baseline in the trained current
```

Every script lists its options with `--help`.

## Reproducing the report

All commands below use the task of the report:

```bash
export CABLE_TASK=config/task_rb_narrow.yaml
```

**1. Training** (Section 3). Two seeds, 400 000 decisions each, 12 parallel simulations, 25 % calm-water and 75 %
current episodes, validation every 25 000 decisions. The kept checkpoint is `models/<name>/best.zip`. One run took
about 7 hours on one GPU.

```bash
python train.py --seed 1 --timesteps 400000 --envs 12 --val-workers 4 --val-episodes 64 --val-calm-episodes 32 \
    --device cuda:0 --profile narrow --disturbances mix:0.25:0:steady_current --out models/Narrow1
python train.py --seed 2 --timesteps 400000 --envs 12 --val-workers 4 --val-episodes 64 --val-calm-episodes 32 \
    --device cuda:0 --profile narrow --disturbances mix:0.25:0:steady_current --out models/Narrow2
```

**2. Tests** (Section 4). The trained policies are included, so the tests can be run without training. Each command
writes `outputs/evaluation/<name>/episodes.csv`, with the baseline run on the same episodes. `--workers` is the number
of parallel processes.

```bash
M="models/Narrow1/best.zip models/Narrow2/best.zip"
ABL=$(python -c "from ablation import all_ablations; print(' '.join(all_ablations()))")
A=$(for s in 1 2; do for a in $ABL; do echo -n "models/Narrow$s/best.zip@$a "; done; done)
C=$(for s in 1 2; do for a in scale050 scale075 scale125 scale150 noise_train noise005 noise020 only_pre only_ins; do
      echo -n "models/Narrow$s/best.zip@$a "; done; done)

# trained current (16 episodes per test layout) and calm water (8 per layout), with the ablations
python evaluate.py --model $M $A --profiles narrow --disturbances steady_current --episodes 192 --workers 32
python evaluate.py --model $M $C --profiles narrow --disturbances none --episodes 96 --workers 32
# current-speed sweep 0.05-0.60 m/s
python evaluate.py --model $M --profiles narrow_v10,narrow_v20,narrow_v30,narrow_v40,narrow_v50,narrow_v58 \
    --disturbances steady_current --episodes 96 --workers 32
# robustness: waves, placement and hardware errors, gusts, all disturbances, out of distribution
python evaluate.py --model $M --profiles narrow --disturbances steady_current,orbital_waves --episodes 96 --workers 32
python evaluate.py --model $M --profiles narrow_place,narrow_turb --disturbances steady_current --episodes 96 --workers 32
python evaluate.py --model $M --profiles narrow --disturbances all --episodes 96 --workers 32
python evaluate.py --model $M --profiles narrow_ood,narrow_ood_hard --disturbances steady_current --episodes 96 --workers 32
```

**3. Statistics.**

```bash
python stats.py Narrow1,Narrow2                                   # success, residual against the baseline
python metrics.py Narrow1 Narrow2 --conditions narrow/steady_current,narrow/none
python ablation_report.py > logs/ablation_report.txt              # seed 1, the seed selected on validation
python ablation_report.py --seeds Narrow1,Narrow2 > logs/ablation_report_both.txt
```

**4. Figures and video.** `cd report_figures && python make_figures.py` (see `report_figures/README.md`), and
`python record_report_video.py` (options with `--help`).

The first runs, trained on all disturbances at once (appendix B), used `config/task_rb_final.yaml`:

```bash
CABLE_TASK=config/task_rb_final.yaml python train.py --seed 1 --timesteps 1500000 --envs 12 --val-workers 4 \
    --val-episodes 128 --val-calm-episodes 64 --device cuda:0 --profile mix:nominal,train \
    --disturbances mix:0.25:0.25 --out models/Final1
```

The test layout `test_012` is listed in `config/layouts/test/excluded.json` and left out of every result, because the
baseline no longer solved it in calm water with the final code (`check_test_layouts.py`).

## Third-party components

- The Sawyer arm model and its meshes in `model/` come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  (`rethink_robotics_sawyer`, Apache-2.0). See `model/README.md` and `NOTICE`.
- [MuJoCo](https://mujoco.org), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3),
  [Gymnasium](https://gymnasium.farama.org) and PyTorch are installed from `requirements.txt`.

## Citation

```bibtex
@techreport{dumitrache2026residual,
  author      = {Ciprian Dumitrache},
  title       = {Residual reinforcement learning for subsea connector insertion in steady currents},
  institution = {Aalborg University},
  type        = {Semester project report (AIAS3)},
  year        = {2026}
}
```

## License

Copyright 2026 Ciprian Dumitrache. Licensed under the Apache License, Version 2.0 (see `LICENSE` and `NOTICE`).
