# Residual RL for Executing Egocentric Human Demonstrations with a Parallel Gripper

One egocentric video of a person moving an object is turned into a pick-and-place motion of a
Franka arm with a Robotiq 2F-85 gripper in Isaac Lab. The object trajectory and the hand pose are
estimated from the video and mapped to a *nominal trajectory* of the gripper. A *residual policy*,
trained with PPO in simulation for this one demonstration, adds a small bounded correction to
every command so that the simulated object follows the demonstrated object trajectory.

Research internship (Forschungspraxis) at the Chair for Data Processing, Technical University of
Munich. Author: Jiajia Hu. Supervisors: Tianming Qiu, Junsheng Ding.

![Demo: nominal trajectory alone (top) and with the residual policy (bottom), five objects](docs/media/demo.gif)

*Top row: the nominal trajectory alone. Bottom row: the same episode (same randomised start pose)
with the residual policy. One episode per object, played at double speed; a green or red frame
marks the outcome of the episode. For the objects where the two arms differ, an episode was picked
in which they differ; the success rates over all episodes are in the table below. The camera looks
at the start area, so an object placed at the goal 30 cm away can leave the picture. Full-resolution
video: [docs/media/demo.mp4](docs/media/demo.mp4).*

## Pipeline

![Overview](docs/media/overview.png)

| Stage | What it does | Main code |
|---|---|---|
| Stereo depth | Rectifies the colour camera and one monochrome camera of the glasses into a stereo pair (126 mm baseline) and runs a learned stereo matcher (FoundationStereo) | `perception/mv/stereo_depth.py`, `perception/mv/stereo_learned.py` |
| Object pose | Text-prompted mask in one frame (Grounding DINO + SAM), mask propagation (SAM 2), 6-D tracking of the object model (FoundationPose) | `perception/detect_mask.py`, `perception/sam2_propagate.py`, `perception/mv/track_fp.py` |
| Hand pose | HaWoR hand estimate per frame, placed in metric space with the stereo depth | `perception/mv/hands_mv.py`, `perception/mv/roll_from_hand.py` |
| Hand-to-gripper mapping | Thumb and index fingertips define grasp point, closing direction and opening; the demonstrated object path is scaled into the robot workspace | `rl/m1/req_nominal.py` |
| Residual policy | PPO (skrl), 2048 parallel environments, correction bounded to 2 cm / 10° / 10 mm, object-tracking reward | `rl/m2/residual_env.py`, `rl/m2/train_ppo.py`, `rl/m2/eval.py` |

The dataset annotations (object and hand poses) are used for scoring only
(`perception/mv/score_track.py`, `perception/mv/score_hands.py`) and never as an input of the
pipeline.

## Results

Simulation only. Five HOT3D objects, one demonstration and one residual policy per object, one
training seed, 256 evaluation episodes per number. Success = seven checks: lifted by at least
40 mm, less than 15 mm slip while held, carried by both fingers for at least 95 % of the transport,
descends on release, released within 15 mm of the table, gripper reopens, object at rest within
30 mm of the goal.

![Success rates](docs/media/results.png)

| Object | Start pose randomised (±5 cm, ±30°): nominal → with residual policy | Start, goal (≤5 cm) and size (0.9–1.1 per axis) randomised: replay / nominal / with residual policy |
|---|---|---|
| Milk carton | 68 % → 92 % | 3 % / 18 % / 66 % |
| Juice carton | 80 % → 91 % | 0 % / 32 % / 80 % |
| Parmesan can | 100 % → 100 % | 8 % / 98 % / 99 % |
| BBQ sauce bottle | 0 % → 84 % | 5 % / 1 % / 39 % |
| Puzzle toy | 90 % → 100 % | 0 % / 34 % / 93 % |

Further findings:

- The object position is estimated to within 7 mm; the fingertips are off by 2–4 cm. The nominal
  trajectory fails mainly at the grasp.
- A residual policy trained for one object does not improve the nominal trajectory of another
  object (six source/target pairs tested).
- A strongly weighted tracking reward (weight 1, 1 cm / 0.1 rad kernel) makes training fail on
  two objects (0 % and 1 %); the weak setting (weight 0.1, 3 cm / 0.3 rad) is used for all objects.

### What these numbers do and do not show

- All results are obtained in simulation, and the policy observes the true object pose of the
  simulator.
- The object models are taken from the dataset; they are not reconstructed from the video.
- Each residual policy was trained with a single seed. Differences of a few percentage points are
  not meaningful.
- The success definition was changed on 2026-12-11, after first results had been seen: a scripted
  withdrawal of the gripper, which is not part of the human demonstration, was removed from the
  episode. Results with the earlier ten-check definition are kept in `docs/paper_log.md`.
- For each demonstration a person selects one frame and gives a text prompt that names the object.
- Two further demonstrations (soup can, whiteboard eraser) were processed, but the estimated
  fingertips did not enclose the object and no nominal trajectory could be built. They are not
  part of the table.
- The puzzle toy is put down only 3 cm from where it was picked up after scaling to the workspace;
  its task is easier than that of the other four objects.

All numbers are produced by `scripts/paper_tables.py` and stored in
`docs/paper/paper_numbers_v2.json`. The complete record of experiments, including failed ones, is
`docs/paper_log.md`.

## Repository layout

```
perception/            perception code; perception/mv/ is the stereo chain used for the final results
rl/m1/                 hand-to-gripper mapping and nominal trajectory (req_nominal.py), replay baselines
rl/m2/                 residual environment, PPO training, evaluation
franka_robotiq_env/    early robot set-up, ROS 2 bridge and grasp checks in Isaac Sim
scripts/               experiment queues, figure and table scripts
tests/                 unit tests of input isolation, geometry and metrics
docs/                  project charter, experiment log (paper_log.md), notes, numbers of the report
docs/media/            figures and the demo video of this page
artifacts/             run outputs (ignored by git, except a few small reference files)
tools/                 third-party models and their environments (ignored by git)
```

The repository also contains the earlier stages of the project (RGB-only perception with
single-image mesh reconstruction, a comparison of five hand estimators, SAC experiments). They are
documented in `docs/` and are not needed for the results above.

## Reproducing the experiments

The code was developed on one machine and is not packaged. Scripts contain the absolute path
`/home/jiajia/repos/rl_residual_mimic` and expect the following set-up.

Requirements

- Ubuntu 24.04, NVIDIA GPU with 16 GB (RTX 4070 Ti SUPER was used)
- Isaac Sim 5.1 with Isaac Lab in a conda environment `isaaclab` (PyTorch 2.7, skrl 2.1)
- HOT3D Aria clips under `tools/hot3d_data/` and the HOT3D object models
  (access via the HOT3D project page; the dataset licence applies)
- The MANO hand model, obtained under its own licence (registration at
  https://mano.is.tue.mpg.de), under `tools/mano/`; then run
  `python perception/mv/make_mano_static.py` once. It writes two small tables derived from the
  model that the mapping code reads; they are not part of this repository.
- Separate Python environments under `tools/` for FoundationStereo, FoundationPose, SAM 2 and
  HaWoR, each installed from the official repository

Steps for one demonstration

```bash
# 1. clip selection from the object motion, stereo pairs, learned stereo depth
scripts/mv_prep.sh CASE:OBJECT_ID
# 2. mask in one frame (text prompt), then: mask propagation, pose tracking, hand estimate, nominal trajectory
scripts/mv_case.sh CASE REG_FRAME NFRAMES
# 3. residual policy with the final recipe (start pose randomised), then evaluation
export OMNI_KIT_ACCEPT_EULA=YES TASK_AB=1
python -m rl.m2.train_ppo --run_name RUN --case CASE --nominal_root artifacts/req_wp4/nominal_own_v1 \
    --retarget se2 --headless --num_envs 2048 --timesteps 12800 --seed 0 --max_lr 1e-3 \
    --perturb rand:xy+yaw --no_obs_noise --reward_terms action,fell,contact,lift_bonus,track_obj,palm,reach,place
python -m rl.m2.eval --case CASE --nominal_root artifacts/req_wp4/nominal_own_v1 --retarget se2 --headless \
    --perturb rand:xy+yaw --no_obs_noise --seed 0 --num_envs 64 --output OUT \
    --sac_checkpoint artifacts/m2/runs/RUN/agent_final.pt      # omit --sac_checkpoint for the nominal baseline
```

Experiment queues of the report

| Script | Experiment |
|---|---|
| `scripts/ab_weak.sh`, `scripts/ab_weak2.sh` | main experiment, start pose randomised (final recipe) |
| `scripts/ab_augw.sh` | start pose, goal and object size randomised |
| `scripts/ab_main.sh`, `scripts/ab_aug.sh` | the same two experiments with the strong tracking term |
| `scripts/ab_xfer.sh` | residual policy of one object applied to another object |
| `scripts/ab_prim.sh` | object replaced by a box or cylinder of the same size |
| `scripts/demo_videos.sh`, `scripts/make_demo_gif.py` | the video at the top of this page |
| `scripts/paper_tables.py`, `scripts/paper_figs_v2.py` | numbers and figures of the report |

## Third-party models and data

HOT3D (dataset), FoundationStereo, FoundationPose, Grounding DINO, SAM, SAM 2, HaWoR, MANO,
Isaac Lab and skrl are used under their own licences and are not redistributed here. The hand
estimator HaWoR was trained on data that include HOT3D.

The camera frames in the overview figure and the object models shown in the figures and in the
demo video come from the HOT3D dataset (Banerjee et al., Meta Reality Labs),
which is provided under the
[HOT3D Dataset License Agreement](https://www.projectaria.com/datasets/hot3D/license/): sequence
data under CC BY-SA 4.0, object models under CC BY-SA 4.0 with the additional condition that they
are not sold. The frames are cropped and annotated; the object models appear only as renderings.
No dataset files, hand annotations or object model files are contained in this repository.

## Licence

The code is released under the MIT licence, see [LICENSE](LICENSE).

The files in `docs/media/` (figures and demo video) show camera frames and object models of the
HOT3D dataset and are licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), with the additional condition of
the HOT3D licence that the object models are not sold.
