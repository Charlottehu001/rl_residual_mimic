# Experiments (draft v1, 2026-11-04)

All numbers below come from `docs/paper_log.md`; every table cell is a strict success count over paired episodes and can be
re-derived from the `per_env.json` files listed there. Figures are in `artifacts/` (paths given per subsection).

## 4.1 Setup

**Task.** From a single egocentric RGB demonstration of a human picking up, carrying and placing a rigid object (HOT3D,
Aria glasses), a Franka Panda with a Robotiq 2F-85 parallel gripper must reproduce the pick–carry–place on the same object in
Isaac Lab (400 Hz physics, 20 Hz control).

**Demonstrations and objects.** Single-hand pick–move–place episodes are selected from HOT3D with the dataset's object
motion (clip selection only; GT never enters inference in the RGB arm). Development objects: soup can, BBQ bottle, milk
carton. Held-out objects (frozen before any method decision, charter §6): tomato-sauce can, ranch bottle, orange-juice carton,
whiteboard eraser, mouse. Extended unseen set: the 10 remaining HOT3D objects that have a real single-hand demo (first demo
of each, no selection by shape or outcome).

**Perception (RGB arm).** Hand: HaWoR. Object: SAM 3D pose + ForeHOI mesh registered to it, hand-ruler metric scale,
6D tracker (optical flow + PnP + SAM2 contour correction), camera ego-motion. These give the object's 6D carry trajectory and
the human's thumb–index pinch on the object. **Ideal-perception (oracle) arm:** the same pipeline with the dataset's object
motion, reported separately.

**Nominal action.** The perceived object trajectory and the human pinch are retargeted into a TCP trajectory with fixed
phases (approach, descend, close, lift, hold, transport, place, release, withdraw). Baselines:
* **B0** — open-loop replay of the nominal;
* **B1-se2** — rigid re-targeting of the whole nominal to the observed start pose of the object (translation + yaw).

**Residual mimic.** a = a_B1 + π_res(s, a_B1), bounded to ±2 cm, ±10° and ±1 cm gripper width, low-pass filtered. Trained
with SAC and a TD3+BC actor regulariser (α = 2.5) for 4500 steps × 256 parallel environments per object, rewards: withdraw
contact, action magnitude, object fall, finger contact, lift bonus.

**U-pipeline (unseen objects).** The human demonstration provides the object's carry/place motion and timing; the grasp is
re-planned for the robot:
1. robot-side point cloud from three fixed tabletop depth cameras (simulated by hidden-point removal on the scene object,
   1 mm noise) — a sensing assumption stated explicitly;
2. GraspGenX (NVlabs, CVPR 2026) proposes 616 grasps for the Robotiq 2F-85;
3. feasibility (table clearance, approach not from below, jaws straddle the cloud) and Franka inverse-kinematics
   reachability of the whole regrasped trajectory (Vahrenkamp et al. 2013);
4. score = GraspGenX confidence − 5 m⁻¹ × distance to the human pinch; the top 5 reachable grasps and the human-rule grasp are
   rehearsed in simulation on the convex hull of the observed cloud (Real2Sim2Real, Wang et al. 2022; verification seed 100,
   never used for reporting); the best rehearsal success is executed with B1-se2.
The pipeline was developed on the three development objects only and frozen (tag `u-pipeline-v1`) before any held-out result.

**Evaluation protocol.** Each episode draws a random perturbation of the object's start position (radius 5 cm), yaw (±30°),
mass (×0.5–2.0), friction (×0.5–1.2) and size (×0.9–1.1), plus a perceived-pose error (5 mm / 3° bias, 1 mm / 0.5° jitter).
Success is strict: all of lift ≥ 4 cm, hold drift ≤ 15 mm, two-finger contact ≥ 95 % of the carry, release drop, object
released near the table, gripper reopened, placement within 30 mm, and during withdraw no finger contact, no object motion
(< 5 mm) and no tilt (< 5°). Seeds 0–3 (or 0–1 where stated) × 64 environments; methods are compared on identical episodes
(same perturbation and same seeded observation noise), with an exact McNemar test on discordant pairs. Re-running the same
configuration reproduces all 64/64 episode outcomes.

## 4.2 RQ1 / RQ2 — does the residual close the human–robot embodiment gap?

Development objects, 256 paired episodes per cell (4 seeds × 64), RGB-arm nominal (Fig.: `artifacts/m2/charter_v1/fig_rq1.png`).

| object | B0 open loop | B1-se2 | B1-se2 + residual | wins/losses vs B1, p |
|---|---|---|---|---|
| soup can | 25 % | 67 % | **82 %** | 43/4, p = 2.8e-9 |
| BBQ bottle | 16 % | 62 % | 58 % | 31/41, p = 0.29 |
| milk carton | 0 % | 0 % | 0 % | – |

Ideal-perception nominal:

| object | B0 | B1-se2 | B1-se2 + residual | wins/losses, p |
|---|---|---|---|---|
| soup can | 26 % | 80 % | **86 %** | 19/2, p = 2.2e-4 |
| BBQ bottle | 24 % | 70 % | 70 % | 14/13, p = 1 |
| milk carton | 7 % | 22 % | **49 %** | 70/2, p = 1.1e-18 |

Rigid re-targeting is necessary under perturbation (B0 → B1-se2), and a per-object residual adds a significant gain in 3 of 6
object–arm combinations and never a significant loss. On the RGB can it removes more than half of the lift failures
(62 → 25 episodes) by lowering the grasp 1–3 mm (Fig.: `artifacts/m2/charter_v1/can_rgb_story.png`).

## 4.3 RQ-P — effect of perception error

Replacing the RGB nominal by the ideal-perception nominal raises B1-se2 from 67 % to 80 % (can), 62 % to 70 % (BBQ) and
0 % to 22 % (milk). On the milk carton the RGB start orientation is wrong (carton estimated lying down), every episode fails to
lift, and the bounded residual cannot recover. Perception of the object's start pose is the dominant error source.

## 4.4 Ablations (soup can, RGB)

| variant | success | vs B1-se2 |
|---|---|---|
| residual (main) | 82 % | 43/4, p = 2.8e-9 |
| + human-mimic reward term | 71 % | 20/8, p = 0.036 |
| − action-magnitude penalty | 79 % | 37/7, p = 5.3e-6 |

## 4.5 RQ-U — unseen objects

**Residual transfer.** A single residual trained on many objects (up to 97 demonstrations, 213 training cases, with shape
or touch observations) did not beat B1-se2 on held-out objects; on its own training cases it was also on par with the base
(198 vs 200 / 512). Per-object specialists trained with the same recipe on seven further demonstrations were likewise on par
(28 wins / 24 losses). Reducing the BC regularisation did not help (α = 10: 82 vs 81 / 128) and removing it collapsed the
policy (held-out 4 / 256). We therefore treat the residual as a per-object refinement (Sec. 4.2) and address unseen objects by
re-planning the grasp (U-pipeline).

**Development objects** (2 seeds, paired with the human-rule grasp on the same motion): can 67 % → **98 %**, BBQ 62 % → 50 %,
milk 0 % → 0 % (a 72 mm carton in an 85 mm gripper grazes a finger on withdraw).

**Held-out objects, frozen pipeline, run once** (4 seeds × 64, `artifacts/rqu_final/fig_rqu.png`):

| arm | object | human-rule grasp | U-pipeline | wins/losses, p |
|---|---|---|---|---|
| RGB | ranch bottle | 67 % | 42 % | 12/77, p = 9e-13 |
| RGB | orange-juice carton | 0 % | **13 %** | 33/0, p = 2.3e-10 |
| ideal | ranch bottle | 2 % | **64 %** | 162/4, p = 6.7e-43 |
| ideal | tomato-sauce can | 0 % | **96 %** | 246/0, p = 1.8e-74 |
| ideal | mouse | 0 % | **100 %** | 256/0, p = 1.7e-77 |
| ideal | orange-juice carton | 0 % | 0 % | – |
| ideal | eraser | 0 % | 0 % | – |

**Extended unseen set** (10 objects never used in development, same frozen pipeline, 2 seeds × 64):
potato masher 17 % → **94 %**, white mug 19 % → **84 %**, black holder 99 % → 99 %, gray holder 84 % → 84 %, puzzle toy
99 % → 98 %, vase 12 % → 11 %, patterned mug 0 % → 1 %, wooden spoon / coffee pot / dinosaur toy 0 % → 0 %
(`artifacts/rqu_extended/fig_rqu15.png`). Over all 15 unseen objects in the ideal-perception arm the mean success rises from
22 % to **49 %**, 8 / 15 objects reach ≥ 50 %, and no object is significantly worse. The rehearsal step keeps the human grasp
where it already works (holders) and replaces it where a model grasp rehearses better (masher, mug).

**Unseen objects, RGB arm.** With the frozen chain, 4 unseen objects produce an RGB nominal: ranch 42 % (human rule 67 %),
orange-juice carton **13 %** (0 %), vase **23 %** (0 %), wooden spoon 0 % (0 %). For 8 further objects the frozen chain
perceives the object but cannot plan the human-rule grasp (the HaWoR pinch line misses the reconstructed mesh). A post-hoc
variant (v1.1, reported separately, not part of the frozen conclusion) keeps the perceived object motion with a placeholder
grasp and lets the U-pipeline choose: puzzle toy **88 %**, black holder **85 %**, gray holder **43 %**, mouse 7 %, and 0 % on
potato masher, white mug, dinosaur toy and eraser (`artifacts/rqu_rgb_u11/fig_rgb12.png`). Potato masher and white mug reach
94 % / 84 % with ideal perception, so their RGB failures come from the perceived start pose and motion, not the grasp.

## 4.6 Limitations

* The U-pipeline assumes robot-side depth sensing (three cameras); the rehearsal hull can be pessimistic (black holder: 0 %
  in rehearsal, 85 % executed) and its tie-break chose a model grasp over an equally rehearsed human grasp on the RGB ranch
  bottle (42 % vs 67 %).
* Objects wider than the 85 mm gripper without a graspable part, or very thin (wooden spoon, coffee pot, dinosaur toy),
  fail with every method.
* The residual does not transfer across objects in our training budget; unseen-object success comes from grasp re-planning.
* RGB-arm unseen coverage is limited by video perception of the object's start pose (orientation, hand–object
  registration); four of the five held-out objects failed in perception under the frozen protocol.
* All results are in simulation; HOT3D objects may overlap with the pre-training data of the perception models.
