# U-PIPELINE-v1 freeze (2026-10-31) — before the RQ-U final run

Frozen components (this commit): `perception/u_grasp_gen.py`, `perception/u_grasp_select.py`, `perception/u_reach.py`,
`perception/u_proxy_cases.py`, `perception/u_proxy_pick.py`, `rl/m3/regrasp_nominal.py`, `rl/m2/rqu_final.sh`,
GraspGenX code `tools/GraspGenX` @ b942909 with checkpoints `adithyamurali/GraspGenXModel` (release) and gripper
`robotiq_2f_85` (`adithyamurali/gripper_descriptions`).

What the pipeline does (no per-object training or tuning; a training-free pipeline, so every non-held-out object is dev data):
1. Human demo (RGB chain, or GT in the labelled oracle arm) gives the object's carry/place motion and timing (unchanged).
2. Robot-side sensing (assumption, disclosed): three fixed tabletop depth cameras (front/left/right), hidden point removal,
   1 mm noise, merged.
3. GraspGenX (NVlabs, CVPR 2026) proposes 616 grasps for the Robotiq 2F-85.
4. Feasibility: table clearance, not from below, jaws straddle cloud points; Franka IK reachability of the whole regrasped
   trajectory (Vahrenkamp et al. 2013), tolerances 10 mm / 15 deg / 0.8 rad per 0.1 s set on the 6 dev cases.
5. Score = confidence - 5/m x distance to the human pinch; top-5 reachable + the human-demo grasp are rehearsed in simulation
   on the convex hull of the observed cloud (Real2Sim2Real, Wang et al. 2022), seed 100, 32 envs; best proxy success wins.
6. Execution: B1-se2 (rigid re-targeting to the observed object pose), no residual.

Dev results (B1-se2, seeds 0-1 x 64, paired with the human-rule nominal):
| dev object | human-rule grasp | U-pipeline | note |
|---|---|---|---|
| can | 86/128 (67%) | 126/128 (98%) | 3-cam + IK pick = proxy pick (k0, proxy 100%) |
| bbq | 79/128 (62%) | 64/128 (50%) | proxy pick k2 (proxy 72%); human grasp proxy 53% |
| milk | 0/128 | 0/128 | 72 mm carton in an 85 mm gripper: light finger graze on withdraw (median 0.32 N > 0.05 N) |
History of dev variants (all dev objects only): single camera 81/0/1.5%; + IK 40/47/–; 3 cameras 98/18/0; + proxy 98/50/0.

Final protocol: rl/m2/rqu_final.sh, held-out objects, seeds 0-3 x 64, U vs human-rule nominal (paired), RGB arm
(ranch, OJ) and oracle arm (5 objects) reported separately. This run is executed once; no change afterwards.
