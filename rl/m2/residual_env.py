"""M2: residual-policy environment on top of the frozen GT nominal (rl/m1/gt_nominal.py).

Each env replays the nominal TCP + gripper-width sequence (identical to rl/m1/b0_eval.py) and adds a
bounded residual chosen by the policy at 20 Hz:
    TCP position   += 2 cm  * tanh(a[0:3])          (base frame)
    TCP rotation    = R(10 deg * tanh(a[3:6])) * nominal
    gripper width  += 10 mm * tanh(a[6])
Physics, gripper drive, solver, CAD-neighbour filtering and all success checks are copied from b0_eval.
Simulator object state is used for the critic, the reward and scoring; the actor only sees a *noisy*
object-pose estimate (stand-in for a real pose tracker), proprioception, the nominal and the phase.

The env implements rsl_rl's VecEnv interface.  Must be imported after the Isaac app is launched.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics
from tensordict import TensorDict

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg
from isaaclab.utils.math import (combine_frame_transforms, quat_apply, quat_apply_inverse, quat_from_angle_axis,
                                 quat_from_euler_xyz, quat_inv, quat_mul, subtract_frame_transforms,
                                 quat_error_magnitude)
from rsl_rl.env import VecEnv

from franka_robotiq_env import isaac_ros2_control as control
from rl.m1.b0_eval_lib import (GRIPPER_EXTRA_LINKS, GRIPPER_IDX, LEFT_IDX, RANGES, RIGHT_IDX, ROBOTIQ, TCP_OFFSET_Z,
                               sample_perturbations)

GRIPPER_CLOSED_JOINT_RAD = control.GRIPPER_CLOSED_JOINT_RAD
GRIPPER_MAX_WIDTH_M = control.GRIPPER_MAX_WIDTH_M

RES_POS_M = float(os.environ.get("RES_POS_M", "0.02"))   # default 2 cm; env override only for the bound test (2026-12-10)
RES_ROT_RAD = math.radians(10.0)
RES_WIDTH_M = 0.010
DECIMATION = 20            # 400 Hz physics -> 20 Hz policy
OBS_NOISE = dict(pos_bias_m=0.005, yaw_bias_rad=math.radians(3.0), pos_jitter_m=0.001, yaw_jitter_rad=math.radians(0.5))
PRE_GRASP = ('settle', 'approach_above', 'descend', 'close')
CARRY = ('lift', 'hold', 'transport', 'lower_place')
POST = ('release', 'after_release', 'withdraw', 'observe_clear')
NUM_ACTIONS = 7
SUCCESS_BONUS = 20.0
PALM_COL, PALM_W = 9, 0.3   # 'palm' reward term (opt-in): contact-sensor column of the gripper base_link, weight
WD_CLEAN_BONUS = 5.0    # PPO-1 event reward, only active when 'wd_clean' is in reward_terms
LIFT_BONUS = 5.0         # rev.3: sparse bonus at the end of 'lift' (object off the table in a two-finger grasp)
WD_FORCE_CAP_N = 1.0     # rev.4: graded withdraw-contact penalty cap
REACH_SCALE_M = 0.05     # rev.2: 0.02 saturated at 3-5 cm offsets (no gradient)
# 'scratch' baseline (RQ1 from-scratch RL, Human2Sim2Robot-style, arXiv 2504.12609): no nominal robot trajectory after the
# pre-manipulation pose. The policy integrates its own TCP / width command; per 20 Hz policy step at most:
SCR_POS_M = 0.01           # 0.2 m/s
SCR_ROT_RAD = math.radians(5.0)
SCR_WIDTH_M = 0.010
SCR_BOX_M = 0.15           # the integrated TCP command stays within the nominal's bounding box + this margin
ACTION_SMOOTH = 0.5      # applied = 0.5*previous applied + 0.5*tanh(a): first-order low-pass on the residual
# Requirement doc WP5 object-trajectory tracking term: r = w_obj * exp(-k_p |p - p_ref|^2) * exp(-k_R * angle(R, R_ref)).
# Length scale 0.03 m = the project's 30 mm placement criterion (k_p = 1 / 0.03^2); angle scale 0.3 rad as in the older 'track' term.
TRACK_KP = 1.0 / 0.03 ** 2
TRACK_KR = 1.0 / 0.3
TRACK_W = 0.1
FRANKA_QD_MAX = torch.tensor([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])   # rad/s, Franka Emika joint velocity limits (FCI documentation)
DELTA_GAIN = 5.0         # rev.3 'delta' mode: dense terms become K*(phi_t - phi_{t-1}) (potential-based shaping)


N_SLICE = 8


def _surface(mesh, n=4000):
    np.random.seed(0)   # fixed sample per mesh
    return trimesh.sample.sample_surface(mesh, n)[0]


def shape_descriptor(pts):
    """Pose-free shape code of a point sample (decimetres): PCA axes sorted by extent, sign fixed by the third moment
    (the heavier end positive), then the 3 extents + the cross-section widths along the 2nd/3rd axes in N_SLICE slices of
    the 1st axis (empty slice = 0). 3 + 2 * N_SLICE numbers."""
    P = pts - pts.mean(0)
    w, v = np.linalg.eigh(np.cov(P.T)); Q = P @ v[:, ::-1]
    Q *= np.where(np.mean(Q ** 3, 0) < 0, -1., 1.)
    lo, hi = Q.min(0), Q.max(0)
    edges = np.linspace(lo[0], hi[0], N_SLICE + 1)
    sl = []
    for i in range(N_SLICE):
        m = (Q[:, 0] >= edges[i]) & (Q[:, 0] <= edges[i + 1])
        sl += [np.ptp(Q[m, 1]) if m.sum() > 2 else 0., np.ptp(Q[m, 2]) if m.sum() > 2 else 0.]
    return np.concatenate([hi - lo, sl]) * 10


class ResidualEnv(VecEnv):
    def __init__(self, case_dir, num_envs, device, seed=0, perturb='random', video=False, residual=True,
                 obs_noise=True, fixed_pert=None, early_term=True, retarget=None, reward_terms=None, reward_scale=1.0, dense_mode='abs', stagger=True,
                 shape_aug=None, geom_obs=False, shape_obs=False, post_mask=False, contact_obs=False, scratch=False, track_w=TRACK_W, feas=False, track_pos_scale=None, track_rot_scale=None):
        # One or several cases (nominal dirs). With several, env i runs case i % C: a different object USD, start pose,
        # place goal and nominal per case; everything scene-level (gripper gains, solver, acceptance, phases) must agree.
        self.case_dirs = [Path(c) for c in (case_dir if isinstance(case_dir, (list, tuple)) else [case_dir])]
        self.case_dir = self.case_dirs[0]
        metas = [json.loads((c / 'meta.json').read_text()) for c in self.case_dirs]
        self.meta = meta = metas[0]
        for m_ in metas[1:]:
            for key in ('gripper', 'solver_iterations', 'acceptance', 'two_finger_check', 'carry_phases', 'physics_dt', 'phases',
                        'robot_filtered_pairs'):
                if json.dumps(m_.get(key), sort_keys=True) != json.dumps(meta.get(key), sort_keys=True):
                    raise ValueError(f'multi-case env: {key} differs between cases')
        noms = [np.load(c / 'nominal.npz') for c in self.case_dirs]
        self.num_cases = C = len(self.case_dirs)
        self.case_ids = [m_['case_id'] for m_ in metas]
        self.num_envs = n = num_envs
        self.num_actions = NUM_ACTIONS
        self.device = device
        self.case_of_env = torch.arange(n, device=device) % C
        self.seed = seed
        self.perturb_mode = perturb
        self.residual = residual
        self.use_obs_noise = obs_noise
        self.video = video
        self.cfg = dict(task_ab=os.environ.get('TASK_AB') == '1', case=self.case_ids, residual=dict(pos_m=RES_POS_M, rot_rad=RES_ROT_RAD, width_m=RES_WIDTH_M, smooth=ACTION_SMOOTH),
                        dense_mode=dense_mode, delta_gain=DELTA_GAIN,
                        decimation=DECIMATION, stagger=stagger, obs_noise=OBS_NOISE if obs_noise else None)
        dt = self.dt = meta['physics_dt']
        self.gen = np.random.default_rng(seed)
        # observation-noise RNG of its own, seeded: the same seed gives the same per-episode pose-estimate bias and per-step
        # jitter in every run (base and residual evals were drawing these from the unseeded global torch RNG)
        self.obs_gen = torch.Generator(device=device).manual_seed(int(seed) + 999)
        self.fixed_pert = fixed_pert
        self.early_term = early_term   # eval: run every env to the end, score like b0_eval
        # B1 baseline: shift the nominal TCP by the *estimated* initial object XY offset (no RL). The shift is full
        # through 'close', ramps linearly to zero over 'lift', and is zero afterwards (grasp re-targeted, transport and
        # place kept nominal so the fixed world target is still aimed at). 'bounded' clips the shift to the residual box.
        self.retarget = retarget          # None | 'full' | 'bounded' | 'se2' (full shift + rotation about the vertical axis by the estimated yaw)
        # | 'se2r': se2 with a robot-side reachability fallback -- if before the grasp closes the IK joint targets of the rotated
        #   pose leave the arm's soft joint limits (proprioception only), that episode drops the rotation (translation only).
        self.dense_mode = dense_mode      # 'abs' | 'delta' (rev.3 potential-based shaping)
        self.stagger = stagger            # rev.3: desynchronise envs at the first reset (negative k = idle at cmd[0])
        self.reward_terms = reward_terms  # diagnostics only: keep a subset of reward terms
        self.track_w = track_w
        # track_obj kernel scales (m, rad); None = the original 3 cm / 0.3 rad
        self.track_kp = TRACK_KP if track_pos_scale is None else 1.0 / track_pos_scale ** 2
        self.track_kr = TRACK_KR if track_rot_scale is None else 1.0 / track_rot_scale
        self.feas_on = feas               # eval only (requirement doc WP4 feasibility): joint-limit clamps, joint speed, TCP tracking error per phase
        self.reward_scale = reward_scale
        self.retarget_shift = None

        # ---- scene (identical to b0_eval) ----
        cfg = control.FrankaRobotiqSceneCfg(num_envs=n, env_spacing=2.0, replicate_physics=False)
        cfg.robot.actuators['gripper_drive'].stiffness = meta['gripper']['stiffness']
        cfg.robot.actuators['gripper_drive'].damping = meta['gripper']['damping']
        cfg.robot.actuators['gripper_drive'].effort_limit_sim = meta['gripper']['effort_limit']
        cfg.robot.spawn.articulation_props.solver_position_iteration_count = meta['solver_iterations']
        cfg.robot.spawn.articulation_props.solver_velocity_iteration_count = 4
        cfg.ground.init_state.pos = (0, 0, -.12)
        init = meta['object']['initial_pose_world']
        inits = np.array([m_['object']['initial_pose_world'] for m_ in metas], dtype=np.float32)      # (C, 7)
        usd_paths = [str((c / m_['object']['usda']).resolve()) for c, m_ in zip(self.case_dirs, metas)]
        rigid_props = sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.,
                                                       solver_position_iteration_count=meta['solver_iterations'],
                                                       solver_velocity_iteration_count=4)
        if C > 1:   # Isaac Lab multi-asset spawner: env i gets usd_path[i % C] (random_choice=False), matching case_of_env
            spawn = sim_utils.MultiUsdFileCfg(usd_path=usd_paths, random_choice=False, activate_contact_sensors=True, rigid_props=rigid_props)
        else:
            spawn = sim_utils.UsdFileCfg(usd_path=usd_paths[0], activate_contact_sensors=True, rigid_props=rigid_props)
        cfg.cube = RigidObjectCfg(
            prim_path='{ENV_REGEX_NS}/Object', spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(init[:3]), rot=tuple(init[3:])))
        prefix = '{ENV_REGEX_NS}/' + ROBOTIQ
        cfg.finger_contact = ContactSensorCfg(
            prim_path='{ENV_REGEX_NS}/Object', update_period=0., history_length=1,
            filter_prim_paths_expr=[prefix + 'left_inner_finger', prefix + 'right_inner_finger', '{ENV_REGEX_NS}/Table']
            + [prefix + b for b in GRIPPER_EXTRA_LINKS])
        if video:
            cfg.tiled_camera = TiledCameraCfg(
                prim_path='{ENV_REGEX_NS}/RecCam', update_period=0., height=240, width=320, data_types=['rgb'],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.)))
        self.sim = sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=device, physx=sim_utils.PhysxCfg(enable_enhanced_determinism=os.environ.get('PHYSX_DET') == '1')))
        self.scene = scene = InteractiveScene(cfg)
        # Size scale is a USD attribute and cannot change after physics starts: sampled once per env.
        self.size_rand = bool(meta['object'].get('size_randomization'))
        pert0 = self._sample_pert(n)
        self.size_scale = torch.tensor(pert0['size_scale'], device=device, dtype=torch.float32)
        # Training-only perception-error augmentation (SAC-5): an extra independent scale per object axis, so the nominal
        # (planned for the un-augmented object) meets an object that is taller/wider/thinner than it assumed -- the error
        # families seen on the RGB chain (can mesh too tall, mouse too thin). Never used in evaluation.
        self.size_scale3 = self.size_scale[:, None].repeat(1, 3)
        if shape_aug is None and os.environ.get('SHAPE_AUG'):   # 2026-12-11: 'lo,hi' per-axis scale (taller / shorter / wider / thinner), train and eval
            shape_aug = tuple(float(x) for x in os.environ['SHAPE_AUG'].split(','))
        if shape_aug is not None:
            g = np.random.default_rng(seed + 777)
            self.size_scale3 = self.size_scale3 * torch.tensor(g.uniform(shape_aug[0], shape_aug[1], (n, 3)), device=device, dtype=torch.float32)
        for e in range(n):
            prim = sim.stage.GetPrimAtPath(f'/World/envs/env_{e}/Object')
            xf = UsdGeom.Xformable(prim)
            op = next((o for o in xf.GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeScale), None) or xf.AddScaleOp()
            op.Set(tuple(float(x) for x in self.size_scale3[e].tolist()))
        for e in range(n):
            base = f'/World/envs/env_{e}/{ROBOTIQ}'
            for a, b in meta['robot_filtered_pairs']:
                pa, pb = sim.stage.GetPrimAtPath(base + a), sim.stage.GetPrimAtPath(base + b)
                if not pa or not pb:
                    raise ValueError('Missing known robot link')
                UsdPhysics.FilteredPairsAPI.Apply(pa).CreateFilteredPairsRel().AddTarget(pb.GetPath())
        sim.reset()
        self.robot, self.obj, self.contact = scene['robot'], scene['cube'], scene['finger_contact']
        self.origins = scene.env_origins
        if not torch.allclose(self.robot.data.root_pos_w - self.origins, torch.zeros(1, device=device), atol=1e-4):
            raise ValueError('robot base is expected at the env origin')
        arm = SceneEntityCfg('robot', joint_names=['panda_joint.*'], body_names=['panda_hand'])
        arm.resolve(scene)
        self.arm_ids = arm.joint_ids
        self.hand_id = arm.body_ids[0]
        self.jac_id = self.hand_id - 1 if self.robot.is_fixed_base else self.hand_id
        self.grip_id = self.robot.find_joints('finger_joint')[0]
        self.ik = DifferentialIKController(DifferentialIKControllerCfg(
            command_type='pose', use_relative_mode=False, ik_method='dls', ik_params={'lambda_val': 0.001}),
            num_envs=n, device=device)
        self.tcp_off = torch.tensor([[0., 0., TCP_OFFSET_Z]], device=device).repeat(n, 1)
        self.ident = torch.tensor([[1., 0., 0., 0.]], device=device).repeat(n, 1)
        self.all_ids = torch.arange(n, device='cpu')
        self.base_mass = self.obj.data.default_mass.clone()
        self.base_mat = self.obj.root_physx_view.get_material_properties().clone()
        hulls = []
        for c, m_ in zip(self.case_dirs, metas):
            st = Usd.Stage.Open(str(c / m_['object']['usda']))
            pts = np.array(UsdGeom.Mesh(st.GetPrimAtPath('/Object/Mesh')).GetPointsAttr().Get())
            hulls.append(trimesh.PointCloud(pts).convex_hull.vertices)
        vmax = max(len(h) for h in hulls)
        hulls = [np.concatenate([h, np.repeat(h[:1], vmax - len(h), 0)]) for h in hulls]   # pad by repeating a vertex (min over vertices unchanged)
        self.hull = torch.tensor(np.stack(hulls), device=device, dtype=torch.float32)[self.case_of_env]   # (n, Vmax, 3)
        # Object-geometry observation (SAC-8; bounding-box features as in "Efficient Representations of Object Geometry for
        # RL of Interactive Grasping Policies", 2022): sorted extents of the PLANNING mesh the nominal was made from, and a
        # noisy robot-side estimate of the TRUE object's sorted extents (5% per-episode noise; a depth-camera-like reading).
        self.geom_obs = geom_obs
        def _ext(P):
            P = P - P.mean(0); w, v = np.linalg.eigh(np.cov(P.T)); Q = P @ v
            return np.sort(Q.max(0) - Q.min(0))[::-1]
        plan_ext = []
        for h, m_ in zip(hulls, metas):
            if 'procedural' in m_:
                plan_ext.append(np.sort(np.array(m_['procedural']['true_extents_m']) * np.array(m_['procedural']['plan_error_scale']))[::-1])
            elif m_.get('rgb_mesh_extents_m'):
                plan_ext.append(np.sort(np.array(m_['rgb_mesh_extents_m']))[::-1])
            else:
                plan_ext.append(_ext(h))
        self.plan_ext = torch.tensor(np.stack(plan_ext), device=device, dtype=torch.float32)[self.case_of_env]
        true_ext = torch.tensor(np.stack([_ext(h) for h in hulls]), device=device, dtype=torch.float32)[self.case_of_env]
        self.true_ext = true_ext * self.size_scale3.sort(1, descending=True).values.mean(1, keepdim=True)
        self.ext_noise = torch.ones(n, 3, device=device)
        # Shape observation (M5; replaces geom_obs, which leaked the simulator's true extents): a pose-free descriptor of the
        # PLANNING mesh only -- the RGB mesh on RGB cases, the perturbed plan mesh on training cases (ResDex / Huang 2021:
        # a geometry code the policy can also perceive at test time).
        self.shape_obs = shape_obs
        # post_mask (M5c): residual forced to zero from release on; the release/withdraw stays the scripted retreat (hybrid
        # residual RL with a fixed release transition, arXiv 2609.19962), the residual only corrects reach/grasp/carry/place.
        self.post_mask = post_mask
        # contact_obs (M5e): actor sees a coarse per-finger contact force (max over each finger's links, clamped 10 N, x(1+0.2 noise)
        # + 0.2 N noise) -- a gripper-side touch signal a real gripper gives via current / pad sensors. Touch feedback is what lets one
        # policy generalise across unseen objects in Yin et al. 2023 (Rotating without Seeing) and Qi et al. 2023 (vision+touch).
        self.contact_obs = contact_obs
        self.touch_gen = torch.Generator(device=device).manual_seed(int(seed) + 4242)   # own RNG: keeps obs_gen draws identical to the base run
        if shape_obs:
            desc = []
            for c, m_, h in zip(self.case_dirs, metas, hulls):
                tdir = (m_.get('perception') or {}).get('track_dir')
                if (c / 'plan_mesh.glb').exists():
                    pts = _surface(trimesh.load(c / 'plan_mesh.glb', force='mesh'))
                elif tdir and (Path(tdir) / 'object_mesh_metric.npz').exists():
                    z = np.load(Path(tdir) / 'object_mesh_metric.npz')
                    pts = _surface(trimesh.Trimesh(z['vertices'], z['faces'], process=False))
                elif m_.get('nominal_source') == 'gt':
                    # ideal-perception arm: the nominal was planned on the object's own mesh (the USD), so that is the planning mesh
                    st = Usd.Stage.Open(str(c / m_['object']['usda'])); um = UsdGeom.Mesh(st.GetPrimAtPath('/Object/Mesh'))
                    V = np.array(um.GetPointsAttr().Get()); Fi = np.array(um.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                    pts = _surface(trimesh.Trimesh(V, Fi, process=False))
                else:
                    raise ValueError(f'shape_obs: no planning mesh for {c}')
                desc.append(shape_descriptor(pts))
            self.shape_desc = torch.tensor(np.stack(desc), device=device, dtype=torch.float32)[self.case_of_env]
        if video:
            cam = scene['tiled_camera']
            eye = torch.tensor([1.30, .75, .65], device=device).repeat(n, 1) + self.origins
            look = torch.tensor([.53, .08, .10], device=device).repeat(n, 1) + self.origins
            if os.environ.get('REC_CAM') == 'object':   # close-up on the object's start (default view keeps old videos comparable)
                o = torch.tensor(inits[:, :3], device=device)[self.case_of_env] + self.origins
                look = o + torch.tensor([0., 0., .08], device=device)
                eye = look + torch.tensor([.42, .38, .28], device=device)
            cam.set_world_poses_from_view(eye, look)

        # ---- nominal ----
        # Nominals of all cases padded to the longest (last row repeated); per-env length Tn ends each env's episode.
        Ts = [len(nm['phase_id']) for nm in noms]
        Tmax = max(Ts)

        def _pad(x, T_):
            return np.concatenate([x, np.repeat(x[-1:], Tmax - T_, 0)], 0)
        self.cmd = torch.tensor(np.stack([_pad(nm['tcp_command_base'], T_) for nm, T_ in zip(noms, Ts)]), device=device)   # (C, Tmax, 7)
        self.width = torch.tensor(np.stack([_pad(nm['gripper_width_m'], T_) for nm, T_ in zip(noms, Ts)]), device=device)  # (C, Tmax)
        self.phase = torch.tensor(np.stack([_pad(nm['phase_id'].astype(np.int64), T_) for nm, T_ in zip(noms, Ts)]), device=device)
        self.names = meta['phases']
        self.T = Tmax
        self.Tn = torch.tensor(Ts, device=device, dtype=torch.long)[self.case_of_env]    # (n,) nominal length of each env's case
        # TASK_AB=1 (user decision 2026-12-11): the task is "object from A to B". The episode ends when the scripted 'withdraw'
        # phase would start (the withdraw / observe phases are a hand-written script, not part of the demonstration); the three
        # withdraw checks leave the success definition. Default (unset) = the earlier ten-check episode.
        self.task_ab = os.environ.get('TASK_AB') == '1'
        if self.task_ab:
            wd_i = self.names.index('withdraw')
            Ts_ab = [int((nm['phase_id'] < wd_i).sum()) for nm in noms]
            self.T = max(Ts_ab)
            self.Tn = torch.tensor(Ts_ab, device=device, dtype=torch.long)[self.case_of_env]
        self.max_episode_length = int(math.ceil(self.T / DECIMATION))
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=device)
        self.k = torch.zeros(n, dtype=torch.long, device=device)   # physics-step index into the nominal
        init_c = torch.tensor(inits, device=device)                                             # (C, 7)
        self.init_pose = init_c[self.case_of_env]                                              # (n, 7)
        goal_c = torch.tensor(np.array([np.array(m_['object']['initial_pose_world'][:2]) + np.array(m_['place_displacement_world_m'][:2])
                                        for m_ in metas]), device=device, dtype=torch.float32)  # (C, 2)
        self.goal_xy = goal_c[self.case_of_env]                                                # (n, 2)
        self.acc = meta['acceptance']
        self.carry_phases = set(meta.get('carry_phases', ['hold']))
        ph = {k: i for i, k in enumerate(self.names)}
        self.ph = ph
        refs, tios, ws, wrs, wgs = [], [], [], [], []
        for c_ in range(C):
            cmd_c, ph_c, T_c, ip = self.cmd[c_], self.phase[c_], Ts[c_], init_c[c_]
            k_close_end = int((ph_c[:T_c] == ph['close']).nonzero().max())
            k_rel = int((ph_c[:T_c] == ph['release']).nonzero().min())
            # Reference object pose while carried: nominal TCP(k) o (nominal TCP at grasp)^-1 o nominal object start.
            ci, cq = cmd_c[k_close_end, :3], cmd_c[k_close_end, 3:]
            rel_p, rel_q = subtract_frame_transforms(ci[None], cq[None], ip[None, :3], ip[None, 3:])
            rp, rq = combine_frame_transforms(cmd_c[:, :3], cmd_c[:, 3:], rel_p.expand(Tmax, -1), rel_q.expand(Tmax, -1))
            ref = torch.cat([rp, rq], 1)
            ref[:k_close_end] = ip
            ref[k_rel:] = ref[k_rel - 1]
            refs.append(ref)
            # Nominal TCP relative to the nominal object start pose (re-expressed on the actual object for the reach reward).
            gp, gq = subtract_frame_transforms(ip[None, :3].expand(Tmax, -1), ip[None, 3:].expand(Tmax, -1), cmd_c[:, :3], cmd_c[:, 3:])
            tios.append(torch.cat([gp, gq], 1))
            w = torch.zeros(Tmax, device=device)
            k_lift = (ph_c[:T_c] == ph['lift']).nonzero().flatten()
            w[:int(k_lift.min())] = 1.0
            w[k_lift] = torch.linspace(1.0, 0.0, len(k_lift), device=device)
            # se2 rotation weight: 0 while at home (settle), ramps to 1 over approach_above, then the shift ramp. Rotating the
            # home pose about the object (up to 30 deg at ~0.5 m) would command a jump of the whole arm at the start.
            wr = w.clone()
            k_app = (ph_c[:T_c] == ph['approach_above']).nonzero().flatten()
            wr[:int(k_app.min())] = 0.0
            wr[k_app] = torch.linspace(0.0, 1.0, len(k_app), device=device)
            ws.append(w)
            wrs.append(wr)
            wg = torch.zeros(Tmax, device=device)   # goal shift weight: 0 until transport, ramps to 1 over transport, 1 afterwards
            k_tr = (ph_c[:T_c] == ph['transport']).nonzero().flatten()
            wg[k_tr] = torch.linspace(0.0, 1.0, len(k_tr), device=device)
            wg[int(k_tr.max()) + 1:] = 1.0
            wgs.append(wg)
        self.ref_obj = torch.stack(refs)          # (C, Tmax, 7) base frame
        self.tcp_in_obj = torch.stack(tios)       # (C, Tmax, 7)
        self.retarget_w = torch.stack(ws)         # (C, Tmax)
        self.retarget_wrot = torch.stack(wrs)     # (C, Tmax)
        # GOAL_RAND_M (2026-12-11, user: vary point B too): per-episode offset of the place target, uniform over a disk of this
        # radius. The re-targeted nominal and the object reference are blended to the shifted target over 'transport'.
        self.goal_w = torch.stack(wgs)
        self.goal_rand = float(os.environ.get('GOAL_RAND_M', '0'))
        self.goal_gen = torch.Generator(device=device).manual_seed(int(seed) + 4242)
        self.goal_off = torch.zeros(self.num_envs, 3, device=device)
        self.goal_xy0 = self.goal_xy.clone()
        self.is_pre = torch.tensor([self.names[i] in PRE_GRASP for i in range(len(self.names))], device=device)
        self.is_carry = torch.tensor([self.names[i] in CARRY for i in range(len(self.names))], device=device)
        self.is_hold = torch.tensor([self.names[i] in self.carry_phases for i in range(len(self.names))], device=device)
        self.is_post = torch.tensor([self.names[i] in POST for i in range(len(self.names))], device=device)
        self.is_wd = torch.tensor([self.names[i] in ('withdraw', 'observe_clear') for i in range(len(self.names))], device=device)
        # scratch baseline: the nominal (with the B1 re-targeting) is followed only through 'approach_above', i.e. it only
        # brings the robot to the pre-manipulation pose above the estimated object; from the first 'descend' step the policy
        # owns the TCP and width command (integrated deltas, zero action = hold still). The human demonstration then enters
        # only through the reference object trajectory (reward, observation) and the phase clock.
        self.scratch = bool(scratch)
        self.cfg['scratch'] = dict(pos_m=SCR_POS_M, rot_rad=SCR_ROT_RAD, width_m=SCR_WIDTH_M, box_m=SCR_BOX_M) if scratch else None
        self.scratch_from = scratch if isinstance(scratch, str) else 'descend'   # 'close': hand over with the open fingers already around the object (closest to H2S2R's pre-manipulation hand pose)
        self.k_ctrl = torch.tensor([int((self.phase[c_, :Ts[c_]] == ph[self.scratch_from]).nonzero().min()) for c_ in range(C)],
                                   device=device)[self.case_of_env]
        lo = torch.stack([self.cmd[c_, :Ts[c_], :3].min(0).values for c_ in range(C)])[self.case_of_env] - SCR_BOX_M
        hi = torch.stack([self.cmd[c_, :Ts[c_], :3].max(0).values for c_ in range(C)])[self.case_of_env] + SCR_BOX_M
        self.s_lo, self.s_hi = lo, hi
        self.s_p = torch.zeros(n, 3, device=device)
        self.s_q = torch.zeros(n, 4, device=device)
        self.s_q[:, 0] = 1
        self.s_w = torch.zeros(n, device=device)
        self.s_on = torch.zeros(n, dtype=torch.bool, device=device)

        # ---- per-env state ----
        self.pert = {k: torch.zeros(n, device=device) for k in ('dx', 'dy', 'yaw_deg', 'mass_scale', 'friction_scale')}
        self.obs_bias = torch.zeros(n, 4, device=device)
        self.prev_action = torch.zeros(n, NUM_ACTIONS, device=device)
        self.prev_phi = torch.zeros(n, 3, device=device)     # previous potentials (reach, track, place) for delta mode
        self.phi_valid = torch.zeros(n, dtype=torch.bool, device=device)
        self.err_close_acc = []                              # reach error at the last 'close' step (metric)
        self.hold_bottom_min = torch.full((n,), 1e9, device=device)
        self.hold_rel0 = torch.zeros(n, 3, device=device)
        self.hold_started = torch.zeros(n, dtype=torch.bool, device=device)
        self.hold_drift = torch.zeros(n, device=device)
        self.hold_two_finger = torch.zeros(n, device=device)
        self.hold_steps = torch.zeros(n, device=device)
        self.wd_force_max = torch.zeros(n, device=device)
        P_ = len(meta['phases'])
        self.fz_clamp, self.fz_steps, self.fz_terr = (torch.zeros(n, P_, device=device) for _ in range(3))
        self.fz_vmax = torch.zeros(n, device=device)
        self.fz_trace = []
        self.fz_ctrace = []
        self.fz_reach = torch.full((n,), float('nan'), device=device)   # TCP error vs the planned grasp on the actual object at first two-finger contact
        self.trk = torch.zeros(n, 5, device=device)   # carry-phase sums: pos err, rot err, steps, max pos err, max rot err
        self.snap = {ph_: dict(pos=torch.zeros(n, 3, device=device), quat=torch.zeros(n, 4, device=device),
                               bottom=torch.zeros(n, device=device), motor=torch.zeros(n, device=device))
                     for ph_ in ('hold', 'after_release', 'observe_clear')}
        self.last_checks = {}
        self.episode_stats = dict(success=[], first_fail={})
        self.sticky = {'/success/episode_rate': 0.0, '/success/finished_rate': 0.0, '/success/early_fell_count': 0.0}
        self.reset()

    # ------------------------------------------------------------------ helpers
    def _sample_pert(self, n):
        if self.fixed_pert is not None:
            return {k: np.asarray(v, dtype=np.float64)[:n] for k, v in self.fixed_pert.items()}
        seed = int(self.gen.integers(1 << 31))
        return sample_perturbations(n, self.perturb_mode, seed, self.size_rand)

    def _obj_state(self):
        p = self.obj.data.root_pose_w
        lp = p[:, :3] - self.origins
        n = self.num_envs
        v = quat_apply(p[:, None, 3:].expand(-1, self.hull.shape[1], -1).reshape(-1, 4),
                       (self.hull * self.size_scale3[:, None, :]).reshape(-1, 3)).reshape(n, -1, 3)
        bottom = (v[..., 2] + p[:, None, 2]).min(1).values
        return lp, p[:, 3:], bottom

    def _tcp_actual(self):
        hp_w = self.robot.data.body_pose_w[:, self.hand_id]
        hpos_b, hquat_b = subtract_frame_transforms(self.robot.data.root_pose_w[:, :3], self.robot.data.root_pose_w[:, 3:7],
                                                    hp_w[:, :3], hp_w[:, 3:7])
        tp, tq = combine_frame_transforms(hpos_b, hquat_b, self.tcp_off, self.ident)
        return hpos_b, hquat_b, tp, tq

    # ------------------------------------------------------------------ reset
    def reset_idx(self, ids):
        if len(ids) == 0:
            return
        n = len(ids)
        dev = self.device
        p = self._sample_pert(n)
        ids_cpu = ids.cpu()
        for key in self.pert:
            self.pert[key][ids] = torch.tensor(p[key], device=dev, dtype=torch.float32)
        jp = self.robot.data.default_joint_pos[ids].clone()
        self.robot.write_joint_state_to_sim(jp, torch.zeros_like(jp), env_ids=ids)
        self.robot.set_joint_position_target(jp, env_ids=ids)
        pos = self.init_pose[ids, :3] + self.origins[ids]
        pos[:, 0] += self.pert['dx'][ids]
        pos[:, 1] += self.pert['dy'][ids]
        yaw = torch.deg2rad(self.pert['yaw_deg'][ids])
        q_yaw = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        quat = quat_mul(q_yaw, self.init_pose[ids, 3:])
        self.obj.write_root_pose_to_sim(torch.cat([pos, quat], 1), env_ids=ids)
        self.obj.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=ids)
        masses = self.obj.root_physx_view.get_masses()
        masses[ids_cpu] = self.base_mass[ids_cpu] * self.pert['mass_scale'][ids].cpu()[:, None].to(masses.dtype)
        self.obj.root_physx_view.set_masses(masses, self.all_ids)
        mats = self.obj.root_physx_view.get_material_properties()
        fs = self.pert['friction_scale'][ids].cpu()[:, None].to(mats.dtype)
        mats[ids_cpu, ..., 0] = self.base_mat[ids_cpu, ..., 0] * fs
        mats[ids_cpu, ..., 1] = self.base_mat[ids_cpu, ..., 1] * fs
        self.obj.root_physx_view.set_material_properties(mats, self.all_ids)
        if self.goal_rand > 0:
            r_ = self.goal_rand * torch.sqrt(torch.rand(n, device=dev, generator=self.goal_gen))
            a_ = 2 * math.pi * torch.rand(n, device=dev, generator=self.goal_gen)
            self.goal_off[ids, 0], self.goal_off[ids, 1] = r_ * torch.cos(a_), r_ * torch.sin(a_)
            self.goal_xy[ids] = self.goal_xy0[ids] + self.goal_off[ids, :2]
        self.k[ids] = 0
        self.episode_length_buf[ids] = 0
        self.prev_action[ids] = 0
        self.s_on[ids] = False
        self.phi_valid[ids] = False
        self.obs_bias[ids, :3] = torch.randn(n, 3, device=dev, generator=self.obs_gen) * OBS_NOISE['pos_bias_m']
        self.obs_bias[ids, 3] = torch.randn(n, device=dev, generator=self.obs_gen) * OBS_NOISE['yaw_bias_rad']
        self.ext_noise[ids] = 1 + 0.05 * torch.randn(n, 3, device=dev, generator=self.obs_gen) if self.use_obs_noise else 1
        if self.retarget:
            if self.retarget_shift is None:
                self.retarget_shift = torch.zeros(self.num_envs, 3, device=dev)
            est_off = torch.stack([self.pert['dx'][ids], self.pert['dy'][ids], torch.zeros(n, device=dev)], 1)
            if self.use_obs_noise:
                est_off = est_off + self.obs_bias[ids, :3] * torch.tensor([1., 1., 0.], device=dev)
            if self.retarget == 'bounded':
                est_off = est_off.clamp(-RES_POS_M, RES_POS_M)
            self.retarget_shift[ids] = est_off
            if self.retarget in ('se2', 'se2r'):
                if getattr(self, 'retarget_yaw', None) is None:
                    self.rot_off = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
                    self.retarget_yaw = torch.zeros(self.num_envs, device=dev)
                est_yaw = torch.deg2rad(self.pert['yaw_deg'][ids])
                if self.use_obs_noise:
                    est_yaw = est_yaw + self.obs_bias[ids, 3]
                self.retarget_yaw[ids] = est_yaw
                self.rot_off[ids] = False
        self.hold_bottom_min[ids] = 1e9
        self.hold_started[ids] = False
        self.hold_drift[ids] = 0
        self.hold_two_finger[ids] = 0
        self.hold_steps[ids] = 0
        self.wd_force_max[ids] = 0
        self.trk[ids] = 0
        self.fz_clamp[ids] = 0; self.fz_steps[ids] = 0; self.fz_terr[ids] = 0; self.fz_vmax[ids] = 0; self.fz_reach[ids] = float('nan')
        self.ik.reset(ids)

    def reset(self):
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        if self.stagger:
            # Without this every env runs the T-step nominal in lockstep, so each PPO rollout (64 policy steps) covers
            # a single ~10% slice of the episode and the critic/actor only ever see one phase per iteration.
            g = torch.Generator(device='cpu').manual_seed(self.seed + 12345)
            self.k = -torch.randint(0, self.T, (self.num_envs,), generator=g).to(self.device)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.dt)
        return self.get_observations(), {}

    # ------------------------------------------------------------------ observations
    def get_observations(self):
        n, dev = self.num_envs, self.device
        kk = torch.minimum(self.k.clamp(min=0), self.Tn - 1)
        k_ahead = torch.minimum((self.k + DECIMATION * 10).clamp(min=0), self.Tn - 1)
        lp, lq, bottom = self._obj_state()
        hpos_b, hquat_b, tp, tq = self._tcp_actual()
        # noisy object pose estimate (actor): per-episode bias + per-step jitter in position and yaw
        if self.use_obs_noise:
            est_p = lp + self.obs_bias[:, :3] + torch.randn(n, 3, device=dev, generator=self.obs_gen) * OBS_NOISE['pos_jitter_m']
            yaw = self.obs_bias[:, 3] + torch.randn(n, device=dev, generator=self.obs_gen) * OBS_NOISE['yaw_jitter_rad']
            est_q = quat_mul(quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw), lq)
        else:
            est_p, est_q = lp, lq
        q = self.robot.data.joint_pos[:, self.arm_ids]
        qd = self.robot.data.joint_vel[:, self.arm_ids]
        grip = self.robot.data.joint_pos[:, self.grip_id]
        phase_1h = torch.nn.functional.one_hot(self.phase[self.case_of_env, kk], len(self.names)).float()
        tfrac = (kk.float() / self.Tn.float())[:, None]
        nom_now = self.cmd[self.case_of_env, kk]
        nom_ahead = self.cmd[self.case_of_env, k_ahead]
        obj_in_tcp_p, obj_in_tcp_q = subtract_frame_transforms(tp, tq, est_p, est_q)
        # explicit perturbation features from the *estimate*: object offset from the nominal start pose, and the
        # nominal TCP re-expressed on the estimated object minus the nominal TCP (rigid re-targeting hint)
        delta_p = est_p - self.init_pose[:, :3]
        q_rel = quat_mul(est_q, quat_inv(self.init_pose[:, 3:]))
        yaw_rel = torch.atan2(2 * (q_rel[:, 0] * q_rel[:, 3] + q_rel[:, 1] * q_rel[:, 2]),
                              1 - 2 * (q_rel[:, 2] ** 2 + q_rel[:, 3] ** 2))
        des_p, des_q = combine_frame_transforms(est_p, est_q, self.tcp_in_obj[self.case_of_env, kk, :3], self.tcp_in_obj[self.case_of_env, kk, 3:])
        self.bc_target_shift = (des_p - nom_now[:, :3]) * self.retarget_w[self.case_of_env, kk][:, None]   # B1 shift from the estimate (warm start)
        hint = torch.cat([delta_p, torch.sin(yaw_rel)[:, None], torch.cos(yaw_rel)[:, None], des_p - nom_now[:, :3],
                          quat_mul(des_q, quat_inv(nom_now[:, 3:]))], 1)
        o_nom, o_ahead, o_w = nom_now, nom_ahead - nom_now, self.width[self.case_of_env, kk][:, None]
        if self.scratch:
            # no robot nominal in the observation once the policy is in control: its own integrated command, the reference
            # object pose 0.5 s ahead relative to the estimated object (the demonstration's object motion), and no B1 hint
            on = self.s_on[:, None]
            ref_a = self.ref_obj[self.case_of_env, k_ahead]
            o_nom = torch.where(on, torch.cat([self.s_p, self.s_q], 1), nom_now)
            o_ahead = torch.cat([ref_a[:, :3] - est_p, ref_a[:, 3:]], 1)
            o_w = torch.where(on, self.s_w[:, None], o_w)
            hint = torch.cat([hint[:, :5], torch.where(on, torch.zeros_like(hint[:, 5:]), hint[:, 5:])], 1)
        policy = torch.cat([q, qd * 0.1, tp, tq, grip, o_nom, o_ahead, o_w,
                            est_p, est_q, obj_in_tcp_p, obj_in_tcp_q, hint, phase_1h, tfrac, self.prev_action], 1)
        if self.geom_obs:
            policy = torch.cat([policy, self.plan_ext * 10, self.true_ext * self.ext_noise * 10], 1)   # decimetres
        if self.shape_obs:
            policy = torch.cat([policy, self.shape_desc], 1)
        f = self.contact.data.force_matrix_w[:, 0]
        fn = torch.linalg.vector_norm(f, dim=-1)
        if self.contact_obs:
            tf = torch.stack([fn[:, LEFT_IDX].reshape(n, -1).max(1).values, fn[:, RIGHT_IDX].reshape(n, -1).max(1).values], 1).clamp(max=10.)
            if self.use_obs_noise:
                tf = (tf * (1 + 0.2 * torch.randn(n, 2, device=dev, generator=self.touch_gen))
                      + 0.2 * torch.randn(n, 2, device=dev, generator=self.touch_gen)).clamp(min=0.)
            policy = torch.cat([policy, tf * 0.1], 1)
        ov = self.obj.data.root_vel_w
        priv = torch.cat([lp, lq, ov * 0.1, bottom[:, None], fn[:, GRIPPER_IDX].clamp(max=20.) * 0.1,
                          self.pert['mass_scale'][:, None], self.pert['friction_scale'][:, None], self.size_scale[:, None],
                          self.obs_bias], 1)
        critic = torch.cat([policy, priv], 1)
        return TensorDict({'policy': policy, 'critic': critic}, batch_size=[n])

    # ------------------------------------------------------------------ step
    def step(self, actions):
        n, dev = self.num_envs, self.device
        a_new = torch.tanh(actions.clamp(-5, 5)) if self.residual else torch.zeros(n, NUM_ACTIONS, device=dev)
        a = ACTION_SMOOTH * self.prev_action + (1 - ACTION_SMOOTH) * a_new
        d_pos = a[:, :3] * RES_POS_M
        rv = a[:, 3:6] * RES_ROT_RAD
        ang = torch.linalg.vector_norm(rv, dim=1)
        axis = rv / ang.clamp(min=1e-8)[:, None]
        d_q = quat_from_angle_axis(ang, axis)
        d_w = a[:, 6] * RES_WIDTH_M
        rew = torch.zeros(n, device=dev)
        terms = {}
        if self.scratch:
            # integrate the policy's own command for the envs it already controls; the residual on the nominal is off
            on = self.s_on
            sp = (self.s_p + a[:, :3] * SCR_POS_M).clamp(self.s_lo, self.s_hi)
            srv = a[:, 3:6] * SCR_ROT_RAD
            sang = torch.linalg.vector_norm(srv, dim=1)
            sq = quat_mul(quat_from_angle_axis(sang, srv / sang.clamp(min=1e-8)[:, None]), self.s_q)
            sw = (self.s_w + a[:, 6] * SCR_WIDTH_M).clamp(0, GRIPPER_MAX_WIDTH_M)
            self.s_p = torch.where(on[:, None], sp, self.s_p)
            self.s_q = torch.where(on[:, None], sq, self.s_q)
            self.s_w = torch.where(on, sw, self.s_w)
            d_pos, d_w, ang = torch.zeros_like(d_pos), torch.zeros_like(d_w), torch.zeros_like(ang)
            d_q = quat_from_angle_axis(ang, axis)
        for i in range(DECIMATION):
            kk = torch.minimum(self.k.clamp(min=0), self.Tn - 1)
            nom = self.cmd[self.case_of_env, kk]
            nom_p, nom_q = nom[:, :3], nom[:, 3:]
            if self.post_mask:
                pm = (~self.is_post[self.phase[self.case_of_env, kk]]).float()
                shift = d_pos * pm[:, None]
                dq_i = quat_from_angle_axis(ang * pm, axis)
                dw_i = d_w * pm
            else:
                shift, dq_i, dw_i = d_pos, d_q, d_w
            if self.retarget:
                shift = shift + self.retarget_shift * self.retarget_w[self.case_of_env, kk][:, None]
                shift = shift + self.goal_off * self.goal_w[self.case_of_env, kk][:, None]
            if self.retarget in ('se2', 'se2r'):
                # rigid SE(2) re-targeting: rotate the nominal about the vertical axis through the nominal object start
                # by the estimated yaw (weight 0 at home, 1 from the end of approach_above until lift, back to 0 by its end)
                a_z = self.retarget_yaw * self.retarget_wrot[self.case_of_env, kk] * (~self.rot_off).float()
                qz = quat_from_euler_xyz(torch.zeros_like(a_z), torch.zeros_like(a_z), a_z)
                c0 = self.init_pose[:, :3]
                nom_p = quat_apply(qz, nom_p - c0) + c0
                nom_q = quat_mul(qz, nom_q)
            tcp_cmd = torch.cat([nom_p + shift, quat_mul(dq_i, nom_q)], 1)
            if self.scratch:
                take = (self.k >= self.k_ctrl) & ~self.s_on     # hand-over: start from the pre-manipulation command
                self.s_p = torch.where(take[:, None], tcp_cmd[:, :3], self.s_p)
                self.s_q = torch.where(take[:, None], tcp_cmd[:, 3:], self.s_q)
                self.s_w = torch.where(take, self.width[self.case_of_env, kk], self.s_w)
                self.s_on = self.s_on | take
                tcp_cmd = torch.where(self.s_on[:, None], torch.cat([self.s_p, self.s_q], 1), tcp_cmd)
            hand_cmd = torch.cat(combine_frame_transforms(tcp_cmd[:, :3], tcp_cmd[:, 3:], -self.tcp_off, self.ident), 1)
            hpos_b, hquat_b, tp_now, _ = self._tcp_actual()
            self.ik.set_command(hand_cmd)
            jac = self.robot.root_physx_view.get_jacobians()[:, self.jac_id, :, self.arm_ids]
            q = self.robot.data.joint_pos[:, self.arm_ids]
            target = self.ik.compute(hpos_b, hquat_b, jac, q)
            lim = self.robot.data.soft_joint_pos_limits[:, self.arm_ids]
            if self.feas_on:
                ph_k = self.phase[self.case_of_env, kk]
                ar = torch.arange(self.num_envs, device=self.device)
                self.fz_clamp[ar, ph_k] += ((target < lim[..., 0]) | (target > lim[..., 1])).any(1).float()
                self.fz_steps[ar, ph_k] += 1
                self.fz_trace.append(float(((target < lim[..., 0]) | (target > lim[..., 1])).any(1).float().mean()))   # per physics step (eval runs are not staggered)
                self.fz_terr[ar, ph_k] = torch.maximum(self.fz_terr[ar, ph_k], torch.linalg.vector_norm(tp_now - tcp_cmd[:, :3], dim=1))
                self.fz_vmax = torch.maximum(self.fz_vmax, (self.robot.data.joint_vel[:, self.arm_ids].abs() / FRANKA_QD_MAX.to(self.device)).max(1).values)
            if self.retarget == 'se2r':
                out_of_range = ((target < lim[..., 0]) | (target > lim[..., 1])).any(1)
                pre = self.is_pre[self.phase[self.case_of_env, kk]] & (self.retarget_wrot[self.case_of_env, kk] > 0)
                self.rot_off |= out_of_range & pre
            self.robot.set_joint_position_target(torch.clamp(target, lim[..., 0], lim[..., 1]), joint_ids=self.arm_ids)
            w = torch.clamp(self.width[self.case_of_env, kk] + dw_i, 0, GRIPPER_MAX_WIDTH_M)
            if self.scratch:
                w = torch.where(self.s_on, self.s_w, w)
            closed = 1.0 - w / GRIPPER_MAX_WIDTH_M
            self.robot.set_joint_position_target((closed * GRIPPER_CLOSED_JOINT_RAD)[:, None], joint_ids=self.grip_id)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.dt)
            self._score_substep(kk)
            self.k += 1
        self.episode_length_buf += 1
        self.prev_action = a
        # ---- reward (policy rate) ----
        kk = torch.minimum((self.k - 1).clamp(min=0), self.Tn - 1)
        ph = self.phase[self.case_of_env, kk]
        lp, lq, bottom = self._obj_state()
        _, _, tp, tq = self._tcp_actual()
        f = self.contact.data.force_matrix_w[:, 0]
        fn = torch.linalg.vector_norm(f, dim=-1)
        two = (fn[:, LEFT_IDX].sum(1) > 0.05) & (fn[:, RIGHT_IDX].sum(1) > 0.05)
        # reach: nominal TCP re-expressed on the actual object
        gp, gq = self.tcp_in_obj[self.case_of_env, kk, :3], self.tcp_in_obj[self.case_of_env, kk, 3:]
        des_p, des_q = combine_frame_transforms(lp, lq, gp, gq)
        reach_err = torch.linalg.vector_norm(tp - des_p, dim=1)
        pre = self.is_pre[ph]
        phi_reach = torch.exp(-reach_err / REACH_SCALE_M)
        terms['reach'] = pre.float() * phi_reach
        # track: object vs reference trajectory
        ref = self.ref_obj[self.case_of_env, kk]
        track_err = torch.linalg.vector_norm(lp - ref[:, :3], dim=1)
        rot_err = quat_error_magnitude(lq, ref[:, 3:])
        carry = self.is_carry[ph]
        phi_track = torch.exp(-track_err / 0.03) + 0.5 * torch.exp(-rot_err / 0.3)
        terms['track'] = carry.float() * phi_track
        # track_obj (requirement doc WP5 / Phase 5): object pose vs the demonstration's object trajectory, object-centric: the
        # reference is moved with the true start-pose perturbation by the same blend the B1-se2 nominal uses (full offset
        # until lift, back to the demonstrated absolute path by the end of lift). Privileged (reward only, not observed).
        w_s = self.retarget_w[self.case_of_env, kk]
        a_ref = torch.deg2rad(self.pert['yaw_deg']) * self.retarget_wrot[self.case_of_env, kk]
        qz_ref = quat_from_euler_xyz(torch.zeros_like(a_ref), torch.zeros_like(a_ref), a_ref)
        c0 = self.init_pose[:, :3]
        ref_p = quat_apply(qz_ref, ref[:, :3] - c0) + c0
        ref_p = ref_p + torch.stack([self.pert['dx'], self.pert['dy'], torch.zeros_like(a_ref)], 1) * w_s[:, None]
        ref_p = ref_p + self.goal_off * self.goal_w[self.case_of_env, kk][:, None]
        ref_q = quat_mul(qz_ref, ref[:, 3:])
        tro_pos = torch.linalg.vector_norm(lp - ref_p, dim=1)
        tro_rot = quat_error_magnitude(lq, ref_q)
        self.dbg_track = (ref_p, ref_q, lp, lq, tro_pos, tro_rot)   # for rl.m2.eval --dump_traj
        terms['track_obj'] = self.track_w * torch.exp(-self.track_kp * tro_pos ** 2) * torch.exp(-self.track_kr * tro_rot)
        cf = carry.float()
        self.trk[:, 0] += cf * tro_pos
        self.trk[:, 1] += cf * tro_rot
        self.trk[:, 2] += cf
        self.trk[:, 3] = torch.maximum(self.trk[:, 3], cf * tro_pos)
        self.trk[:, 4] = torch.maximum(self.trk[:, 4], cf * tro_rot)
        first = two & torch.isnan(self.fz_reach) & (pre | carry)
        self.fz_reach = torch.where(first, reach_err, self.fz_reach)
        terms['contact'] = 0.5 * (carry & two).float()
        terms['lift'] = 0.5 * (self.is_hold[ph] & (bottom > self.acc['hold_min_object_bottom_m'])).float()
        post = self.is_post[ph]
        place_err = torch.linalg.vector_norm(lp[:, :2] - self.goal_xy, dim=1)
        phi_place = torch.exp(-place_err / 0.03)
        terms['place'] = post.float() * phi_place
        if self.dense_mode == 'delta':
            # potential-based shaping: reward the change the step produced, masked by the current phase; the first step
            # after a reset has no previous potential (delta 0).
            phi = torch.stack([phi_reach, phi_track, phi_place], 1)
            dphi = torch.where(self.phi_valid[:, None], phi - self.prev_phi, torch.zeros_like(phi))
            terms['reach'] = pre.float() * DELTA_GAIN * dphi[:, 0]
            terms['track'] = carry.float() * DELTA_GAIN * dphi[:, 1]
            terms['place'] = post.float() * DELTA_GAIN * dphi[:, 2]
            self.prev_phi = phi
            self.phi_valid[:] = True
        # rev.4: graded withdraw-contact penalty (flag at the acceptance threshold + force magnitude, capped at 1 N) so a
        # small residual change that reduces a brush produces a graded per-step signal instead of a 0/1 flip.
        wd_f = fn[:, GRIPPER_IDX].max(1).values
        terms['wd_contact'] = -self.is_wd[ph].float() * (0.5 * (wd_f > 0.05).float() + torch.clamp(wd_f, max=WD_FORCE_CAP_N) / WD_FORCE_CAP_N)
        # 2026-12-08: 'palm' (opt-in). Graded penalty in every phase for contact between the object and the gripper base
        # (base_link, sensor column 9). Diagnostic artifacts/req_wp5/diag_bbq_wd: on the BBQ bottle the base already rests on
        # the object during transport and keeps touching through the withdraw; the withdraw-only penalty arrives after the
        # cause (same idea as the 'undesired_contacts' penalty term of Isaac Lab's MDP library).
        palm_f = fn[:, PALM_COL]
        terms['palm'] = -PALM_W * (0.5 * (palm_f > 0.05).float() + torch.clamp(palm_f, max=WD_FORCE_CAP_N) / WD_FORCE_CAP_N)
        terms['action'] = -0.05 * (a * a).sum(1)
        fell = (lp[:, 2] < -0.05) | (carry & (track_err > 0.25))
        terms['fell'] = -2.0 * fell.float()
        nxt_ph = self.phase[self.case_of_env, torch.minimum(kk + DECIMATION, self.Tn - 1)]
        lift_end = (ph == self.ph['lift']) & (nxt_ph != self.ph['lift'])
        terms['lift_bonus'] = LIFT_BONUS * (lift_end & two & (bottom > self.acc['hold_min_object_bottom_m'])).float()
        # PPO-1 (2026-11-13, docs/ppo_switch_plan.md): event reward at the end of 'withdraw' if no finger touched the object
        # during the withdraw so far (same 0.05 N threshold as the acceptance check); puts the sparse brush signal near its cause.
        wd_end = (ph == self.ph['withdraw']) & (nxt_ph != self.ph['withdraw'])
        terms['wd_clean'] = WD_CLEAN_BONUS * (wd_end & (self.wd_force_max < 0.05)).float()
        if self.reward_terms is not None and 'mimic' in self.reward_terms:
            # plumbing test: supervised-like reward, applied position residual vs the (true) rigid re-targeting shift
            target = torch.clamp(des_p - self.cmd[self.case_of_env, kk, :3], -RES_POS_M, RES_POS_M)
            terms['mimic'] = -pre.float() * torch.linalg.vector_norm(d_pos - target, dim=1) / RES_POS_M
        for k_, v in terms.items():
            if (self.reward_terms is None and k_ not in ('wd_clean', 'track_obj', 'palm')) or (self.reward_terms is not None and k_ in self.reward_terms):
                rew += v * self.reward_scale
        timeout = self.k >= self.Tn
        done = timeout | (fell & self.early_term)
        # rsl_rl logs only keys present in the first per-step dict of an iteration: emit every key every step,
        # success rates are sticky (last completed batch).
        log = {f'/rew/{k_}': float(v.mean()) for k_, v in terms.items()}
        # phase-conditioned errors (what the residual is supposed to shrink); nan-safe means
        def _m(mask, x):
            return float(x[mask].mean()) if mask.any() else float('nan')
        log['/metric/reach_err_pre_mm'] = 1000 * _m(pre & (ph != self.ph['settle']), reach_err)
        log['/metric/track_err_carry_mm'] = 1000 * _m(carry, track_err)
        log['/metric/place_err_post_mm'] = 1000 * _m(post, place_err)
        log['/metric/trackobj_pos_carry_mm'] = 1000 * _m(carry, tro_pos)
        log['/metric/trackobj_rot_carry_deg'] = 57.2958 * _m(carry, tro_rot)
        close_end = (ph == self.ph['close']) & (self.phase[self.case_of_env, torch.minimum(kk + DECIMATION, self.Tn - 1)] != self.ph['close'])
        if close_end.any():
            self.err_close_acc += reach_err[close_end].tolist()
            self.err_close_acc = self.err_close_acc[-512:]
            self.sticky['/metric/err_at_close_mm'] = 1000 * float(np.mean(self.err_close_acc))
        wd_mask = self.is_wd[ph]
        log['/metric/wd_pen_per_wd_step'] = _m(wd_mask, terms['wd_contact'])      # penalty averaged over withdraw-phase steps only
        log['/metric/wd_contact_frac'] = _m(wd_mask, (wd_f > 0.05).float())      # fraction of withdraw-phase steps with finger contact
        if 'mimic' in terms:
            log['/metric/mimic_pre'] = _m(pre, terms['mimic'])          # per-env value, not diluted by the phase mix
        log['/residual/pos_mean_abs'] = float(a[:, :3].abs().mean())
        log['/residual/rot_mean_abs'] = float(a[:, 3:6].abs().mean())
        log['/residual/width_mean_abs'] = float(a[:, 6].abs().mean())
        extras = dict(time_outs=timeout, log=log)
        if timeout.any():
            ids = timeout.nonzero(as_tuple=False).flatten()
            checks = self._final_checks(ids)
            self.sticky['/metric/wd_force_max_N'] = float(self.wd_force_max[ids].mean())
            self.sticky['/metric/wd_fail_rate'] = (1.0 - float(checks['withdraw_no_finger_contact'].float().mean())) if 'withdraw_no_finger_contact' in checks else 0.0
            succ = torch.stack(list(checks.values())).all(0)
            rew[ids] += SUCCESS_BONUS * self.reward_scale * succ.float()
            self.last_checks = {k_: v for k_, v in checks.items()}
            nt = self.trk[ids, 2].clamp(min=1)
            self.last_track = dict(track_pos_carry_mean_m=self.trk[ids, 0] / nt, track_rot_carry_mean_rad=self.trk[ids, 1] / nt,
                                   track_pos_carry_max_m=self.trk[ids, 3], track_rot_carry_max_rad=self.trk[ids, 4],
                                   reach_err_at_first_contact_m=self.fz_reach[ids])
            if self.feas_on:
                self.last_feas = dict(clamp_frac=(self.fz_clamp[ids] / self.fz_steps[ids].clamp(min=1)).cpu().numpy(),
                                      tcp_err_max_m=self.fz_terr[ids].cpu().numpy(), joint_speed_ratio_max=self.fz_vmax[ids].cpu().numpy())
            self.episode_stats['success'] += succ.cpu().tolist()
            for e in range(len(ids)):
                if not succ[e]:
                    first = next(k_ for k_, v in checks.items() if not v[e])
                    self.episode_stats['first_fail'][first] = self.episode_stats['first_fail'].get(first, 0) + 1
            self.sticky['/success/finished_rate'] = float(succ.float().mean())
            for k_, v in checks.items():
                self.sticky[f'/check/{k_}'] = float(v.float().mean())
        early = fell & ~timeout & self.early_term
        if early.any():
            ne = int(early.sum())
            self.episode_stats['success'] += [False] * ne
            self.episode_stats['first_fail']['fell_early'] = self.episode_stats['first_fail'].get('fell_early', 0) + ne
        if done.any():
            # overall success over the last window of finished episodes (early terminations count as failures)
            win = self.episode_stats['success'][-512:]
            self.sticky['/success/episode_rate'] = float(np.mean(win)) if win else 0.0
            self.sticky['/success/early_fell_count'] = float(self.episode_stats['first_fail'].get('fell_early', 0))
            ids = done.nonzero(as_tuple=False).flatten()
            self.reset_idx(ids)
            self.scene.write_data_to_sim()
        log.update(self.sticky)
        return self.get_observations(), rew, done, extras

    def _score_substep(self, kk):
        ph = self.phase[self.case_of_env, kk]
        lp, lq, bottom = self._obj_state()
        f = self.contact.data.force_matrix_w[:, 0]
        fn = torch.linalg.vector_norm(f, dim=-1)
        left_f, right_f = fn[:, LEFT_IDX].sum(1), fn[:, RIGHT_IDX].sum(1)
        hold = self.is_hold[ph]
        hp = self.robot.data.body_pose_w[:, self.hand_id]
        rel = quat_apply_inverse(hp[:, 3:], self.obj.data.root_pose_w[:, :3] - hp[:, :3])
        start = hold & ~self.hold_started
        self.hold_rel0[start] = rel[start]
        self.hold_started |= hold
        self.hold_drift = torch.where(hold, torch.maximum(self.hold_drift, torch.linalg.vector_norm(rel - self.hold_rel0, dim=1)), self.hold_drift)
        self.hold_bottom_min = torch.where(hold, torch.minimum(self.hold_bottom_min, bottom), self.hold_bottom_min)
        self.hold_two_finger += (hold & (left_f > 0.05) & (right_f > 0.05)).float()
        self.hold_steps += hold.float()
        wd = self.is_wd[ph]
        self.wd_force_max = torch.where(wd, torch.maximum(self.wd_force_max, fn[:, GRIPPER_IDX].max(1).values), self.wd_force_max)
        if self.feas_on:   # eval-only diagnostic: mean contact force per filtered body per physics step (which link touches, when)
            self.fz_ctrace.append(fn.mean(0).cpu().numpy())
        # phase-end snapshots
        nxt = torch.minimum(kk + 1, self.Tn - 1)
        last = (kk == self.Tn - 1) | (self.phase[self.case_of_env, nxt] != ph)
        motor = self.robot.data.joint_pos[:, self.grip_id[0]]
        for name, s in self.snap.items():
            m = last & (ph == self.ph[name])
            if m.any():
                s['pos'][m] = lp[m]
                s['quat'][m] = lq[m]
                s['bottom'][m] = bottom[m]
                s['motor'][m] = motor[m]

    def _final_checks(self, ids):
        acc, dev = self.acc, self.device
        held, rel_, wd = (self.snap[k] for k in ('hold', 'after_release', 'observe_clear'))
        release_drop = held['bottom'][ids] - rel_['bottom'][ids]
        place_err = torch.linalg.vector_norm(rel_['pos'][ids, :2] - self.goal_xy[ids], dim=1)
        wd_motion = torch.linalg.vector_norm(wd['pos'][ids] - rel_['pos'][ids], dim=1)
        z = torch.tensor([[0., 0., 1.]], device=dev).repeat(len(ids), 1)
        ax_rel, ax_wd = quat_apply(rel_['quat'][ids], z), quat_apply(wd['quat'][ids], z)
        wd_axis_deg = torch.rad2deg(torch.arccos(torch.clamp((ax_rel * ax_wd).sum(1), -1, 1)))
        checks = dict(
            lift=self.hold_bottom_min[ids] > acc['hold_min_object_bottom_m'],
            hold=self.hold_drift[ids] < acc['hold_max_relative_drift_m'],
            release_drop=release_drop > acc['release_min_drop_m'],
            released_near_table=rel_['bottom'][ids].abs() < acc['after_release_max_bottom_m'],
            gripper_reopened=rel_['motor'][ids] < 0.1,
            placed_within_30mm=place_err < 0.03,
            withdraw_object_still=wd_motion < 0.005,
            withdraw_axis_still=wd_axis_deg < 5.0,
            withdraw_no_finger_contact=self.wd_force_max[ids] < 0.05,
        )
        if self.meta.get('two_finger_check'):
            checks['carry_two_finger_95'] = self.hold_two_finger[ids] / self.hold_steps[ids].clamp(min=1) >= 0.95
        if self.task_ab:
            for k_ in ('withdraw_object_still', 'withdraw_axis_still', 'withdraw_no_finger_contact'):
                checks.pop(k_)
        self.last_metrics = dict(place_xy_error_m=place_err, hold_min_bottom_m=self.hold_bottom_min[ids],
                                 hold_drift_m=self.hold_drift[ids], release_drop_m=release_drop, withdraw_motion_m=wd_motion,
                                 withdraw_finger_force_max_N=self.wd_force_max[ids],
                                 hold_two_finger_frac=self.hold_two_finger[ids] / self.hold_steps[ids].clamp(min=1))
        return checks
