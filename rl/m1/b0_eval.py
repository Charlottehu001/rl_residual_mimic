"""M1 / B0: open-loop replay of a frozen RGB nominal in N parallel Isaac Lab envs.

Every env replays the *same* absolute base-frame TCP + gripper-width command
sequence (rl/m1/extract_nominal.py) with no object feedback.  Envs differ only
in the sampled perturbation of the object (initial XY / yaw, mass, friction).
Physics, gripper drive, solver iterations and robot CAD-neighbour filtering are
copied from the accepted single-env run (meta.json).

Simulator object state is used for scoring only.

usage (isaaclab env):
  python -m rl.m1.b0_eval --case D01 --num_envs 16 --perturb none --output artifacts/m1_b0/runs/D01_consistency --headless
  python -m rl.m1.b0_eval --case D01 --num_envs 64 --perturb random --seed 0 --output ... --headless
  python -m rl.m1.b0_eval --case D01 --num_envs 64 --perturb sweep_xy --output ... --headless
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--case', required=True)
parser.add_argument('--num_envs', type=int, default=16)
parser.add_argument('--perturb', default='none',
                    choices=['none', 'random', 'sweep_xy', 'sweep_yaw', 'sweep_mass', 'sweep_friction', 'sweep_scale'])
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--nominal_root', type=Path, default=Path('artifacts/m1_b0/nominal'))
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--video', action='store_true', help='tiled per-env video of the first 16 envs')
args, remaining = parser.parse_known_args()
if args.video and '--enable_cameras' not in remaining:
    remaining.append('--enable_cameras')
# The shared robot module launches the Isaac app on import (same as the accepted run's entry).
sys.argv = [sys.argv[0], *remaining]
from franka_robotiq_env import isaac_ros2_control as control  # noqa: E402

app = control.simulation_app
args.device = control.args_cli.device

import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from pxr import UsdPhysics  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg  # noqa: E402
from isaaclab.utils.math import (combine_frame_transforms, quat_apply, quat_apply_inverse, quat_from_euler_xyz,  # noqa: E402
                                 quat_mul, subtract_frame_transforms)

GRIPPER_CLOSED_JOINT_RAD = control.GRIPPER_CLOSED_JOINT_RAD
GRIPPER_MAX_WIDTH_M = control.GRIPPER_MAX_WIDTH_M
FrankaRobotiqSceneCfg = control.FrankaRobotiqSceneCfg

TCP_OFFSET_Z = 0.165
ROBOTIQ = 'Robot/Robotiq_2F_85_edit/Robotiq_2F_85/'
# contact filters 0/1 = inner fingers (pads), 2 = table, then the remaining gripper links (same order as below)
GRIPPER_EXTRA_LINKS = ['left_inner_knuckle', 'left_outer_finger', 'left_outer_knuckle',
                       'right_inner_knuckle', 'right_outer_finger', 'right_outer_knuckle', 'base_link']
LEFT_IDX, RIGHT_IDX = [0, 3, 4, 5], [1, 6, 7, 8]      # left / right finger assemblies
GRIPPER_IDX = [0, 1, 3, 4, 5, 6, 7, 8, 9]
RANGES = dict(xy_radius_m=0.05, yaw_deg=30.0, mass_scale=(0.5, 2.0), friction_scale=(0.5, 1.2), size_scale=(0.9, 1.1))
SWEEPS = dict(sweep_xy=[0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08],
              sweep_yaw=[0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0],
              sweep_mass=[0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
              sweep_friction=[1.2, 1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2],
              sweep_scale=[0.85, 0.9, 0.95, 1.0, 1.0, 1.05, 1.1, 1.15])
# size_scale applies only to nominals whose meta sets object.size_randomization (M1 v1.3 GT nominals);
# the earlier D01/D03 runs had no size term and are reproduced unchanged.


def sample_perturbations(n, mode, seed, size_rand=False):
    g = np.random.default_rng(seed)
    p = dict(dx=np.zeros(n), dy=np.zeros(n), yaw_deg=np.zeros(n), mass_scale=np.ones(n), friction_scale=np.ones(n),
             size_scale=np.ones(n))
    if mode == 'random':
        r = RANGES['xy_radius_m'] * np.sqrt(g.uniform(0, 1, n))  # uniform over the disk
        a = g.uniform(0, 2 * np.pi, n)
        p['dx'], p['dy'] = r * np.cos(a), r * np.sin(a)
        p['yaw_deg'] = g.uniform(-RANGES['yaw_deg'], RANGES['yaw_deg'], n)
        lo, hi = RANGES['mass_scale']
        p['mass_scale'] = np.exp(g.uniform(np.log(lo), np.log(hi), n))
        p['friction_scale'] = g.uniform(*RANGES['friction_scale'], n)
        p['size_scale'] = g.uniform(*RANGES['size_scale'], n) if size_rand else np.ones(n)
    elif mode.startswith('sweep'):
        levels = SWEEPS[mode]
        if n % len(levels):
            raise ValueError(f'num_envs must be a multiple of {len(levels)}')
        rep = n // len(levels)
        level = np.repeat(levels, rep)
        k = np.tile(np.arange(rep), len(levels))
        if mode == 'sweep_xy':  # same radius, evenly spread directions
            a = 2 * np.pi * k / rep
            p['dx'], p['dy'] = level * np.cos(a), level * np.sin(a)
        elif mode == 'sweep_yaw':  # alternate sign
            p['yaw_deg'] = level * np.where(k % 2 == 0, 1, -1)
        elif mode == 'sweep_mass':
            p['mass_scale'] = level
        elif mode == 'sweep_scale':
            p['size_scale'] = level
        else:
            p['friction_scale'] = level
        p['level'] = level
    return p


def main():
    case_dir = args.nominal_root / args.case
    meta = json.loads((case_dir / 'meta.json').read_text())
    nom = np.load(case_dir / 'nominal.npz')
    if args.output.exists():
        raise ValueError('Refusing to overwrite a run directory')
    args.output.mkdir(parents=True)
    n, dt = args.num_envs, meta['physics_dt']
    stride = round(0.05 / dt)

    # ---- scene: identical settings to the accepted single-env run ----
    cfg = FrankaRobotiqSceneCfg(num_envs=n, env_spacing=2.0, replicate_physics=False)
    cfg.robot.actuators['gripper_drive'].stiffness = meta['gripper']['stiffness']
    cfg.robot.actuators['gripper_drive'].damping = meta['gripper']['damping']
    cfg.robot.actuators['gripper_drive'].effort_limit_sim = meta['gripper']['effort_limit']
    cfg.robot.spawn.articulation_props.solver_position_iteration_count = meta['solver_iterations']
    cfg.robot.spawn.articulation_props.solver_velocity_iteration_count = 4
    cfg.ground.init_state.pos = (0, 0, -.12)
    init = meta['object']['initial_pose_world']
    cfg.cube = RigidObjectCfg(
        prim_path='{ENV_REGEX_NS}/Object',
        spawn=sim_utils.UsdFileCfg(
            usd_path=str((case_dir / meta['object']['usda']).resolve()), activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.,
                                                         solver_position_iteration_count=meta['solver_iterations'],
                                                         solver_velocity_iteration_count=4)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(init[:3]), rot=tuple(init[3:])))
    prefix = '{ENV_REGEX_NS}/' + ROBOTIQ
    cfg.finger_contact = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Object', update_period=0., history_length=1,
        filter_prim_paths_expr=[prefix + 'left_inner_finger', prefix + 'right_inner_finger', '{ENV_REGEX_NS}/Table']
        + [prefix + b for b in GRIPPER_EXTRA_LINKS])
    if args.video:
        cfg.tiled_camera = TiledCameraCfg(
            prim_path='{ENV_REGEX_NS}/RecCam', update_period=0., height=240, width=320, data_types=['rgb'],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.)))

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=args.device))
    scene = InteractiveScene(cfg)
    size_rand = bool(meta['object'].get('size_randomization'))
    pert = sample_perturbations(n, args.perturb, args.seed, size_rand)
    if args.perturb == 'sweep_scale' and not size_rand:
        raise ValueError('nominal has no size randomization')
    from pxr import UsdGeom as _G
    for e in range(n):  # uniform object size scale, before physics starts (mass set explicitly below)
        prim = sim.stage.GetPrimAtPath(f'/World/envs/env_{e}/Object')
        xf = _G.Xformable(prim)
        op = next((o for o in xf.GetOrderedXformOps() if o.GetOpType() == _G.XformOp.TypeScale), None) or xf.AddScaleOp()
        op.Set(tuple([float(pert['size_scale'][e])] * 3))
    for e in range(n):  # known Robotiq mechanical neighbours (from meta, CAD-derived)
        base = f'/World/envs/env_{e}/{ROBOTIQ}'
        for a, b in meta['robot_filtered_pairs']:
            pa, pb = sim.stage.GetPrimAtPath(base + a), sim.stage.GetPrimAtPath(base + b)
            if not pa or not pb:
                raise ValueError('Missing known robot link')
            UsdPhysics.FilteredPairsAPI.Apply(pa).CreateFilteredPairsRel().AddTarget(pb.GetPath())
    sim.reset()

    robot, obj, contact = scene['robot'], scene['cube'], scene['finger_contact']
    dev = sim.device
    arm = SceneEntityCfg('robot', joint_names=['panda_joint.*'], body_names=['panda_hand'])
    arm.resolve(scene)
    hand_id = arm.body_ids[0]
    jac_id = hand_id - 1 if robot.is_fixed_base else hand_id
    grip_id = robot.find_joints('finger_joint')[0]
    ik = DifferentialIKController(DifferentialIKControllerCfg(command_type='pose', use_relative_mode=False, ik_method='dls',
                                                              ik_params={'lambda_val': 0.001}), num_envs=n, device=dev)
    tcp_off = torch.tensor([[0., 0., TCP_OFFSET_Z]], device=dev).repeat(n, 1)
    ident = torch.tensor([[1., 0., 0., 0.]], device=dev).repeat(n, 1)

    # ---- reset robot + perturbed object ----
    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone())
    robot.reset()
    origins = scene.env_origins
    pos = torch.tensor(init[:3], device=dev).repeat(n, 1) + origins
    pos[:, 0] += torch.tensor(pert['dx'], device=dev, dtype=torch.float32)
    pos[:, 1] += torch.tensor(pert['dy'], device=dev, dtype=torch.float32)
    yaw = torch.tensor(np.deg2rad(pert['yaw_deg']), device=dev, dtype=torch.float32)
    q_yaw = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    quat = quat_mul(q_yaw, torch.tensor(init[3:], device=dev, dtype=torch.float32).repeat(n, 1))
    obj.write_root_pose_to_sim(torch.cat([pos, quat], 1))
    obj.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev))
    all_ids = torch.arange(n, device='cpu')
    masses = obj.root_physx_view.get_masses()
    masses[:] = obj.data.default_mass.clone() * torch.tensor(pert['mass_scale'], dtype=masses.dtype)[:, None]
    obj.root_physx_view.set_masses(masses, all_ids)
    mats = obj.root_physx_view.get_material_properties()
    base_mat = mats.clone()
    fs = torch.tensor(pert['friction_scale'], dtype=mats.dtype)[:, None]
    mats[..., 0] = base_mat[..., 0] * fs
    mats[..., 1] = base_mat[..., 1] * fs
    obj.root_physx_view.set_material_properties(mats, all_ids)
    scene.write_data_to_sim()
    scene.update(dt)
    ik.reset()

    if args.video:
        cam = scene['tiled_camera']
        eye = torch.tensor([1.30, .75, .65], device=dev).repeat(n, 1) + origins
        look = torch.tensor([.53, .08, .10], device=dev).repeat(n, 1) + origins
        cam.set_world_poses_from_view(eye, look)
        import imageio.v2 as imageio
        sim.render()
        cam.update(dt)
        (args.output / 'camera_check.json').write_text(json.dumps(dict(
            cam_pos_minus_origin=(cam.data.pos_w - origins)[:16].cpu().tolist()), indent=1))
        writer = imageio.get_writer(args.output / 'grid16.mp4', fps=20, codec='libx264', macro_block_size=1)

    # Object geometry for "bottom" height (convex hull extrema == mesh extrema).
    import pxr.Usd
    st = pxr.Usd.Stage.Open(str(case_dir / meta['object']['usda']))
    from pxr import UsdGeom
    pts = np.array(UsdGeom.Mesh(st.GetPrimAtPath('/Object/Mesh')).GetPointsAttr().Get())
    hull = torch.tensor(trimesh.PointCloud(pts).convex_hull.vertices, device=dev, dtype=torch.float32)

    cmd = torch.tensor(nom['tcp_command_base'], device=dev)
    width = torch.tensor(nom['gripper_width_m'], device=dev)
    phase = nom['phase_id']
    names = meta['phases']
    T = len(phase)

    def obj_state():
        p = obj.data.root_pose_w
        lp = p[:, :3] - origins
        v = quat_apply(p[:, None, 3:].expand(-1, hull.shape[0], -1).reshape(-1, 4), hull.repeat(n, 1)).reshape(n, -1, 3)
        bottom = (v[..., 2] + p[:, None, 2]).min(1).values
        return lp, p[:, 3:], bottom

    # running metrics
    hold_bottom_min = torch.full((n,), 1e9, device=dev)
    hold_rel0 = None
    hold_drift = torch.zeros(n, device=dev)
    hold_two_finger = torch.zeros(n, device=dev)
    hold_steps = 0
    withdraw_finger_force_max = torch.zeros(n, device=dev)
    snap = {}
    trace = dict(step=[], phase=[], tcp_cmd=[], tcp_act=[], grip=[], obj=[], clamped=[], finger_force=[], finger_bodies=[])
    finger_ids = [robot.body_names.index(b) for b in ('left_inner_finger', 'right_inner_finger')]  # env 0, read-only audit
    ph_id = {k: i for i, k in enumerate(names)}
    carry_phases = set(meta.get('carry_phases', ['hold']))
    t0 = time.time()
    for k in range(T):
        # ---- nominal command (open loop, identical for all envs) ----
        tcp_cmd = cmd[k][None].repeat(n, 1)
        hand_cmd = torch.cat(combine_frame_transforms(tcp_cmd[:, :3], tcp_cmd[:, 3:], -tcp_off, ident), 1)
        hp_w = robot.data.body_pose_w[:, hand_id]
        hpos_b, hquat_b = subtract_frame_transforms(robot.data.root_pose_w[:, :3], robot.data.root_pose_w[:, 3:7],
                                                    hp_w[:, :3], hp_w[:, 3:7])
        ik.set_command(hand_cmd)
        jac = robot.root_physx_view.get_jacobians()[:, jac_id, :, arm.joint_ids]
        q = robot.data.joint_pos[:, arm.joint_ids]
        target = ik.compute(hpos_b, hquat_b, jac, q)
        lim = robot.data.soft_joint_pos_limits[:, arm.joint_ids]
        clamped_t = torch.clamp(target, lim[..., 0], lim[..., 1])
        robot.set_joint_position_target(clamped_t, joint_ids=arm.joint_ids)
        closed = 1.0 - torch.clamp(width[k], 0, GRIPPER_MAX_WIDTH_M) / GRIPPER_MAX_WIDTH_M
        robot.set_joint_position_target((closed * GRIPPER_CLOSED_JOINT_RAD).repeat(n, 1), joint_ids=grip_id)
        scene.write_data_to_sim()
        render = args.video and k % stride == 0
        sim.step(render=render)
        scene.update(dt)

        # ---- scoring (simulator state, never fed back) ----
        name = names[phase[k]]
        lp, lq, bottom = obj_state()
        f = contact.data.force_matrix_w[:, 0]  # (n, filters, 3)
        fn = torch.linalg.vector_norm(f, dim=-1)
        left_f, right_f = fn[:, LEFT_IDX].sum(1), fn[:, RIGHT_IDX].sum(1)
        if name in carry_phases:
            hp = robot.data.body_pose_w[:, hand_id]
            rel = quat_apply_inverse(hp[:, 3:], obj.data.root_pose_w[:, :3] - hp[:, :3])
            hold_rel0 = rel.clone() if hold_rel0 is None else hold_rel0
            hold_drift = torch.maximum(hold_drift, torch.linalg.vector_norm(rel - hold_rel0, dim=1))
            hold_bottom_min = torch.minimum(hold_bottom_min, bottom)
            hold_two_finger += ((left_f > 0.05) & (right_f > 0.05)).float()   # both finger assemblies, not the base
            hold_steps += 1
        if name in ('withdraw', 'observe_clear'):
            withdraw_finger_force_max = torch.maximum(withdraw_finger_force_max, fn[:, GRIPPER_IDX].max(1).values)
        if k % stride == 0:
            tcp_act = torch.cat(combine_frame_transforms(hpos_b, hquat_b, tcp_off, ident), 1)
            trace['step'].append(k); trace['phase'].append(int(phase[k]))
            trace['tcp_cmd'].append(tcp_cmd[0].cpu().numpy()); trace['tcp_act'].append(tcp_act[0].cpu().numpy())
            trace['grip'].append(float(robot.data.joint_pos[0, grip_id[0]])); trace['obj'].append(torch.cat([lp[0], lq[0]]).cpu().numpy())
            trace['clamped'].append(int((clamped_t[0] != target[0]).sum())); trace['finger_force'].append(fn[0].cpu().numpy())
            trace['finger_bodies'].append((robot.data.body_pose_w[0, finger_ids, :3] - origins[0]).cpu().numpy())
        last_of_phase = k == T - 1 or phase[k + 1] != phase[k]
        if last_of_phase:
            snap[name] = dict(pos=lp.clone(), quat=lq.clone(), bottom=bottom.clone(),
                              motor=robot.data.joint_pos[:, grip_id[0]].clone())
        if render:
            rgb = scene['tiled_camera'].data.output['rgb'][:16, ..., :3].cpu().numpy()
            m = int(math.ceil(math.sqrt(len(rgb))))
            grid = np.zeros((m * 240, m * 320, 3), np.uint8)
            for i, im in enumerate(rgb):
                grid[(i // m) * 240:(i // m + 1) * 240, (i % m) * 320:(i % m + 1) * 320] = im
            writer.append_data(grid)
        if k % 2000 == 0:
            print(f'step {k}/{T} {name} {time.time() - t0:.0f}s', flush=True)
    if args.video:
        writer.close()
    np.savez_compressed(args.output / 'trace_env0.npz', **{k: np.array(v) for k, v in trace.items()})

    # ---- success checks (thresholds from the case's predeclared acceptance) ----
    acc = meta['acceptance']
    goal_xy = torch.tensor(np.array(init[:2]) + np.array(meta['place_displacement_world_m'][:2]), device=dev, dtype=torch.float32)
    held_end, rel_end, wd_end = snap['hold'], snap['after_release'], snap['observe_clear']
    release_drop = held_end['bottom'] - rel_end['bottom']
    place_err = torch.linalg.vector_norm(rel_end['pos'][:, :2] - goal_xy, dim=1)
    wd_motion = torch.linalg.vector_norm(wd_end['pos'] - rel_end['pos'], dim=1)
    ax_rel = quat_apply(rel_end['quat'], torch.tensor([[0., 0., 1.]], device=dev).repeat(n, 1))
    ax_wd = quat_apply(wd_end['quat'], torch.tensor([[0., 0., 1.]], device=dev).repeat(n, 1))
    wd_axis_deg = torch.rad2deg(torch.arccos(torch.clamp((ax_rel * ax_wd).sum(1), -1, 1)))
    checks = dict(
        lift=hold_bottom_min > acc['hold_min_object_bottom_m'],
        hold=hold_drift < acc['hold_max_relative_drift_m'],
        release_drop=release_drop > acc['release_min_drop_m'],
        released_near_table=rel_end['bottom'].abs() < acc['after_release_max_bottom_m'],
        gripper_reopened=rel_end['motor'] < 0.1,
        placed_within_30mm=place_err < 0.03,
        withdraw_object_still=wd_motion < 0.005,
        withdraw_axis_still=wd_axis_deg < 5.0,
        withdraw_no_finger_contact=withdraw_finger_force_max < 0.05,
    )
    if meta.get('two_finger_check'):
        checks['carry_two_finger_95'] = hold_two_finger / max(hold_steps, 1) >= 0.95
    success = torch.stack(list(checks.values())).all(0)
    per_env = []
    for e in range(n):
        row = {k: float(v[e]) for k, v in pert.items()}
        row.update({f'check_{k}': bool(v[e]) for k, v in checks.items()})
        row.update(success=bool(success[e]), hold_min_bottom_m=float(hold_bottom_min[e]), hold_drift_m=float(hold_drift[e]),
                   hold_two_finger_frac=float(hold_two_finger[e] / max(hold_steps, 1)), place_xy_error_m=float(place_err[e]),
                   release_drop_m=float(release_drop[e]), withdraw_motion_m=float(wd_motion[e]),
                   withdraw_finger_force_max_N=float(withdraw_finger_force_max[e]))
        per_env.append(row)
    summary = dict(case=args.case, perturb=args.perturb, seed=args.seed, num_envs=n, ranges=RANGES,
                   sweep_levels=SWEEPS.get(args.perturb), success_rate=float(success.float().mean()),
                   check_rates={k: float(v.float().mean()) for k, v in checks.items()},
                   goal='absolute nominal place location = planned rest XY + RGB displacement (fixed world target)',
                   control='open-loop nominal, no object feedback, no residual', wall_time_s=time.time() - t0,
                   source_single_env_result=meta.get('source_result'), nominal_sha_source=meta.get('source_report_sha256'),
                   nominal_source=meta.get('nominal_source'))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    (args.output / 'per_env.json').write_text(json.dumps(per_env, indent=1))
    print(json.dumps({k: summary[k] for k in ('success_rate', 'check_rates', 'wall_time_s')}, indent=1))


if __name__ == '__main__':
    import os
    code = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    # Kit shutdown hangs after camera rendering; outputs are already flushed.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
