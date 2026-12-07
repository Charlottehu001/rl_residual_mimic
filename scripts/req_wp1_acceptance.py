"""Requirement doc WP1 acceptance, measured in the scene/physics the experiments use (same settings as rl/m2/residual_env.py):
  A  TCP tracking of static targets: error < 2 mm / 1 deg
  B  grasp a 5 cm cube and lift it 10 cm without dropping it

Scene: franka_robotiq_env.isaac_ros2_control.FrankaRobotiqSceneCfg (Franka + Robotiq 2F-85, 5 cm / 0.10 kg cube), 400 Hz physics,
gripper drive / solver / filtered link pairs read from an experiment nominal's meta.json, differential IK (DLS, lambda 0.001).

usage (isaaclab env):  python scripts/req_wp1_acceptance.py --output artifacts/req_wp1/v1 --headless --enable_cameras
"""
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--meta', type=Path, default=Path('artifacts/m3_rgb/nominal_rgb_v14/can_soup__fh/meta.json'))
parser.add_argument('--num_envs', type=int, default=16)
args, remaining = parser.parse_known_args()
sys.argv = [sys.argv[0], *remaining]
from franka_robotiq_env import isaac_ros2_control as control  # noqa: E402

app = control.simulation_app
device = control.args_cli.device

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxr import UsdPhysics  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402
from isaaclab.utils.math import (combine_frame_transforms, quat_error_magnitude, quat_from_euler_xyz, quat_mul,  # noqa: E402
                                 subtract_frame_transforms)

from rl.m1.b0_eval_lib import ROBOTIQ, TCP_OFFSET_Z  # noqa: E402

W_MAX, CLOSED_RAD = control.GRIPPER_MAX_WIDTH_M, control.GRIPPER_CLOSED_JOINT_RAD


def main():
    args.output.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.meta.read_text())
    n, dt = args.num_envs, meta['physics_dt']
    cfg = control.FrankaRobotiqSceneCfg(num_envs=n, env_spacing=2.0, replicate_physics=False)
    g = cfg.robot.actuators['gripper_drive']
    g.stiffness, g.damping, g.effort_limit_sim = meta['gripper']['stiffness'], meta['gripper']['damping'], meta['gripper']['effort_limit']
    cfg.robot.spawn.articulation_props.solver_position_iteration_count = meta['solver_iterations']
    cfg.robot.spawn.articulation_props.solver_velocity_iteration_count = 4
    cfg.ground.init_state.pos = (0, 0, -.12)
    cfg.cube.spawn.rigid_props.solver_position_iteration_count = meta['solver_iterations']
    cfg.tiled_camera = TiledCameraCfg(prim_path='{ENV_REGEX_NS}/RecCam', update_period=0., height=480, width=640, data_types=['rgb'],
                                      spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.)))
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=device))
    scene = InteractiveScene(cfg)
    for e in range(n):
        base = f'/World/envs/env_{e}/{ROBOTIQ}'
        for a, b in meta['robot_filtered_pairs']:
            pa, pb = sim.stage.GetPrimAtPath(base + a), sim.stage.GetPrimAtPath(base + b)
            UsdPhysics.FilteredPairsAPI.Apply(pa).CreateFilteredPairsRel().AddTarget(pb.GetPath())
    sim.reset()
    robot, cube, cam = scene['robot'], scene['cube'], scene['tiled_camera']
    org = scene.env_origins
    look = torch.tensor([.55, 0., .08], device=device).repeat(n, 1) + org
    cam.set_world_poses_from_view(look + torch.tensor([.42, .38, .28], device=device), look)
    arm = SceneEntityCfg('robot', joint_names=['panda_joint.*'], body_names=['panda_hand'])
    arm.resolve(scene)
    arm_ids, hand_id = arm.joint_ids, arm.body_ids[0]
    jac_id = hand_id - 1 if robot.is_fixed_base else hand_id
    grip_id = robot.find_joints('finger_joint')[0]
    ik = DifferentialIKController(DifferentialIKControllerCfg(command_type='pose', use_relative_mode=False, ik_method='dls',
                                                              ik_params={'lambda_val': 0.001}), num_envs=n, device=device)
    tcp_off = torch.tensor([[0., 0., TCP_OFFSET_Z]], device=device).repeat(n, 1)
    ident = torch.tensor([[1., 0., 0., 0.]], device=device).repeat(n, 1)

    def tcp_actual():
        hp = robot.data.body_pose_w[:, hand_id]
        hpos, hquat = subtract_frame_transforms(robot.data.root_pose_w[:, :3], robot.data.root_pose_w[:, 3:7], hp[:, :3], hp[:, 3:7])
        tp, tq = combine_frame_transforms(hpos, hquat, tcp_off, ident)
        return hpos, hquat, tp, tq

    def step(tcp_cmd, width):
        hand_cmd = torch.cat(combine_frame_transforms(tcp_cmd[:, :3], tcp_cmd[:, 3:], -tcp_off, ident), 1)
        hpos, hquat, _, _ = tcp_actual()
        ik.set_command(hand_cmd)
        jac = robot.root_physx_view.get_jacobians()[:, jac_id, :, arm_ids]
        target = ik.compute(hpos, hquat, jac, robot.data.joint_pos[:, arm_ids])
        lim = robot.data.soft_joint_pos_limits[:, arm_ids]
        robot.set_joint_position_target(torch.clamp(target, lim[..., 0], lim[..., 1]), joint_ids=arm_ids)
        closed = 1.0 - width / W_MAX
        robot.set_joint_position_target((closed * CLOSED_RAD)[:, None], joint_ids=grip_id)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)

    def reset_robot():
        jp = robot.data.default_joint_pos.clone()
        robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
        robot.set_joint_position_target(jp)
        ik.reset()
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)

    def frame():
        sim.render()
        cam.update(dt)
        return cam.data.output['rgb'][0, ..., :3].cpu().numpy()

    def move(p0, q0, p1, q1, w0, w1, seconds, on_step=None):
        # linear position interpolation, orientation switched at the start (the differential IK converges on it), width linear
        T = int(round(seconds / dt))
        for i in range(T):
            s = (i + 1) / T
            step(torch.cat([p0 + (p1 - p0) * s, q1], 1), w0 + (w1 - w0) * s)
            if on_step is not None:
                on_step(i)

    # ---------------------------------------------------------------- A: static targets
    reset_robot()
    rng = np.random.default_rng(0)
    down = torch.tensor([[0., 1., 0., 0.]], device=device).repeat(n, 1)   # TCP z pointing down
    open_w = torch.full((n,), W_MAX, device=device)
    rows = []
    _, _, p_prev, q_prev = tcp_actual()
    for rnd in range(3):
        pos = torch.tensor(np.stack([rng.uniform(.35, .65, n), rng.uniform(-.20, .20, n), rng.uniform(.10, .40, n)], 1),
                           device=device, dtype=torch.float32)
        eul = torch.tensor(np.stack([rng.uniform(-.35, .35, n), rng.uniform(-.35, .35, n), rng.uniform(-1.2, 1.2, n)], 1),
                           device=device, dtype=torch.float32)        # tilt up to 20 deg about x/y, yaw up to 69 deg
        quat = quat_mul(quat_from_euler_xyz(eul[:, 0], eul[:, 1], eul[:, 2]), down)
        move(p_prev, q_prev, pos, quat, open_w, open_w, 3.0)
        acc_p, acc_r, m = torch.zeros(n, device=device), torch.zeros(n, device=device), 0
        for i in range(int(3.0 / dt)):               # hold the static target 3 s; statistics over the last 1 s
            step(torch.cat([pos, quat], 1), open_w)
            if i >= int(2.0 / dt):
                _, _, tp, tq = tcp_actual()
                acc_p += torch.linalg.vector_norm(tp - pos, dim=1)
                acc_r += quat_error_magnitude(tq, quat)
                m += 1
        _, _, tp, tq = tcp_actual()
        for e in range(n):
            rows.append(dict(round=rnd, env=e, target_pos=pos[e].tolist(), target_euler=eul[e].tolist(),
                             pos_err_mm=1000 * float(acc_p[e] / m), rot_err_deg=57.2958 * float(acc_r[e] / m),
                             pos_err_final_mm=1000 * float(torch.linalg.vector_norm(tp[e] - pos[e])),
                             rot_err_final_deg=57.2958 * float(quat_error_magnitude(tq[e:e + 1], quat[e:e + 1]))))
        p_prev, q_prev = pos, quat
    pe, re = np.array([r['pos_err_mm'] for r in rows]), np.array([r['rot_err_deg'] for r in rows])
    static = dict(targets=len(rows), pos_err_mm=dict(median=float(np.median(pe)), max=float(pe.max())),
                  rot_err_deg=dict(median=float(np.median(re)), max=float(re.max())),
                  within_2mm_1deg=int(((pe < 2) & (re < 1)).sum()), criterion='mean error over the last 1 s of a 3 s hold < 2 mm and < 1 deg')
    print('STATIC', json.dumps(static), flush=True)

    # ---------------------------------------------------------------- B: 5 cm cube, lift 10 cm
    reset_robot()
    cpos = torch.tensor([.55, 0., .025], device=device).repeat(n, 1) + org
    cube.write_root_pose_to_sim(torch.cat([cpos, ident], 1))
    cube.write_root_velocity_to_sim(torch.zeros(n, 6, device=device))
    # commanded TCP height at the grasp differs per env (the TCP frame is a nominal point 0.165 m along panda_hand +Z, not a
    # calibrated pad centre): sweep it so the result does not depend on one hand-picked height
    z_grasp = torch.linspace(0.005, 0.050, n, device=device)
    xy = torch.tensor([.55, 0.], device=device).repeat(n, 1)
    above = torch.cat([xy, (z_grasp + .15)[:, None]], 1)
    at = torch.cat([xy, z_grasp[:, None]], 1)
    up = torch.cat([xy, (z_grasp + .10)[:, None]], 1)
    shut = torch.zeros(n, device=device)
    writer = imageio.get_writer(args.output / 'cube_env0.mp4', fps=20, codec='libx264', macro_block_size=1)
    rec = lambda i: writer.append_data(frame()) if i % 20 == 0 else None  # noqa: E731
    _, _, p0, q0 = tcp_actual()
    stills = {}
    move(p0, q0, above, down, open_w, open_w, 3.0, rec); stills['1_above'] = frame()
    move(above, down, at, down, open_w, open_w, 3.0, rec)
    for i in range(int(1.0 / dt)):
        step(torch.cat([at, down], 1), open_w); rec(i)
    stills['2_descended'] = frame()
    z_table = cube.data.root_pose_w[:, 2].clone()
    move(at, down, at, down, open_w, shut, 1.5, rec)
    for i in range(int(1.0 / dt)):
        step(torch.cat([at, down], 1), shut); rec(i)
    stills['3_closed'] = frame()
    move(at, down, up, down, shut, shut, 3.0, rec); stills['4_lifted'] = frame()
    z_hold_min = torch.full((n,), 1e9, device=device)
    z_hold0 = cube.data.root_pose_w[:, 2].clone()
    for i in range(int(5.0 / dt)):                    # hold 5 s
        step(torch.cat([up, down], 1), shut); rec(i)
        z_hold_min = torch.minimum(z_hold_min, cube.data.root_pose_w[:, 2])
    stills['5_after_5s_hold'] = frame()
    writer.close()
    for k, im in stills.items():
        imageio.imwrite(args.output / f'cube_{k}.png', im)
    z_end = cube.data.root_pose_w[:, 2]
    lift_end = z_end - z_table
    ok = ((z_hold_min - z_table) > 0.095) & ((z_hold0 - z_end).abs() < 0.005)
    width_end = W_MAX * (1 - robot.data.joint_pos[:, grip_id[0]] / CLOSED_RAD)
    cube_rows = [dict(env=e, tcp_z_cmd_m=float(z_grasp[e]), lift_at_end_m=float(lift_end[e]), min_lift_during_hold_m=float(z_hold_min[e] - z_table[e]),
                      slip_during_hold_mm=1000 * float((z_hold0[e] - z_end[e]).abs()), gripper_width_end_mm=1000 * float(width_end[e]), ok=bool(ok[e]))
                 for e in range(n)]
    cube_sum = dict(envs=n, success=int(ok.sum()), tcp_z_ok_range_m=[float(z_grasp[ok].min()), float(z_grasp[ok].max())] if ok.any() else None,
                    criterion='cube stays >= 95 mm above its resting height during a 5 s hold after a 100 mm commanded lift, slip < 5 mm',
                    cube=dict(size_m=0.05, mass_kg=0.10, static_friction=0.9, dynamic_friction=0.7))
    print('CUBE', json.dumps(cube_sum), flush=True)
    (args.output / 'summary.json').write_text(json.dumps(dict(
        scene='FrankaRobotiqSceneCfg + experiment physics', physics_dt=dt, gripper=meta['gripper'], solver_iterations=meta['solver_iterations'],
        tcp_offset_z=TCP_OFFSET_Z, static=static, cube=cube_sum), indent=1))
    (args.output / 'static_targets.json').write_text(json.dumps(rows, indent=1))
    (args.output / 'cube_envs.json').write_text(json.dumps(cube_rows, indent=1))
    print('WP1_DONE', flush=True)


if __name__ == '__main__':
    import os
    code = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
