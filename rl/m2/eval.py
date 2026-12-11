"""M2: evaluate a residual policy (or zero residual) under the B0 perturbation protocol.

Outputs per_env.json / summary.json in the rl/m1/b0_eval format so rl/m1/b0_report.py can plot them.

usage (isaaclab env):
  python -m rl.m2.eval --case can_soup --checkpoint artifacts/m2/runs/can_soup_v1/model_final.pt \
      --perturb random --seed 0 --num_envs 64 --output artifacts/m2/eval/can_soup_random_s0 --headless [--video]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--case', required=True)
parser.add_argument('--checkpoint', default=None, help='omit for zero residual (B0 through the same code path)')
parser.add_argument('--num_envs', type=int, default=64)
parser.add_argument('--perturb', default='random')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--nominal_root', type=Path, default=Path('artifacts/m1_b0/nominal_gt'))
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--video', action='store_true')
parser.add_argument('--no_obs_noise', action='store_true')
parser.add_argument('--post_mask', action='store_true', help='residual zero from release on')
parser.add_argument('--contact_obs', action='store_true', help='policy trained with contact_obs')
parser.add_argument('--shape_obs', action='store_true', help='policy trained with the planning-mesh shape code')
parser.add_argument('--geom_obs', action='store_true', help='policy trained with the object bounding-box observation')
parser.add_argument('--dump_actions', action='store_true', help='save per-step tanh actions, phase and gripper width to actions.npz (mechanism analysis)')
parser.add_argument('--sac_checkpoint', default=None, help='skrl SAC checkpoint (rl.m2.train_sac) instead of --checkpoint')
parser.add_argument('--scratch_from', default='descend', choices=['descend', 'close'], help='phase at which the from-scratch policy takes over the command')
parser.add_argument('--scratch', action='store_true', help='policy trained with train_ppo --scratch (from-scratch baseline)')
parser.add_argument('--dump_traj', action='store_true', help='save per-step reference and executed object pose to traj.npz (WP5 comparison figure/video)')
parser.add_argument('--feas', action='store_true', help='requirement doc WP4 feasibility statistics (joint-limit clamps, joint speed, TCP tracking error per phase)')
parser.add_argument('--retarget', default=None, choices=[None, 'full', 'bounded', 'se2', 'se2r'], help='B1 baseline instead of a policy')
args, remaining = parser.parse_known_args()
if args.video and '--enable_cameras' not in remaining:
    remaining.append('--enable_cameras')
sys.argv = [sys.argv[0], *remaining]
from franka_robotiq_env import isaac_ros2_control as control  # noqa: E402

app = control.simulation_app
device = control.args_cli.device

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.m1.b0_eval_lib import RANGES, SWEEPS, sample_perturbations  # noqa: E402
from rl.m2.residual_env import DECIMATION, RES_POS_M, RES_ROT_RAD, RES_WIDTH_M, ResidualEnv  # noqa: E402


def main():
    if args.output.exists():
        raise ValueError('Refusing to overwrite a run directory')
    args.output.mkdir(parents=True)
    meta = json.loads((args.nominal_root / args.case / 'meta.json').read_text())
    size_rand = bool(meta['object'].get('size_randomization'))
    pert = sample_perturbations(args.num_envs, args.perturb, args.seed, size_rand)   # same seed/protocol as b0_eval
    env = ResidualEnv(args.nominal_root / args.case, args.num_envs, device, seed=args.seed, perturb=args.perturb,
                      video=args.video, residual=(args.checkpoint or args.sac_checkpoint) is not None, obs_noise=not args.no_obs_noise,
                      fixed_pert=pert, early_term=False, retarget=args.retarget, stagger=False, geom_obs=args.geom_obs, shape_obs=args.shape_obs, contact_obs=args.contact_obs, post_mask=args.post_mask, scratch=(args.scratch_from if args.scratch else False), feas=args.feas)
    if env.num_cases > 1:
        raise ValueError('eval scores one case per run (final checks are read at the last step); pass a single --case')
    policy = None
    if args.sac_checkpoint:
        from rl.m2.sac_common import load_sac_policy
        policy = load_sac_policy(args.sac_checkpoint, env, device)
    elif args.checkpoint:
        from rsl_rl.runners import OnPolicyRunner
        cfg = json.loads((Path(args.checkpoint).parent / 'train_cfg.json').read_text())
        runner = OnPolicyRunner(env, cfg, log_dir=None, device=device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=device)
    writer = None
    if args.video:
        import imageio.v2 as imageio
        env.sim.render()
        env.scene['tiled_camera'].update(env.dt)
        writer = imageio.get_writer(args.output / 'grid16.mp4', fps=20, codec='libx264', macro_block_size=1)
    obs = env.get_observations()
    n = env.num_envs
    act_abs = torch.zeros(n, env.num_actions, device=device)
    act_sq = torch.zeros(n, env.num_actions, device=device)
    tot = torch.zeros(n, device=device)
    goal_off_log = env.goal_off.clone()
    t0 = time.time()
    dump = dict(act=[], phase=[], width_cmd=[], k=[]) if args.dump_actions else None
    traj = dict(ref_p=[], ref_q=[], obj_p=[], obj_q=[], pos_err=[], rot_err=[], phase=[]) if args.dump_traj else None
    for i in range(env.max_episode_length):
        with torch.inference_mode():
            a = policy(obs) if policy is not None else torch.zeros(n, env.num_actions, device=device)
        obs, rew, done, extras = env.step(a)
        tot += rew
        at = torch.tanh(a.clamp(-5, 5))
        if dump is not None:
            kk = torch.minimum((env.k - 1).clamp(min=0), env.Tn - 1)
            dump['act'].append(at.cpu().numpy()); dump['k'].append(kk.cpu().numpy())
            dump['phase'].append(env.phase[env.case_of_env, kk].cpu().numpy()); dump['width_cmd'].append(env.width[env.case_of_env, kk].cpu().numpy())
        if traj is not None:
            kk = torch.minimum((env.k - 1).clamp(min=0), env.Tn - 1)
            for key_, v_ in zip(('ref_p', 'ref_q', 'obj_p', 'obj_q', 'pos_err', 'rot_err'), env.dbg_track):
                traj[key_].append(v_.cpu().numpy())
            traj['phase'].append(env.phase[env.case_of_env, kk].cpu().numpy())
        act_abs += at.abs()
        act_sq += at * at
        if writer is not None:
            env.sim.render()
            cam = env.scene['tiled_camera']
            cam.update(env.dt)
            rgb = cam.data.output['rgb'][:16, ..., :3].cpu().numpy()
            m = int(math.ceil(math.sqrt(len(rgb))))
            grid = np.zeros((m * 240, m * 320, 3), np.uint8)
            for j, im in enumerate(rgb):
                grid[(j // m) * 240:(j // m + 1) * 240, (j % m) * 320:(j % m + 1) * 320] = im
            writer.append_data(grid)
        if i == env.max_episode_length - 1:
            checks = env.last_checks
            metrics = dict(env.last_metrics, **env.last_track)
        if (i + 1) % 100 == 0:
            print(f'step {i + 1}/{env.max_episode_length} {time.time() - t0:.0f}s', flush=True)
    if writer is not None:
        writer.close()
    success = torch.stack(list(checks.values())).all(0)
    per_env = []
    steps = env.max_episode_length
    for e in range(n):
        row = {k: float(v[e]) for k, v in pert.items()}
        row['case'] = env.case_ids[int(env.case_of_env[e])]
        if getattr(env, 'goal_rand', 0) > 0:
            row['goal_dx'], row['goal_dy'] = float(goal_off_log[e, 0]), float(goal_off_log[e, 1])
        row['size_xyz'] = [float(x) for x in env.size_scale3[e].tolist()]
        row.update({f'check_{k}': bool(v[e]) for k, v in checks.items()})
        row.update(success=bool(success[e]), **{k: float(v[e]) for k, v in metrics.items()},
                   return_=float(tot[e]),
                   residual_mean_abs=(act_abs[e] / steps).cpu().tolist(), residual_rms=(act_sq[e] / steps).sqrt().cpu().tolist())
        per_env.append(row)
    summary = dict(case=args.case, perturb=args.perturb, seed=args.seed, num_envs=n, ranges=RANGES,
                   sweep_levels=SWEEPS.get(args.perturb), success_rate=float(success.float().mean()),
                   check_rates={k: float(v.float().mean()) for k, v in checks.items()},
                                      goal='absolute nominal place location (fixed world target)',
                   control=('residual policy ' + (args.checkpoint or args.sac_checkpoint)) if (args.checkpoint or args.sac_checkpoint) else (f'B1 retarget {args.retarget}' if args.retarget else 'zero residual (B0 path)'),
                   residual_bounds=dict(pos_m=RES_POS_M, rot_rad=RES_ROT_RAD, width_m=RES_WIDTH_M), decimation=DECIMATION,
                   obs_noise=not args.no_obs_noise, wall_time_s=time.time() - t0, nominal_source=meta.get('nominal_source'),
                   residual_mean_abs=(act_abs.mean(0) / steps).cpu().tolist(),
                   track={k: float(torch.nanmean(v)) for k, v in env.last_track.items()},
                   track_success_only={k: (float(torch.nanmean(v[success])) if success.any() else None) for k, v in env.last_track.items()})
    if args.feas:
        fz = env.last_feas
        summary['feasibility'] = dict(phases=env.names, clamp_frac_mean=fz['clamp_frac'].mean(0).tolist(), tcp_err_max_m=fz['tcp_err_max_m'].max(0).tolist(),
                                      joint_speed_ratio_max=float(fz['joint_speed_ratio_max'].max()))
        np.savez_compressed(args.output / 'feasibility.npz', phases=np.array(env.names), clamp_trace=np.array(env.fz_trace, np.float32),
                            contact_trace=np.array(env.fz_ctrace, np.float32), contact_bodies=np.array(env.contact.cfg.filter_prim_paths_expr), **fz)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    (args.output / 'per_env.json').write_text(json.dumps(per_env, indent=1))
    if traj is not None:
        np.savez_compressed(args.output / 'traj.npz', phases=np.array(env.names), success=success.cpu().numpy(), **{k: np.stack(v) for k, v in traj.items()})
    if dump is not None:
        np.savez_compressed(args.output / 'actions.npz', phases=np.array(env.names), **{k: np.stack(v) for k, v in dump.items()})
    print(json.dumps({k: summary[k] for k in ('success_rate', 'check_rates', 'residual_mean_abs', 'wall_time_s')}, indent=1))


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
