"""M2: train / profile a residual PPO policy on a GT nominal.

usage (isaaclab env):
  python -m rl.m2.train --case can_soup --num_envs 64 --profile --headless
  python -m rl.m2.train --case can_soup --num_envs 256 --iterations 400 --run_name can_v1 --headless
"""
import argparse
import json
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--case', required=True)
parser.add_argument('--num_envs', type=int, default=256)
parser.add_argument('--nominal_root', type=Path, default=Path('artifacts/m1_b0/nominal_gt'))
parser.add_argument('--iterations', type=int, default=400)
parser.add_argument('--steps_per_env', type=int, default=64)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--run_name', default=None)
parser.add_argument('--resume', default=None)
parser.add_argument('--profile', action='store_true', help='time zero-residual stepping, no training')
parser.add_argument('--profile_steps', type=int, default=40)
parser.add_argument('--lr', type=float, default=3e-4)
parser.add_argument('--gamma', type=float, default=0.99)
parser.add_argument('--lam', type=float, default=0.95)
parser.add_argument('--reward_scale', type=float, default=1.0)
parser.add_argument('--schedule', default='adaptive', choices=['adaptive', 'fixed'])
parser.add_argument('--noise_std', type=float, default=0.2)
parser.add_argument('--save_interval', type=int, default=25)
parser.add_argument('--retarget', default=None, choices=[None, 'full', 'bounded'], help='rev.4: residual on top of the B1 rigid re-target base')
parser.add_argument('--dense_mode', default='abs', choices=['abs', 'delta'], help='rev.3: delta = potential-based shaping of dense terms')
parser.add_argument('--reward_terms', default=None, help='comma list to keep (diagnostics), default all')
parser.add_argument('--zero_episode', action='store_true', help='one full episode with zero residual: must reproduce B0')
args, remaining = parser.parse_known_args()
sys.argv = [sys.argv[0], *remaining]
from franka_robotiq_env import isaac_ros2_control as control  # noqa: E402

app = control.simulation_app
device = control.args_cli.device

import torch  # noqa: E402

from rl.m2.residual_env import ResidualEnv  # noqa: E402

TRAIN_CFG = dict(
    num_steps_per_env=args.steps_per_env, save_interval=args.save_interval, empirical_normalization=True, seed=args.seed,
    obs_groups=dict(policy=['policy'], critic=['critic']),
    policy=dict(class_name='ActorCritic', init_noise_std=args.noise_std, actor_hidden_dims=[256, 256, 128],
                critic_hidden_dims=[256, 256, 128], activation='elu'),
    algorithm=dict(class_name='PPO', value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.003,
                   num_learning_epochs=5, num_mini_batches=4, learning_rate=args.lr, schedule=args.schedule, gamma=args.gamma,
                   lam=args.lam, desired_kl=0.01, max_grad_norm=1.0),
    logger='tensorboard', experiment_name='m2', run_name=args.run_name or args.case,
)


def main():
    torch.manual_seed(args.seed)
    env = ResidualEnv(args.nominal_root / args.case, args.num_envs, device, seed=args.seed, perturb='random',
                      reward_terms=args.reward_terms.split(',') if args.reward_terms else None, reward_scale=args.reward_scale, dense_mode=args.dense_mode, retarget=args.retarget)
    print(f'env ready: T={env.T} physics steps, {env.max_episode_length} policy steps, obs policy/critic='
          f'{env.get_observations()["policy"].shape[1]}/{env.get_observations()["critic"].shape[1]}', flush=True)
    if args.profile:
        t0 = time.time()
        z = torch.zeros(env.num_envs, env.num_actions, device=device)
        for i in range(args.profile_steps):
            obs, rew, done, extras = env.step(z)
        dt = time.time() - t0
        print(json.dumps(dict(num_envs=env.num_envs, policy_steps=args.profile_steps, wall_s=dt,
                              policy_steps_per_s=args.profile_steps / dt,
                              env_steps_per_s=args.profile_steps * env.num_envs / dt,
                              est_iteration_s=dt / args.profile_steps * args.steps_per_env,
                              mean_rew=float(rew.mean()))), flush=True)
        return
    if args.zero_episode:
        t0 = time.time()
        z = torch.zeros(env.num_envs, env.num_actions, device=device)
        tot = torch.zeros(env.num_envs, device=device)
        for i in range(env.max_episode_length):
            obs, rew, done, extras = env.step(z)
            tot += rew
            if i == env.max_episode_length - 1:
                print('final log', {k: float(v) for k, v in extras['log'].items()})
        print(json.dumps(dict(num_envs=env.num_envs, wall_s=time.time() - t0, success=env.episode_stats,
                              return_mean=float(tot.mean()), return_min=float(tot.min()), return_max=float(tot.max()))), flush=True)
        return
    from rsl_rl.runners import OnPolicyRunner
    log_dir = Path('artifacts/m2/runs') / TRAIN_CFG['run_name']
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / 'train_cfg.json').write_text(json.dumps(dict(TRAIN_CFG, env=env.cfg, num_envs=args.num_envs,
                                                            iterations=args.iterations, retarget=args.retarget, nominal_root=str(args.nominal_root)), indent=1))
    runner = OnPolicyRunner(env, TRAIN_CFG, log_dir=str(log_dir), device=device)
    # zero-init the action mean so the initial policy is exactly the nominal (residual = 0)
    actor = runner.alg.policy.actor
    last = [m for m in actor.modules() if isinstance(m, torch.nn.Linear)][-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    if args.resume:
        runner.load(args.resume)
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    runner.save(str(log_dir / 'model_final.pt'))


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
