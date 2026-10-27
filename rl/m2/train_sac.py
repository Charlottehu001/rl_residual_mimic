"""M2 off-policy fallback: residual SAC (skrl 2.1) on ResidualEnv, same reward/base options as rl.m2.train.

usage (isaaclab env):
  python -m rl.m2.train_sac --case can_soup --nominal_root artifacts/m1_b0/nominal_gt_v14 --retarget full \
      --reward_terms wd_contact,action,fell --num_envs 256 --timesteps 6000 --run_name can_soup_sac1 --headless
Checkpoints: artifacts/m2/runs/<run_name>/checkpoints/agent_<t>.pt (skrl format; eval with rl.m2.eval --sac_checkpoint).
"""
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--case', required=True)
parser.add_argument('--num_envs', type=int, default=256)
parser.add_argument('--nominal_root', type=Path, default=Path('artifacts/m1_b0/nominal_gt'))
parser.add_argument('--timesteps', type=int, default=6000, help='trainer timesteps (each = one step of every env)')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--run_name', default=None)
parser.add_argument('--retarget', default=None, choices=[None, 'full', 'bounded', 'se2', 'se2r'])
parser.add_argument('--reward_terms', default=None)
parser.add_argument('--reward_scale', type=float, default=1.0)
parser.add_argument('--dense_mode', default='delta', choices=['abs', 'delta'])
parser.add_argument('--gamma', type=float, default=0.95)
parser.add_argument('--lr', type=float, default=3e-4, help='critic learning rate')
parser.add_argument('--actor_lr', type=float, default=3e-5, help='actor learning rate (SAC-2c: Q diverged when the actor outran the critic)')
parser.add_argument('--batch_size', type=int, default=4096)
parser.add_argument('--gradient_steps', type=int, default=16)
parser.add_argument('--memory_size', type=int, default=1500, help='per env')
parser.add_argument('--learning_starts', type=int, default=20)
parser.add_argument('--alpha', type=float, default=0.0, help='fixed entropy coefficient (learn_entropy off); SAC-2 showed std climbing to the cap with 0.01')
parser.add_argument('--init_std', type=float, default=0.1)
parser.add_argument('--max_std', type=float, default=0.15)
parser.add_argument('--min_std', type=float, default=0.05)
parser.add_argument('--checkpoint_interval', type=int, default=500)
parser.add_argument('--shape_aug', default=None, help='lo,hi: per-axis object scale augmentation (training only), e.g. 0.85,1.2')
parser.add_argument('--post_mask', action='store_true', help='residual zero from release on (scripted release/withdraw)')
parser.add_argument('--contact_obs', action='store_true', help='coarse per-finger contact force in the actor obs (M5e)')
parser.add_argument('--shape_obs', action='store_true', help='pose-free shape code of the planning mesh (M5)')
parser.add_argument('--geom_obs', action='store_true', help='object bounding-box observation (planning + noisy true extents)')
parser.add_argument('--bc_alpha', type=float, default=2.5, help='TD3+BC actor loss (SACBC) when > 0: -alpha*Q/mean|Q| + ||mu||^2; 0 = plain skrl SAC')
args, remaining = parser.parse_known_args()
sys.argv = [sys.argv[0], *remaining]
from franka_robotiq_env import isaac_ros2_control as control  # noqa: E402

app = control.simulation_app
device = control.args_cli.device

import torch  # noqa: E402
from skrl.agents.torch.sac import SAC, SAC_CFG  # noqa: E402
from skrl.agents.torch.base import ExperimentCfg  # noqa: E402
from skrl.memories.torch import RandomMemory  # noqa: E402
from skrl.resources.preprocessors.torch import RunningStandardScaler  # noqa: E402
from skrl.trainers.torch import SequentialTrainer, SequentialTrainerCfg  # noqa: E402
from skrl.utils import set_seed  # noqa: E402

from rl.m2.residual_env import ResidualEnv  # noqa: E402
from rl.m2.sac_common import SACBC, Critic, Policy, ResidualSkrlWrapper  # noqa: E402


def main():
    set_seed(args.seed)
    run = args.run_name or f"{args.case.replace(',', '+')}_sac"
    cases = [args.nominal_root / c for c in args.case.split(',')]   # several cases: env i runs case i % C
    env = ResidualEnv(cases if len(cases) > 1 else cases[0], args.num_envs, device, seed=args.seed, perturb='random',
                      reward_terms=args.reward_terms.split(',') if args.reward_terms else None, reward_scale=args.reward_scale,
                      dense_mode=args.dense_mode, retarget=args.retarget,
                      shape_aug=tuple(float(x) for x in args.shape_aug.split(',')) if args.shape_aug else None, geom_obs=args.geom_obs, shape_obs=args.shape_obs, contact_obs=args.contact_obs, post_mask=args.post_mask)
    wenv = ResidualSkrlWrapper(env)
    print(f'env ready: cases={env.case_ids} envs/case={[int((env.case_of_env == c).sum()) for c in range(env.num_cases)]}', flush=True)
    print(f'env ready: T={env.T}, {env.max_episode_length} policy steps, obs {wenv.observation_space.shape} state {wenv.state_space.shape}', flush=True)
    log_dir = Path('artifacts/m2/runs') / run
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / 'train_cfg.json').write_text(json.dumps(dict(algo='SAC(skrl)', env=env.cfg,
                                                            args={k: str(v) for k, v in vars(args).items()}), indent=1))
    models = dict(policy=Policy(wenv.observation_space, wenv.action_space, device, args.init_std, args.max_std, args.min_std))
    for k in ('critic_1', 'critic_2', 'target_critic_1', 'target_critic_2'):
        models[k] = Critic(wenv.observation_space, wenv.state_space, wenv.action_space, device)
    memory = RandomMemory(memory_size=args.memory_size, num_envs=env.num_envs, device=device)
    cfg = SAC_CFG(gradient_steps=args.gradient_steps, batch_size=args.batch_size, discount_factor=args.gamma, polyak=0.005,
                  learning_rate=(args.actor_lr, args.lr, args.lr), random_timesteps=0, learning_starts=args.learning_starts, grad_norm_clip=1.0,
                  learn_entropy=False, initial_entropy_value=args.alpha,
                  observation_preprocessor=RunningStandardScaler, observation_preprocessor_kwargs=dict(size=wenv.observation_space, device=device),
                  state_preprocessor=RunningStandardScaler, state_preprocessor_kwargs=dict(size=wenv.state_space, device=device),
                  experiment=ExperimentCfg(directory='artifacts/m2/runs', experiment_name=run, write_interval=10,
                                           checkpoint_interval=args.checkpoint_interval))
    kw = dict(models=models, memory=memory, observation_space=wenv.observation_space, state_space=wenv.state_space,
              action_space=wenv.action_space, device=device, cfg=cfg)
    agent = SACBC(bc_alpha=args.bc_alpha, **kw) if args.bc_alpha > 0 else SAC(**kw)
    trainer = SequentialTrainer(env=wenv, agents=agent, cfg=SequentialTrainerCfg(timesteps=args.timesteps, headless=True,
                                                                                 disable_progressbar=True, environment_info='log',
                                                                                 close_environment_at_exit=False))
    trainer.train()
    agent.save(str(log_dir / 'agent_final.pt'))
    print('SAC_DONE', flush=True)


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
