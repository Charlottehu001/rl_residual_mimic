"""Residual PPO (skrl 2.1) on ResidualEnv -- the SAC -> PPO switch of 2026-11-13 (docs/ppo_switch_plan.md, recipe V1).

Kept from the SAC version (rl/m2/train_sac.py): ResidualEnv, B1-se2 base, bounded tanh residual (pre-tanh box +-2),
zero-initialised last policy layer (initial policy = base), std in [0.05, 0.15] init 0.1, staggered episode starts,
seeded obs noise, asymmetric actor (noisy obs) / critic (privileged state).
Changed vs the old rsl_rl PPO (rl/m2/train.py, revisions 1-5, docs/m2_plan.md sec.8): 8x larger batch (2048 envs x 32 steps),
gamma 0.995 so the terminal success reward reaches the withdraw phase, running normalisation of the value targets,
critic-only warm-up (policy frozen for the first updates), KL-adaptive learning rate.

usage (isaaclab env):
  python -m rl.m2.train_ppo --case can_soup__fh --nominal_root artifacts/m3_rgb/nominal_rgb_v14 --retarget se2 \
      --reward_terms wd_contact,action,fell,contact,lift_bonus,wd_clean --run_name can_soup_fh_ppo1 --headless
Checkpoints: artifacts/m2/runs/<run>/checkpoints/agent_<t>.pt and agent_final.pt; same keys as SAC ('policy',
'observation_preprocessor'), so rl.m2.eval --sac_checkpoint evaluates them unchanged.
"""
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--case', required=True)
parser.add_argument('--num_envs', type=int, default=2048)
parser.add_argument('--nominal_root', type=Path, default=Path('artifacts/m3_rgb/nominal_rgb_v14'))
parser.add_argument('--timesteps', type=int, default=6400, help='trainer timesteps (each = one step of every env)')
parser.add_argument('--rollouts', type=int, default=32)
parser.add_argument('--epochs', type=int, default=5)
parser.add_argument('--mini_batches', type=int, default=4)
parser.add_argument('--gamma', type=float, default=0.995)
parser.add_argument('--lam', type=float, default=0.95)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--kl', type=float, default=0.01, help='KL-adaptive lr target')
parser.add_argument('--max_lr', type=float, default=1e-2, help='upper bound of the KL-adaptive lr (skrl default 1e-2)')
parser.add_argument('--critic_warmup', type=int, default=10, help='updates with the policy frozen')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--run_name', default=None)
parser.add_argument('--retarget', default='se2', choices=[None, 'full', 'bounded', 'se2', 'se2r'])
parser.add_argument('--reward_terms', default='wd_contact,action,fell,contact,lift_bonus,wd_clean')
parser.add_argument('--track_w', type=float, default=0.1, help='weight of the track_obj reward term (requirement doc WP5)')
parser.add_argument('--track_pos_scale', type=float, default=None, help='track_obj position kernel scale in m (default 0.03)')
parser.add_argument('--track_rot_scale', type=float, default=None, help='track_obj rotation kernel scale in rad (default 0.3)')
parser.add_argument('--dense_mode', default='delta', choices=['abs', 'delta'])
parser.add_argument('--init_std', type=float, default=0.1)
parser.add_argument('--max_std', type=float, default=0.15)
parser.add_argument('--min_std', type=float, default=0.05)
parser.add_argument('--checkpoint_interval', type=int, default=640)
parser.add_argument('--perturb', default='random', help="'random' | 'none' (stage 1: one fixed start pose, no domain randomisation) | 'rand:xy[+yaw][+phys][+size]' (staged protocol)")
parser.add_argument('--no_obs_noise', action='store_true', help='stage 1: the policy and the re-targeting see the true object pose')
parser.add_argument('--scratch_from', default='descend', choices=['descend', 'close'], help='phase at which the from-scratch policy takes over the command')
parser.add_argument('--scratch', action='store_true', help='RQ1 from-scratch baseline: the policy owns the command from descend on (no residual)')
args, remaining = parser.parse_known_args()
sys.argv = [sys.argv[0], *remaining]
from franka_robotiq_env import isaac_ros2_control as control  # noqa: E402

app = control.simulation_app
device = control.args_cli.device

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from skrl.agents.torch.base import ExperimentCfg  # noqa: E402
from skrl.agents.torch.ppo import PPO, PPO_CFG  # noqa: E402
from skrl.memories.torch import RandomMemory  # noqa: E402
from skrl.models.torch import DeterministicMixin, Model  # noqa: E402
from skrl.resources.preprocessors.torch import RunningStandardScaler  # noqa: E402
from skrl.resources.schedulers.torch import KLAdaptiveLR  # noqa: E402
from skrl.trainers.torch import SequentialTrainer, SequentialTrainerCfg  # noqa: E402
from skrl.utils import set_seed  # noqa: E402

from rl.m2.residual_env import ResidualEnv  # noqa: E402
from rl.m2.sac_common import Policy, ResidualSkrlWrapper, _mlp  # noqa: E402


class Value(DeterministicMixin, Model):
    """V(s) on the privileged critic observation ('states')."""

    def __init__(self, observation_space, state_space, action_space, device):
        Model.__init__(self, observation_space=observation_space, state_space=state_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self)
        self.net = _mlp(self.num_states, 1)

    def compute(self, inputs, role=""):
        return self.net(inputs["states"]), {}


class PPOWarm(PPO):
    """PPO whose policy is frozen for the first `warmup` updates (critic-only burn-in, Silver et al. 2018 style), so the
    first policy gradients use a value baseline that has already seen the whole episode."""

    def __init__(self, *a, warmup=10, **kw):
        super().__init__(*a, **kw)
        self.warmup, self.n_updates = warmup, 0

    def update(self, *, timestep, timesteps):
        frozen = self.n_updates < self.warmup
        for p in self.policy.parameters():
            p.requires_grad_(not frozen)
        lr = [g['lr'] for g in self.optimizer.param_groups]
        super().update(timestep=timestep, timesteps=timesteps)
        if frozen:   # KL is 0 while frozen; do not let the KL-adaptive scheduler inflate the lr during the warm-up
            for g, v in zip(self.optimizer.param_groups, lr):
                g['lr'] = v
        for p in self.policy.parameters():
            p.requires_grad_(True)
        self.n_updates += 1
        self.track_data("Train / policy frozen", float(frozen))
        last = self.policy.net[-1].weight
        self.track_data("Policy / last layer |w| mean", last.abs().mean().item())


def main():
    set_seed(args.seed)
    run = args.run_name or f'{args.case}_ppo'
    env = ResidualEnv(args.nominal_root / args.case, args.num_envs, device, seed=args.seed, perturb=args.perturb, obs_noise=not args.no_obs_noise,
                      reward_terms=args.reward_terms.split(','), dense_mode=args.dense_mode, retarget=args.retarget, scratch=(args.scratch_from if args.scratch else False), track_w=args.track_w, track_pos_scale=args.track_pos_scale, track_rot_scale=args.track_rot_scale)
    wenv = ResidualSkrlWrapper(env)
    print(f'env ready: T={env.T}, {env.max_episode_length} policy steps, obs {wenv.observation_space.shape} '
          f'state {wenv.state_space.shape}', flush=True)
    log_dir = Path('artifacts/m2/runs') / run
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / 'train_cfg.json').write_text(json.dumps(dict(algo='PPO(skrl)', env=env.cfg,
                                                            args={k: str(v) for k, v in vars(args).items()}), indent=1))
    models = dict(policy=Policy(wenv.observation_space, wenv.action_space, device, args.init_std, args.max_std, args.min_std),
                  value=Value(wenv.observation_space, wenv.state_space, wenv.action_space, device))
    memory = RandomMemory(memory_size=args.rollouts, num_envs=env.num_envs, device=device)
    cfg = PPO_CFG(rollouts=args.rollouts, learning_epochs=args.epochs, mini_batches=args.mini_batches,
                  discount_factor=args.gamma, gae_lambda=args.lam, learning_rate=args.lr,
                  learning_rate_scheduler=KLAdaptiveLR, learning_rate_scheduler_kwargs=dict(kl_threshold=args.kl, max_lr=args.max_lr),
                  grad_norm_clip=1.0, ratio_clip=0.2, value_clip=0.2, entropy_loss_scale=0.0, value_loss_scale=1.0,
                  time_limit_bootstrap=True,
                  observation_preprocessor=RunningStandardScaler, observation_preprocessor_kwargs=dict(size=wenv.observation_space, device=device),
                  state_preprocessor=RunningStandardScaler, state_preprocessor_kwargs=dict(size=wenv.state_space, device=device),
                  value_preprocessor=RunningStandardScaler, value_preprocessor_kwargs=dict(size=1, device=device),
                  experiment=ExperimentCfg(directory='artifacts/m2/runs', experiment_name=run, write_interval=args.rollouts,
                                           checkpoint_interval=args.checkpoint_interval))
    agent = PPOWarm(models=models, memory=memory, observation_space=wenv.observation_space, state_space=wenv.state_space,
                    action_space=wenv.action_space, device=device, cfg=cfg, warmup=args.critic_warmup)
    trainer = SequentialTrainer(env=wenv, agents=agent, cfg=SequentialTrainerCfg(timesteps=args.timesteps, headless=True,
                                                                                 disable_progressbar=True, environment_info='log',
                                                                                 close_environment_at_exit=False))
    trainer.train()
    agent.save(str(log_dir / 'agent_final.pt'))
    print('PPO_DONE', flush=True)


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
