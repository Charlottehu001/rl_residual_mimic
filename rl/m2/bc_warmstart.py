"""M2 warm start: regress the residual actor onto the B1 rigid re-targeting shift (computed from the *estimated* object
pose, i.e. from features the actor already observes), then PPO fine-tunes from this checkpoint (rl.m2.train --resume).

Rollouts: zero-residual episodes (staggered envs, random perturbations).  Target (pre-tanh): atanh(clip(shift/2 cm)) for
the 3 position dims, 0 for rotation/width.  The saved file is an rsl_rl OnPolicyRunner checkpoint (iter 0).
usage: python -m rl.m2.bc_warmstart --case can_soup --num_envs 256 --out artifacts/m2/runs/can_soup_bc/model_0.pt --headless
"""
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--case', required=True)
parser.add_argument('--num_envs', type=int, default=256)
parser.add_argument('--episodes', type=int, default=1)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--noise_std', type=float, default=0.2)
parser.add_argument('--epochs', type=int, default=40)
parser.add_argument('--nominal_root', type=Path, default=Path('artifacts/m1_b0/nominal_gt'))
parser.add_argument('--out', type=Path, required=True)
args, remaining = parser.parse_known_args()
sys.argv = [sys.argv[0], *remaining]
from franka_robotiq_env import isaac_ros2_control as control  # noqa: E402

app = control.simulation_app
device = control.args_cli.device
import torch  # noqa: E402

from rl.m2.residual_env import NUM_ACTIONS, RES_POS_M, ResidualEnv  # noqa: E402

POLICY_CFG = dict(actor_obs_normalization=True, critic_obs_normalization=True, actor_hidden_dims=[256, 256, 128],
                  critic_hidden_dims=[256, 256, 128], activation='elu')
OBS_GROUPS = dict(policy=['policy'], critic=['critic'])


def main():
    torch.manual_seed(args.seed)
    env = ResidualEnv(args.nominal_root / args.case, args.num_envs, device, seed=args.seed, perturb='random')
    obs, _ = env.reset()
    steps = env.max_episode_length * args.episodes
    P, C, Y = [], [], []
    zero = torch.zeros(env.num_envs, NUM_ACTIONS, device=device)
    for t in range(steps):
        tgt = torch.zeros(env.num_envs, NUM_ACTIONS, device=device)
        tgt[:, :3] = torch.atanh(torch.clamp(env.bc_target_shift / RES_POS_M, -0.95, 0.95))
        P.append(obs['policy'].clone()); C.append(obs['critic'].clone()); Y.append(tgt)
        obs, rew, done, extras = env.step(zero)
    P, C, Y = torch.cat(P), torch.cat(C), torch.cat(Y)
    print(f'collected {P.shape[0]} samples; |target shift| mean {float(torch.tanh(Y[:, :3]).abs().mean()) * RES_POS_M * 1000:.1f} mm, '
          f'B0 success in rollouts {env.episode_stats["success"].count(True)}/{len(env.episode_stats["success"])}', flush=True)

    from rsl_rl.modules import ActorCritic
    policy = ActorCritic(obs, OBS_GROUPS, NUM_ACTIONS, init_noise_std=args.noise_std, **POLICY_CFG).to(device)
    policy.actor_obs_normalizer.update(P)
    policy.critic_obs_normalizer.update(C)
    opt = torch.optim.Adam(policy.actor.parameters(), lr=1e-3)
    n = P.shape[0]
    for ep in range(args.epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, 4096):
            idx = perm[i:i + 4096]
            pred = policy.actor(policy.actor_obs_normalizer(P[idx]))
            loss = ((pred - Y[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        if ep % 10 == 0 or ep == args.epochs - 1:
            with torch.no_grad():
                pred = policy.actor(policy.actor_obs_normalizer(P))
                err_mm = ((torch.tanh(pred[:, :3]) - torch.tanh(Y[:, :3])).norm(dim=1) * RES_POS_M * 1000).mean()
            print(f'epoch {ep}: mse {tot / n:.4f}, applied-shift error {float(err_mm):.2f} mm', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    runner_opt = torch.optim.Adam(policy.parameters(), lr=1e-4)
    torch.save(dict(model_state_dict=policy.state_dict(), optimizer_state_dict=runner_opt.state_dict(), iter=0,
                    infos=dict(bc=dict(samples=n, epochs=args.epochs, final_err_mm=float(err_mm)))), args.out)
    cfg_src = Path('artifacts/m2/runs/diag_D4_mimic_lr1e-4/train_cfg.json')
    cfg = json.loads(cfg_src.read_text()); cfg['run_name'] = args.out.parent.name; cfg['bc_warmstart'] = True
    (args.out.parent / 'train_cfg.json').write_text(json.dumps(cfg, indent=1))
    print('saved', args.out, flush=True)


if __name__ == '__main__':
    import os
    code = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc(); code = 1
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)
