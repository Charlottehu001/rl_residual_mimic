"""Diagnostic: success of the B1 base alone (zero residual) on every training case of a multi-case set, random perturbations,
one episode per env, to see which (procedural) objects the base cannot do at all (a residual cannot learn there).

usage (isaaclab env): python -m rl.m2.diag_base_cases --root artifacts/m2/train_cases_v9 --retarget se2r --num_envs 256 --out OUT.json --headless
"""
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--retarget', default='se2r')
parser.add_argument('--num_envs', type=int, default=256)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--sac_checkpoint', default=None, help='evaluate this residual instead of the zero residual (same episodes per seed)')
parser.add_argument('--shape_obs', action='store_true')
args, remaining = parser.parse_known_args()
sys.argv = [sys.argv[0], *remaining]
from franka_robotiq_env import isaac_ros2_control as control  # noqa: E402

app = control.simulation_app
device = control.args_cli.device
import torch  # noqa: E402

from rl.m2.residual_env import ResidualEnv  # noqa: E402


def main():
    cases = sorted(p for p in args.root.iterdir() if (p / 'meta.json').exists())
    env = ResidualEnv(cases, args.num_envs, device, seed=args.seed, perturb='random', residual=args.sac_checkpoint is not None,
                      early_term=False, retarget=args.retarget, stagger=False, shape_obs=args.shape_obs)
    obs, _ = env.reset()
    z = torch.zeros(env.num_envs, env.num_actions, device=device)
    policy = None
    if args.sac_checkpoint:
        from rl.m2.sac_common import load_sac_policy
        policy = load_sac_policy(args.sac_checkpoint, env, device)
    done = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
    rec = {}
    for _ in range(env.max_episode_length + 5):
        with torch.inference_mode():
            a = policy(obs) if policy is not None else z
        obs, _, d, extras = env.step(a)
        new = extras['time_outs'] & ~done
        if new.any():
            ids = extras['time_outs'].nonzero(as_tuple=False).flatten()
            succ = torch.stack(list(env.last_checks.values())).all(0)
            first = [next((k for k, v in env.last_checks.items() if not v[j]), 'ok') for j in range(len(ids))]
            for j, e in enumerate(ids.tolist()):
                if not done[e]:
                    c = env.case_ids[int(env.case_of_env[e])]
                    rec.setdefault(c, []).append(dict(success=bool(succ[j]), first_fail=first[j]))
            done |= extras['time_outs']
        if done.all():
            break
    summ = {c: dict(n=len(v), success=sum(r['success'] for r in v), first_fail=[r['first_fail'] for r in v]) for c, v in rec.items()}
    args.out.write_text(json.dumps(summ, indent=1))
    tot = sum(v['success'] for v in summ.values()); n = sum(v['n'] for v in summ.values())
    print(f'DIAG_DONE base success {tot}/{n}', flush=True)


if __name__ == '__main__':
    import os
    code = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc(); code = 1
    sys.stdout.flush()
    os._exit(code)
