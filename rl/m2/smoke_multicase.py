"""Smoke test of the multi-case ResidualEnv: C cases round-robin over a few envs, zero residual, se2 base.

Checks (hard asserts): env i carries case i % C's USD prim, start pose, goal and nominal length; every env finishes exactly
once at its own Tn; final checks are produced for all envs.  Prints per-case success of this tiny run (not a result).
usage: python -m rl.m2.smoke_multicase --nominal_root artifacts/m3_rgb/nominal_rgb_v14 --case can_soup__fh,bottle_bbq__fh,carton_milk__fh --num_envs 6
"""
import argparse, os, re
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--nominal_root', type=Path, default=Path('artifacts/m3_rgb/nominal_rgb_v14'))
parser.add_argument('--case', default='can_soup__fh,bottle_bbq__fh,carton_milk__fh')
parser.add_argument('--num_envs', type=int, default=6)
args, remaining = parser.parse_known_args()   # the control module parses its own argv (bridge/app args, --headless)
import sys  # noqa: E402
sys.argv = [sys.argv[0], *remaining]
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
from franka_robotiq_env import isaac_ros2_control as control  # noqa: E402
app = control.simulation_app
import torch  # noqa: E402
from rl.m2.residual_env import ResidualEnv  # noqa: E402

cases = [args.nominal_root / c for c in args.case.split(',')]
env = ResidualEnv(cases, args.num_envs, control.args_cli.device, seed=0, perturb='random', residual=False, retarget='se2', early_term=False, stagger=False)
C, n = env.num_cases, env.num_envs
print('cases', env.case_ids, 'Tn', env.Tn.tolist(), 'Tmax', env.T)
# 1. the spawned mesh of env i has the vertex count of case i % C's object.usda (identifies the asset)
from pxr import UsdGeom  # noqa: E402
import json  # noqa: E402
counts = []
for c in cases:
    m = json.loads((c / 'meta.json').read_text())
    from pxr import Usd
    st = Usd.Stage.Open(str(c / m['object']['usda']))
    counts.append(len(UsdGeom.Mesh(st.GetPrimAtPath('/Object/Mesh')).GetPointsAttr().Get()))
assert len(set(counts)) == len(counts), f'cases share a vertex count, test not discriminative: {counts}'
for e in range(n):
    mesh = UsdGeom.Mesh(env.sim.stage.GetPrimAtPath(f'/World/envs/env_{e}/Object/Mesh'))
    nv = len(mesh.GetPointsAttr().Get())
    print(f'env {e}: case {env.case_ids[e % C]} mesh verts {nv} expected {counts[e % C]}')
    assert nv == counts[e % C], (e, nv, counts)
# 2. per-env start pose / goal / length
import numpy as np  # noqa: E402
for e in range(n):
    m = json.loads((cases[e % C] / 'meta.json').read_text()); nom = np.load(cases[e % C] / 'nominal.npz')
    assert torch.allclose(env.init_pose[e].cpu(), torch.tensor(m['object']['initial_pose_world'], dtype=torch.float32)), e
    assert int(env.Tn[e]) == len(nom['phase_id']), e
    k = int(env.Tn[e]) - 1
    assert torch.allclose(env.cmd[e % C, k].cpu(), torch.tensor(nom['tcp_command_base'][k])), e
    assert int(env.phase[e % C, env.T - 1]) == int(nom['phase_id'][-1]), e
# 3. actual spawned object: bounding extent per env should differ between cases (sizes differ) -> read hull extents
ext = (env.hull.max(1).values - env.hull.min(1).values).cpu().numpy()
print('hull extents per env (m):', np.round(ext, 3).tolist())
# 4. run to the end with zero residual
obs, _ = env.reset()
finished = torch.zeros(n, dtype=torch.long)
for i in range(env.max_episode_length):
    obs, rew, done, extras = env.step(torch.zeros(n, env.num_actions, device=env.device))
    finished += extras['time_outs'].cpu().long()
    if extras['time_outs'].any():
        ids = extras['time_outs'].nonzero().flatten().tolist()
        print(f'policy step {i}: envs {ids} timed out (Tn={[int(env.Tn[j]) for j in ids]})')
assert (finished == 1).all(), finished.tolist()
checks = env.last_checks
print('last_checks keys', list(checks), 'n', len(next(iter(checks.values()))))
print('SMOKE_OK')
app.close()
