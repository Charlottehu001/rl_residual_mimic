"""M2 diagnostic: does a residual action actually move the TCP within one policy step (50 ms)?

Applies a constant +x residual (pre-tanh 5 -> tanh ~1 -> +2 cm) during approach_above for 8 policy steps,
then zero; prints TCP offset from the nominal command each step.  usage: python -m rl.m2.probe_plant --headless
"""
import os
import sys
from pathlib import Path
sys.argv = [sys.argv[0], *sys.argv[1:]]
from franka_robotiq_env import isaac_ros2_control as control  # noqa: E402
app = control.simulation_app
device = control.args_cli.device
import torch  # noqa: E402
from rl.m2.residual_env import ResidualEnv, NUM_ACTIONS  # noqa: E402

env = ResidualEnv(Path('artifacts/m1_b0/nominal_gt/can_soup'), 4, device, seed=0, perturb='random', residual=True,
                  obs_noise=False, early_term=False)
env.reset()
zero = torch.zeros(4, NUM_ACTIONS, device=device)
# run until approach_above
while env.names[int(env.phase[int(env.k[0])])] != 'approach_above':
    env.step(zero)
print('phase', env.names[int(env.phase[int(env.k[0])])], 'k', int(env.k[0]), flush=True)
for t in range(24):
    a = zero.clone()
    if 4 <= t < 12: a[:, 0] = 5.0
    if 16 <= t < 24: a[:, 0] = -5.0
    env.step(a)
    kk = torch.clamp(env.k - 1, max=env.T - 1)
    _, _, tp, _ = env._tcp_actual()
    nom = env.cmd[kk]
    d = (tp - nom[:, :3])[0]
    print(f't={t:2d} a_x={float(a[0,0]):+.0f} applied={float(env.prev_action[0,0]):+.3f} tcp-nom x={float(d[0])*1000:+7.2f} mm y={float(d[1])*1000:+6.2f} z={float(d[2])*1000:+6.2f} phase={env.names[int(env.phase[int(kk[0])])]}', flush=True)
sys.stdout.flush()
os._exit(0)   # Kit's app.close() can hang after a manual stepping loop
