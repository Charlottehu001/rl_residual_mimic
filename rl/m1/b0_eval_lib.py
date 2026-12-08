"""Constants and perturbation sampler shared by rl/m1/b0_eval.py and rl/m2 (no Isaac import)."""
import numpy as np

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
    elif mode.startswith('rand:'):
        # staged protocol (supervisor, 2026-12-08): one perturbation family at a time, e.g. 'rand:xy', 'rand:xy+yaw',
        # 'rand:xy+yaw+phys', 'rand:xy+yaw+phys+size'. Same ranges and the same draw order as 'random', so the full
        # combination reproduces 'random' exactly; families that are off keep their neutral value.
        on = set(mode[5:].split('+'))
        assert on <= {'xy', 'yaw', 'phys', 'size'}, mode
        r = RANGES['xy_radius_m'] * np.sqrt(g.uniform(0, 1, n))
        a = g.uniform(0, 2 * np.pi, n)
        yaw = g.uniform(-RANGES['yaw_deg'], RANGES['yaw_deg'], n)
        lo, hi = RANGES['mass_scale']
        mass = np.exp(g.uniform(np.log(lo), np.log(hi), n))
        fric = g.uniform(*RANGES['friction_scale'], n)
        size = g.uniform(*RANGES['size_scale'], n) if size_rand else np.ones(n)
        if 'xy' in on:
            p['dx'], p['dy'] = r * np.cos(a), r * np.sin(a)
        if 'yaw' in on:
            p['yaw_deg'] = yaw
        if 'phys' in on:
            p['mass_scale'], p['friction_scale'] = mass, fric
        if 'size' in on:
            p['size_scale'] = size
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


