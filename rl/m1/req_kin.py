"""Offline kinematic feasibility check for a TCP command sequence (requirement doc WP4: IK reachable, joint limits, speed).

Franka forward kinematics and geometric Jacobian are read from the URDF (joint origins / axes); the rollout repeats what the
simulation controller does (damped-least-squares differential IK on the panda_hand pose, joint targets clamped to the limits),
without dynamics. Used to choose between equivalent scene placements before the (slow) simulated replay; the replay stays the
reference measurement.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

URDF = Path('tools/curobo/src/curobo/content/assets/robot/franka_description/franka_panda.urdf')
Q_HOME = np.array([0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741])      # isaaclab_assets FRANKA_ROBOTIQ_GRIPPER_CFG
Q_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
QD_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
TCP_OFFSET_Z = 0.165


def _chain():
    root = ET.parse(URDF).getroot()
    J = {j.find('child').get('link'): j for j in root.findall('joint')}
    link, out = 'panda_hand', []
    while link in J:
        j = J[link]
        o = j.find('origin')
        xyz = np.array([float(v) for v in (o.get('xyz') if o is not None and o.get('xyz') else '0 0 0').split()])
        rpy = [float(v) for v in (o.get('rpy') if o is not None and o.get('rpy') else '0 0 0').split()]
        T = np.eye(4); T[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix(); T[:3, 3] = xyz
        ax = j.find('axis')
        out.append((j.get('type'), T, np.array([float(v) for v in ax.get('xyz').split()]) if ax is not None else None))
        link = j.find('parent').get('link')
    return out[::-1]


CHAIN = _chain()


def fk(q):
    """panda_hand pose in the base frame and the 6x7 geometric Jacobian."""
    T = np.eye(4); axes, origins, k = [], [], 0
    for typ, To, ax in CHAIN:
        T = T @ To
        if typ == 'revolute':
            axes.append(T[:3, :3] @ ax); origins.append(T[:3, 3].copy())
            Tr = np.eye(4); Tr[:3, :3] = Rotation.from_rotvec(ax * q[k]).as_matrix()
            T = T @ Tr; k += 1
    Jm = np.zeros((6, 7))
    for i in range(7):
        Jm[:3, i] = np.cross(axes[i], T[:3, 3] - origins[i]); Jm[3:, i] = axes[i]
    return T, Jm


def rollout(tcp_xyzw, dt, lam=0.001, q0=Q_HOME):
    """tcp_xyzw: (N, 7) TCP command [x y z qw qx qy qz] at step dt. Returns per-step clamp flags, joint path, TCP position error."""
    q = q0.copy(); n = len(tcp_xyzw)
    clamp, err, qs = np.zeros(n, bool), np.zeros(n), np.zeros((n, 7))
    for i, c in enumerate(tcp_xyzw):
        Rt = Rotation.from_quat([c[4], c[5], c[6], c[3]]).as_matrix()
        pt = c[:3] - TCP_OFFSET_Z * Rt[:, 2]                 # panda_hand target
        for _ in range(2):
            T, Jm = fk(q)
            e = np.concatenate([pt - T[:3, 3], Rotation.from_matrix(Rt @ T[:3, :3].T).as_rotvec()])
            dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + lam ** 2 * np.eye(6), e)
            qn = q + dq
            clamp[i] |= bool(((qn < Q_LO) | (qn > Q_HI)).any())
            q = np.clip(qn, Q_LO, Q_HI)
        T, _ = fk(q)
        err[i] = np.linalg.norm(pt - T[:3, 3]); qs[i] = q
    speed = np.abs(np.diff(qs, axis=0, prepend=qs[:1])) / dt / QD_MAX
    return dict(clamp=clamp, pos_err=err, q=qs, speed_ratio=speed.max(1))


if __name__ == '__main__':
    T, _ = fk(Q_HOME)
    print('home TCP', np.round(T[:3, 3] + TCP_OFFSET_Z * T[:3, 2], 4), 'approach', np.round(T[:3, 2], 3), '(nominal HOME_TCP = 0.507 0 0.342, top-down)')
