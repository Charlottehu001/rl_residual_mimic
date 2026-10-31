"""Kinematic reachability of a TCP trajectory for the Franka arm (Vahrenkamp et al. 2013: filter grasps by IK
feasibility before execution). Pure numpy: forward kinematics from the Isaac Sim panda_arm_hand.urdf joint origins and
limits; damped-least-squares IK warm-started along the trajectory from the Isaac Lab Franka default pose.

A trajectory is reachable when every waypoint has a (joint-limited) IK solution within POS_TOL_MM / ROT_TOL_DEG and
consecutive solutions (0.1 s apart) move < 0.8 rad per joint (no configuration flip).
Robot base at the world origin (franka_robotiq_env scene). Our TCP = panda_hand frame + 0.165 m along its z.
"""
import numpy as np

# (xyz, rpy) of each joint origin from panda_arm_hand.urdf; all revolute about local z
ORIG = [((0, 0, 0.333), (0, 0, 0)), ((0, 0, 0), (-np.pi / 2, 0, 0)), ((0, -0.316, 0), (np.pi / 2, 0, 0)),
        ((0.0825, 0, 0), (np.pi / 2, 0, 0)), ((-0.0825, 0.384, 0), (-np.pi / 2, 0, 0)), ((0, 0, 0), (np.pi / 2, 0, 0)),
        ((0.088, 0, 0), (np.pi / 2, 0, 0))]
LIM = np.array([[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698], [-2.8973, 2.8973],
                [-0.0175, 3.7525], [-2.8973, 2.8973]])
Q_HOME = np.array([0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741])
TCP_Z = 0.165
MARGIN = np.radians(3.0)
# Tolerances set on the 6 dev nominals with known sim outcomes (can/bbq/milk x human-rule/GraspGenX grasp): the differential-
# IK controller still executes a pose missed by ~1 mm / 12 deg at a joint limit (can, 81% success) but not 44-67 mm misses
# (bbq GraspGenX 0%, milk human-rule 0%).
POS_TOL_MM, ROT_TOL_DEG = 10.0, 15.0


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


_FIX = []
for xyz, rpy in ORIG:
    T = np.eye(4); T[:3, :3] = _rpy(*rpy); T[:3, 3] = xyz; _FIX.append(T)
T_FLANGE = np.eye(4); T_FLANGE[2, 3] = 0.107                       # panda_joint8
T_HAND = np.eye(4); T_HAND[:3, :3] = _rpy(0, 0, -np.pi / 4)         # panda_hand_joint
T_TCP = np.eye(4); T_TCP[2, 3] = TCP_Z


def fk(q):
    T = np.eye(4); axes, origins = [], []
    for Tf, qi in zip(_FIX, q):
        T = T @ Tf
        axes.append(T[:3, 2].copy()); origins.append(T[:3, 3].copy())
        c, s = np.cos(qi), np.sin(qi)
        Rz = np.eye(4); Rz[:2, :2] = [[c, -s], [s, c]]
        T = T @ Rz
    return T @ T_FLANGE @ T_HAND @ T_TCP, np.array(axes), np.array(origins)


def _err(T, Tt):
    dp = Tt[:3, 3] - T[:3, 3]
    Re = Tt[:3, :3] @ T[:3, :3].T
    ang = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1, 1))
    w = np.zeros(3) if ang < 1e-9 else ang / (2 * np.sin(ang)) * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return dp, w, ang


def ik(Tt, q0, iters=200, lam=0.05):
    q = q0.copy()
    for _ in range(iters):
        T, ax, org = fk(q)
        dp, w, ang = _err(T, Tt)
        if np.linalg.norm(dp) < 1e-4 and ang < np.radians(0.2):
            break
        J = np.vstack([np.cross(ax, T[:3, 3] - org).T, ax.T])
        e = np.r_[dp, w]
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
        q = np.clip(q + np.clip(dq, -0.2, 0.2), LIM[:, 0] + 1e-3, LIM[:, 1] - 1e-3)
    T, _, _ = fk(q)
    dp, w, ang = _err(T, Tt)
    return q, float(np.linalg.norm(dp)), float(np.degrees(ang))


def trajectory_reachable(Ts, q0=Q_HOME, step_limit=0.8):
    """Ts: (N,4,4) TCP poses in order. Returns (ok, worst dict)."""
    q = ik(Ts[0], q0)[0]      # the settle phase brings the arm to the first pose; no jump counted there
    worst = dict(pos_mm=0.0, rot_deg=0.0, margin_deg=180.0, jump=0.0)
    for T in Ts:
        qn, ep, er = ik(T, q)
        m = np.degrees(min((qn - LIM[:, 0]).min(), (LIM[:, 1] - qn).min()))
        jump = float(np.abs(qn - q).max())
        worst = dict(pos_mm=max(worst['pos_mm'], ep * 1000), rot_deg=max(worst['rot_deg'], er),
                     margin_deg=min(worst['margin_deg'], m), jump=max(worst['jump'], jump))
        q = qn
    ok = worst['pos_mm'] <= POS_TOL_MM and worst['rot_deg'] <= ROT_TOL_DEG and worst['jump'] < step_limit
    return ok, worst


if __name__ == '__main__':
    T, _, _ = fk(Q_HOME)
    print('home TCP', np.round(T[:3, 3], 3), np.round(T[:3, :3], 2))
