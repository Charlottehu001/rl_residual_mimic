"""U-pipeline step: replace the grasp of an existing nominal by a new grasp (e.g. a GraspGenX grasp), keeping everything the
human demonstration decided -- the object's carry/place motion, phase timing and gripper widths.

The object's pose along the episode is recovered from the old commands: while held, T_obj(t) = TCP_old(t) @ inv(G_old) with
G_old = inv(T_obj0) @ TCP_old(grasp). The new nominal is TCP_new(t) = T_obj(t) @ G_new on the held phases, and the approach /
descend / withdraw segments are rebuilt around the new grasp with the frozen gt_nominal rules (pre-grasp 10 cm back along the
approach, at least 3 cm above the grasp; retreat withdraw). Phase lengths are unchanged, so meta/phases stay valid.

usage: python -m rl.m3.regrasp_nominal SRC_CASE_DIR OUT_CASE_DIR GRASP_JSON
  GRASP_JSON: {"T_world_tcp": 4x4 (TCP command frame at the grasp, in the world at the object's initial pose), "source": "..."}
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

os.environ.setdefault('NOMINAL_WITHDRAW', 'retreat')
import rl.m1.gt_nominal as G  # noqa: E402


def T_of(p, q_wxyz):
    return G.Tm(Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix(), np.asarray(p))


def regrasp(src, out, T_grasp_new, source, write=True):
    src = Path(src); out = Path(out) if out is not None else None
    meta = json.loads((src / 'meta.json').read_text())
    n = np.load(src / 'nominal.npz')
    tcp, ph, width = n['tcp_command_base'], n['phase_id'], n['gripper_width_m']
    idx = {p: i for i, p in enumerate(meta['phases'])}
    Told = np.array([T_of(t[:3], t[3:]) for t in tcp])
    k_grasp = int(np.where(ph == idx['close'])[0][0])
    ip = meta['object']['initial_pose_world']
    T_obj0 = T_of(ip[:3], ip[3:])
    G_old = np.linalg.inv(T_obj0) @ Told[k_grasp]
    G_new = np.linalg.inv(T_obj0) @ T_grasp_new
    held = np.isin(ph, [idx[p] for p in ('close', 'lift', 'hold', 'transport', 'lower_place', 'release', 'after_release')])
    Tnew = Told.copy()
    for k in np.where(held)[0]:
        Tnew[k] = Told[k] @ np.linalg.inv(G_old) @ G_new        # = T_obj(t) @ G_new
    T_grasp = Tnew[k_grasp]
    T_pre = T_grasp.copy(); T_pre[:3, 3] -= 0.10 * T_grasp[:3, 2]; T_pre[2, 3] = max(T_pre[2, 3], T_grasp[2, 3] + 0.03)
    T_home = Told[0]
    k_place = int(np.where(ph == idx['after_release'])[0][-1])
    T_back, T_out = G.withdraw_poses(Tnew[k_place])
    seg = {'approach_above': G.segment(T_home, T_pre, (ph == idx['approach_above']).sum() * G.DT),
           'descend': G.segment(T_pre, T_grasp, (ph == idx['descend']).sum() * G.DT)}
    nw = int((ph == idx['withdraw']).sum()); h = nw // 2
    seg['withdraw'] = np.concatenate([G.segment(Tnew[k_place], T_back, h * G.DT), G.segment(T_back, T_out, (nw - h) * G.DT)])
    for name, S in seg.items():
        ks = np.where(ph == idx[name])[0]
        assert len(ks) == len(S), (name, len(ks), len(S))
        Tnew[ks] = S
    Tnew[ph == idx['observe_clear']] = T_out
    if not write:
        return Tnew, ph, idx
    out.mkdir(parents=True, exist_ok=True)
    for f in ('object.usda', 'plan.json'):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    for f in ('plan_mesh.glb', 'rgb_world.npz'):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    cmd = np.concatenate([Tnew[:, :3, 3], [G.wxyz(T[:3, :3]) for T in Tnew]], 1).astype(np.float32)
    np.savez_compressed(out / 'nominal.npz', time_s=n['time_s'], phase_id=ph, tcp_command_base=cmd, gripper_width_m=width)
    meta.update(regrasp=dict(source=source, from_case=str(src), G_new_obj=G_new.tolist(), G_old_obj=G_old.tolist()))
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    return out


if __name__ == '__main__':
    g = json.loads(Path(sys.argv[3]).read_text())
    print(regrasp(sys.argv[1], sys.argv[2], np.array(g['T_world_tcp']), g.get('source', 'unknown')))
