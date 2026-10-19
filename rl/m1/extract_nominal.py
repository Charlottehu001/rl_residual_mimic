"""Freeze the RGB nominal action sequence of an accepted single-env run.

The nominal is the exact per-physics-step command the accepted run sent:
absolute base-frame TCP pose (xyz + wxyz) and gripper width.  It already
contains the robot-only pad-centre correction; it contains no simulator
object feedback.  Output is replayed open-loop by rl/m1/b0_eval.py.

usage: python -m rl.m1.extract_nominal D01 D03
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

RUN_ROOT = Path('artifacts/rgb_only/DEV-FULL-EPISODES-2026-10-10/physics_robot_repaired_v2')
OUT = Path('artifacts/m1_b0/nominal')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def extract(case_id):
    run = RUN_ROOT / case_id
    report = json.loads((run / 'report.json').read_text())
    protocol = json.loads((run / 'protocol.json').read_text())
    if not report['single_trial_pass']:
        raise ValueError(f'{case_id}: source run did not pass; not a nominal')
    phases = report['phases']
    rows = []
    for ph in phases:
        rows += json.loads((run / f'{ph}_physics.json').read_text())
    dt = protocol['physics_dt']
    t = np.array([r['time_s'] for r in rows])
    if not np.allclose(np.diff(t), dt, atol=1e-6):
        raise ValueError('Physics records are not contiguous')
    case = protocol['case']
    sim = case['simulation']
    out = OUT / case_id
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / 'nominal.npz',
        time_s=t,
        phase_id=np.array([phases.index(r['phase']) for r in rows], dtype=np.int16),
        tcp_command_base=np.array([r['tcp_command_base'] for r in rows], dtype=np.float32),
        gripper_width_m=np.array([r['command_width_m'] for r in rows], dtype=np.float32),
        # Reference only (consistency check), never fed to control:
        ref_object_pose_world=np.array([r['object_pose_world'] for r in rows], dtype=np.float32),
        ref_object_bottom_m=np.array([r['object_bottom_m'] for r in rows], dtype=np.float32),
        ref_tcp_actual_base=np.array([r['tcp_actual_base'] for r in rows], dtype=np.float32),
    )
    shutil.copy(run / 'rgb_body_proxy.usda', out / 'object.usda')
    meta = dict(
        case_id=case_id,
        source_run=str(run),
        source_report_sha256=sha(run / 'report.json'),
        source_case_sha256=protocol['case_sha256'],
        phases=phases,
        physics_dt=dt,
        steps=len(rows),
        gripper=dict(stiffness=protocol['gripper_drive_stiffness'], damping=protocol['gripper_drive_damping'],
                     effort_limit=protocol['gripper_drive_effort_limit']),
        solver_iterations=protocol['requested_solver_iterations'],
        robot_filtered_pairs=protocol['robot_mechanical_neighbor_filtered_pairs'],
        object=dict(usda='object.usda', initial_pose_world=sim['initial_object_center_world_m'] + sim.get('initial_object_rotation_wxyz', [1, 0, 0, 0]),
                    mass_kg=sim['mass_kg'], static_friction=sim['static_friction'], dynamic_friction=sim['dynamic_friction'],
                    collision=sim.get('collision_approximation', 'convexHull'), assumed_height_m=sim['assumed_object_height_m']),
        place_displacement_world_m=case['motion']['place_displacement_world_m'],
        body_width_at_grasp_m=case['grasp']['body_width_at_grasp_m'],
        acceptance=case['predeclared_acceptance'],
        source_result=dict(hold_min_bottom_m=report['hold_min_bottom_m'], hold_relative_drift_m=report['hold_relative_drift_m'],
                           final_xy_error_m=json.loads((run / 'report.json').read_text())['placement']['final_xy_error_m']),
        nominal_source='RGB perception chain (no GT); recorded commands of accepted run',
        object_feedback_in_nominal=False,
    )
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    print(case_id, len(rows), 'steps', f'{t[-1] + dt:.2f}s', phases)


if __name__ == '__main__':
    for c in sys.argv[1:]:
        extract(c)
