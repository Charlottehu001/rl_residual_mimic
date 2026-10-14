"""Predeclared no-follow checks; pad points are references, not all surfaces."""
import numpy as np
from scipy.spatial.transform import Rotation
LIMITS=dict(max_center_motion_m=.005,max_axis_tilt_deg=5.,max_abs_bottom_m=.005,min_final_pad_reference_clearance_m=.03)
def rotation(q):return Rotation.from_quat([*q[1:],q[0]]).as_matrix()
def evaluate_withdrawal(reference,rows,object_vertices):
    if not rows or rows[-1]['phase']!='observe_clear':raise ValueError('Incomplete observation')
    initial=np.array(reference['object_pose_world']);poses=np.array([r['object_pose_world'] for r in rows])
    if not np.isfinite(poses).all():raise ValueError('Invalid poses')
    motion=float(np.linalg.norm(poses[:,:3]-initial[:3],axis=1).max());z0=rotation(initial[3:])[:,2]
    tilt=max(float(np.degrees(np.arccos(np.clip(z0@rotation(p[3:])[:,2],-1,1)))) for p in poses)
    bottom=max(abs(r['object_bottom_m']) for r in rows);last=rows[-1];pose=poses[-1]
    top=float((object_vertices@rotation(pose[3:]).T+pose[:3])[:,2].max())
    clearance=float(np.min(np.array(last['pad_points_world'])[:,2])-top)
    checks=dict(withdraw_object_motion_below_5mm=motion<LIMITS['max_center_motion_m'],withdraw_axis_change_below_5deg=tilt<LIMITS['max_axis_tilt_deg'],withdraw_bottom_within_5mm=bottom<LIMITS['max_abs_bottom_m'],withdraw_pad_references_clear_30mm=clearance>LIMITS['min_final_pad_reference_clearance_m'])
    return dict(limits=LIMITS,checks=checks,max_center_motion_m=motion,max_axis_change_deg=tilt,max_abs_bottom_m=bottom,final_pad_reference_clearance_m=clearance,final_object_pose_world=pose.tolist(),samples=len(rows),interpretation='No-follow and final pad-reference separation; not full contact-force/penetration proof')
