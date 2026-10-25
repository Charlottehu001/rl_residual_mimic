"""Diagnostic (GT dims for evaluation only): object height in the table frame at the reference view, for the
SAM 3D-ICP registered ForeHOI orientation vs the FoundationPose orientation.
usage (tools/hand_mesh_env python): python scripts/m4v2_orient_check.py OBJ HOST_CASE_DIR"""
import json, sys
from pathlib import Path
import numpy as np, trimesh
sys.path.insert(0, '.')
from perception.track_object_6d import load_object

o, host = sys.argv[1], Path(sys.argv[2])
F = Path('artifacts/m3_rgb/forehoi') / o
cam = np.load(host / 'camera/camera_motion.npz'); Tw = {int(f): T for f, T in zip(cam['frames'], cam['T_world_from_cam'])}
fp = json.load(open(F / 'fp_pose.json')); f = fp['ref_frame']
Rwc = Tw[f][:3, :3]
k = json.load(open(host / 'hand_ruler/hand_ruler.json'))['scale_factor_k_handpix_v2']
V, _, R_cv, _ = load_object(F / 'sam3d_fh', k)            # registered ForeHOI (orientation from ICP to SAM 3D)
h_icp = np.ptp((V @ R_cv.T) @ Rwc.T, axis=0)
mesh = trimesh.load(F / 'run_s42/mesh.glb', force='mesh'); M = mesh.vertices * fp['da3_scale']
h_fp = np.ptp((M @ np.array(fp['R_cam_from_mesh']).T) @ Rwc.T, axis=0)
print(f"{o:18s} frame {f}  world extent x,y,height mm  ICP-to-SAM3D {np.round(h_icp*1000)}  FoundationPose {np.round(h_fp*1000)}")
