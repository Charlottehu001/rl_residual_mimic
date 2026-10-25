"""M4-v2 orientation: ForeHOI's own pose stage (DepthAnything3 metric depth + FoundationPose global registration) on the
reference view, used only for the object's ORIENTATION in the camera frame (scale and position stay with the frozen
hand-ruler / silhouette rule in perception/forehoi_register.py --rot). RGB only.

Calls are ForeHOI's pose_est functions unchanged (crop -> DA3 -> metric scale -> FoundationPose.register); the reference
view is the SAM 3D input frame (views.json views[0]). The crop+resize keeps the camera axes, so the rotation it returns is
the rotation in the original pinhole camera.

usage (tools/forehoi_env python):
  python perception/forehoi_pose.py FOREHOI_INPUTS_DIR FOREHOI_MESH OUT_JSON
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FOREHOI = ROOT / 'tools/ForeHOI'


def main(inputs, mesh_path, out):
    inputs, out = Path(inputs), Path(out)
    os.environ.setdefault('CONDA_PREFIX', sys.prefix)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    sys.path.insert(0, str(FOREHOI))
    os.chdir(FOREHOI)
    from pose_est import preprocess_images_crop, estimate_metric_scale
    from pose_est.depth import DepthEstimator
    from pose_est.foundation_pose import load_foundation_pose
    from estimater import FoundationPose
    import nvdiffrast.torch as dr

    views = json.load(open(inputs / 'views.json'))['views']
    f = views[0]
    rgb = np.array(Image.open(inputs / 'frames' / f'{f:06d}.png').convert('RGB'))
    om = np.array(Image.open(inputs / 'obj_masks' / f'{f:06d}.png').convert('L')) > 127
    hm = np.array(Image.open(inputs / 'hand_masks' / f'{f:06d}.png').convert('L')) > 127
    rgb_c, _, obj_c = preprocess_images_crop([rgb], [hm], [om])
    depth_model = DepthEstimator(str(FOREHOI / 'weights/DA3'))
    depth, K, _ext, pm = depth_model.infer(rgb_c)
    mesh = trimesh.load(mesh_path, force='mesh')
    scale = estimate_metric_scale(pm, obj_c, np.asarray(mesh.vertices), 0)
    mesh.vertices = mesh.vertices * scale
    del depth_model
    import torch
    torch.cuda.empty_cache()
    scorer, refiner = load_foundation_pose()
    mesh.vertex_normals = None
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer,
                         refiner=refiner, debug_dir=str(out.parent / 'fpose_debug'), debug=0, glctx=dr.RasterizeCudaContext())
    pose = est.register(K=np.array(K[0]), rgb=rgb_c[0], depth=depth[0], ob_mask=obj_c[0].astype(bool), iteration=5)
    pose = np.asarray(pose).reshape(4, 4)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(rule=__doc__.split('usage')[0].strip(), ref_frame=int(f), mesh=str(mesh_path), da3_scale=float(scale),
                   R_cam_from_mesh=pose[:3, :3].tolist(), t_cam_from_mesh_da3_m=pose[:3, 3].tolist(),
                   K_crop=np.array(K[0]).tolist(), gt_used=False), open(out, 'w'), indent=1)
    print('POSE_DONE', out, 'da3_scale', round(float(scale), 4))


if __name__ == '__main__':
    main(*sys.argv[1:])
