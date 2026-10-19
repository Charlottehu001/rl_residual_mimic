"""Undistort one Aria RGB frame (FISHEYE624 -> pinhole) and carry its predicted mask along.

Reads from the camera JSON ONLY the RGB camera's fixed intrinsics
(`214-1/calibration`: projection_params, image size, max_solid_angle). The per-frame
T_world_from_camera and T_device_from_camera are never read into the pipeline
(extrinsics are replaced by identity, which does not affect the 2D remap).
The mask is the existing RGB-arm prediction made on the fisheye image; it is warped
with nearest-neighbour so only the camera model changes between arms.

usage (tools/hot3d_rgb_env python):
    python perception/undistort_aria.py TAR FRAME FISHEYE_CASE_DIR OUT_DIR [FOCAL_PX]
    python perception/undistort_aria.py --frames TAR FIRST LAST OUT_DIR     (RGB only, upright, focal of FIRST)
"""
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
from projectaria_tools.core import calibration, sophus

CAM = "214-1"
INTRINSIC_KEYS = ("projection_model_type", "projection_params", "image_width", "image_height", "max_solid_angle")


def intrinsics(tar, frame):
    cal = json.load(tar.extractfile(f"{frame:06d}.cameras.json"))[CAM]["calibration"]
    return {k: cal[k] for k in INTRINSIC_KEYS}


def calibrations(k, focal=None):
    focal = float(focal) if focal else float(k["projection_params"][0])
    src = calibration.CameraCalibration("camera-rgb", calibration.CameraModelType.FISHEYE624,
                                        np.array(k["projection_params"], dtype=np.float64), sophus.SE3(),
                                        k["image_width"], k["image_height"], None, k["max_solid_angle"], "")
    return focal, src, calibration.get_linear_camera_calibration(k["image_width"], k["image_height"], focal, "camera-rgb")


def frames(tar_path, first, last, out):
    first, last, out = int(first), int(last), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tar = tarfile.open(tar_path)
    focal, rows = None, []
    for f in range(first, last + 1):
        k = intrinsics(tar, f)
        focal, src, dst = calibrations(k, focal)  # one focal for the whole window
        raw = np.array(Image.open(io.BytesIO(tar.extractfile(f"{f:06d}.image_{CAM}.jpg").read())).convert("RGB"))
        Image.fromarray(calibration.distort_by_calibration(raw, dst, src)).rotate(-90, expand=True).save(out / f"{f:06d}.png")
        rows.append(f)
    w, h = k["image_width"], k["image_height"]
    json.dump({"tar": str(tar_path), "frames": rows, "camera_fields_read": [f"{CAM}/calibration/{x}" for x in INTRINSIC_KEYS],
               "extrinsics_read": False, "pinhole_focal_px": focal, "pinhole_size": [w, h],
               "pinhole_principal_point": [(w - 1) / 2, (h - 1) / 2], "gt_used": False},
              open(out / "undistort_report.json", "w"), indent=1)
    print("saved", len(rows), "frames to", out)


def main(tar_path, frame, case_dir, out, focal=None):
    frame, case_dir, out = int(frame), Path(case_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tar = tarfile.open(tar_path)
    k = intrinsics(tar, frame)
    assert k["projection_model_type"] == "CameraModelType.FISHEYE624", k["projection_model_type"]
    w, h = k["image_width"], k["image_height"]
    raw = Image.open(io.BytesIO(tar.extractfile(f"{frame:06d}.image_{CAM}.jpg").read())).convert("RGB")
    # the fisheye case input must be exactly this frame rotated -90 (upright view)
    assert np.array_equal(np.array(raw.rotate(-90, expand=True)), np.array(Image.open(case_dir / "rgb.png").convert("RGB")))
    focal = float(focal) if focal else float(k["projection_params"][0])
    src = calibration.CameraCalibration("camera-rgb", calibration.CameraModelType.FISHEYE624,
                                        np.array(k["projection_params"], dtype=np.float64), sophus.SE3(),
                                        w, h, None, k["max_solid_angle"], "")
    dst = calibration.get_linear_camera_calibration(w, h, focal, "camera-rgb")
    rgb = calibration.distort_by_calibration(np.array(raw), dst, src)
    mask_raw = (np.array(Image.open(case_dir / "mask.png").convert("L").rotate(90, expand=True)) > 127).astype(np.uint8) * 255
    mask = calibration.distort_label_by_calibration(mask_raw, dst, src)
    rgb_u = Image.fromarray(rgb).rotate(-90, expand=True)
    mask_u = Image.fromarray(mask).rotate(-90, expand=True)
    rgb_u.save(out / "rgb.png"); mask_u.save(out / "mask.png")
    m = np.array(mask_u) > 127
    ov = np.array(rgb_u); ov[m] = (.5 * ov[m] + .5 * np.array([0, 255, 140])).astype(np.uint8)
    Image.fromarray(ov).save(out / "mask_overlay.jpg", quality=90)
    touches = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    json.dump({"tar": str(tar_path), "frame": frame, "fisheye_case": str(case_dir),
               "camera_fields_read": [f"{CAM}/calibration/{x}" for x in INTRINSIC_KEYS],
               "extrinsics_read": False, "pinhole_focal_px": focal, "pinhole_size": [w, h],
               "pinhole_principal_point": [(w - 1) / 2, (h - 1) / 2],
               "mask_source": "fisheye-arm predicted mask, nearest-neighbour warp",
               "mask_pixels_fisheye": int((mask_raw > 0).sum()), "mask_pixels_pinhole": int(m.sum()),
               "mask_touches_border": touches, "gt_used": False},
              open(out / "undistort_report.json", "w"), indent=1)
    print("saved", out, "focal", round(focal, 1), "mask px", int((mask_raw > 0).sum()), "->", int(m.sum()), "border", touches)


if __name__ == "__main__":
    frames(*sys.argv[2:]) if sys.argv[1] == "--frames" else main(*sys.argv[1:])
