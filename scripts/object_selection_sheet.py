"""Render a contact sheet of all HOT3D object models for experiment design.

Uses the public HOT3D object CAD + models_info.json only to choose which
objects enter the study (selection protocol). These GT models never enter the
RGB perception arm's inference.
"""
import json
import os
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import trimesh
from PIL import Image, ImageDraw, ImageFont

GRIPPER_MAX_MM = 85.0
TILE = 256


def render(path, r):
    scene = trimesh.load(path, force="scene")
    mesh = scene.to_geometry() if hasattr(scene, "to_geometry") else scene.dump(concatenate=True)
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_scale(1.0 / max(mesh.extents))
    s = pyrender.Scene(bg_color=[255, 255, 255, 255], ambient_light=[0.5, 0.5, 0.5])
    s.add(pyrender.Mesh.from_trimesh(mesh))
    cam = np.eye(4)
    # Look from a 3/4 elevated view.
    eye = np.array([1.1, 0.9, 1.3])
    z = eye / np.linalg.norm(eye)
    x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    cam[:3, :3] = np.stack([x, y, z], axis=1)
    cam[:3, 3] = eye
    s.add(pyrender.PerspectiveCamera(yfov=np.pi / 4.5), pose=cam)
    s.add(pyrender.DirectionalLight(intensity=3.0), pose=cam)
    color, _ = r.render(s)
    return Image.fromarray(color)


def main(model_dir, out_dir):
    info = json.load(open(os.path.join(model_dir, "models_info.json")))
    r = pyrender.OffscreenRenderer(TILE, TILE)
    rows = []
    tiles = []
    for k in sorted(info, key=int):
        v = info[k]
        dims = sorted(v[a] * 1000 for a in ("size_x", "size_y", "size_z"))
        sym = ("continuous" if "symmetries_continuous" in v
               else f"discrete({len(v['symmetries_discrete'])})" if "symmetries_discrete" in v
               else "none")
        fits = dims[0] < GRIPPER_MAX_MM - 5  # >=5 mm opening margin
        rows.append({"id": int(k), "name": v["name"], "dims_mm": [round(d, 1) for d in dims],
                     "symmetry": sym, "gripper_fits_min_axis": bool(fits)})
        img = render(os.path.join(model_dir, f"obj_{int(k):06d}.glb"), r)
        canvas = Image.new("RGB", (TILE, TILE + 44), "white")
        canvas.paste(img, (0, 0))
        d = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        d.text((6, TILE + 2), f"{int(k):02d} {v['name']}", fill="black", font=font)
        d.text((6, TILE + 16), "x".join(f"{x:.0f}" for x in dims) + " mm", fill="black", font=font)
        d.text((6, TILE + 30), f"sym:{sym}  " + ("fits 2F-85" if fits else "TOO WIDE"),
               fill=(0, 120, 0) if fits else (200, 0, 0), font=font)
        tiles.append(canvas)
    cols = 6
    nrow = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TILE, nrow * (TILE + 44)), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * TILE, (i // cols) * (TILE + 44)))
    os.makedirs(out_dir, exist_ok=True)
    sheet.save(os.path.join(out_dir, "hot3d_objects_sheet.jpg"), quality=90)
    json.dump(rows, open(os.path.join(out_dir, "hot3d_objects_table.json"), "w"), indent=1)
    print("saved", len(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
