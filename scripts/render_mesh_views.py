"""Render a predicted mesh from several views next to its RGB input + mask.

usage: python render_mesh_views.py MESH IMAGE_RGBA_OR_RGB [MASK] OUT_JPG
"""
import os
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import numpy as np
import pyrender
import trimesh
from PIL import Image, ImageDraw

T = 384


def look(eye):
    z = eye / np.linalg.norm(eye)
    up = np.array([0, 1.0, 0]) if abs(z[1]) < 0.95 else np.array([0, 0, 1.0])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4); m[:3, :3] = np.stack([x, y, z], 1); m[:3, 3] = eye
    return m


def main(mesh_path, img_path, mask_path, out):
    mesh = trimesh.load(mesh_path, force="mesh")
    mesh.apply_translation(-mesh.bounds.mean(0))
    mesh.apply_scale(1.0 / max(mesh.extents))
    r = pyrender.OffscreenRenderer(T, T)
    views = []
    for az in (0, 90, 180, 270):
        a = np.radians(az)
        eye = 1.6 * np.array([np.sin(a), 0.5, np.cos(a)])
        s = pyrender.Scene(bg_color=[255, 255, 255, 255], ambient_light=[0.45] * 3)
        s.add(pyrender.Mesh.from_trimesh(mesh))
        cam = look(eye)
        s.add(pyrender.PerspectiveCamera(yfov=np.pi / 4.0), pose=cam)
        s.add(pyrender.DirectionalLight(intensity=3.0), pose=cam)
        views.append(Image.fromarray(r.render(s)[0]))
    img = Image.open(img_path).convert("RGBA")
    if mask_path and mask_path != "-":
        m = np.array(Image.open(mask_path).convert("L")) > 127
    else:
        m = np.array(img)[..., 3] > 127
    rgb = np.array(img.convert("RGB")).astype(float)
    rgb[~m] *= 0.35
    inp = Image.fromarray(rgb.astype(np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) and m.mean() < 0.2:  # small object: crop around the mask so it is visible
        cx, cy, h = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, max(np.ptp(xs), np.ptp(ys)) * 1.4 + 40
        inp = inp.crop((int(cx - h / 2), int(cy - h / 2), int(cx + h / 2), int(cy + h / 2)))
        inp = inp.resize((T, T))
    inp.thumbnail((T * 2, T))
    W = inp.width + 4 * T
    sheet = Image.new("RGB", (W, T + 24), "white")
    sheet.paste(inp, (0, (T - inp.height) // 2))
    for i, v in enumerate(views):
        sheet.paste(v, (inp.width + i * T, 0))
    d = ImageDraw.Draw(sheet)
    d.text((6, T + 6), "input RGB crop (outside mask dimmed)", fill="black")
    for i, az in enumerate((0, 90, 180, 270)):
        d.text((inp.width + i * T + 6, T + 6), f"predicted mesh, azimuth {az} deg", fill="black")
    sheet.save(out, quality=90)
    print("saved", out, "verts", len(mesh.vertices), "faces", len(mesh.faces),
          "watertight", mesh.is_watertight)


if __name__ == "__main__":
    main(*sys.argv[1:5])
