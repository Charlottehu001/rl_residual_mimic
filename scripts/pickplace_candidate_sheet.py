"""Contact sheet of RGB frames for screened pick-move-place windows (one row each).

Columns: last free-standing frame before pick, 1/4, 1/2, 3/4 of handling, first free-standing frame after place. Aria RGB
camera 214-1, rotated upright. Shows only images; used to judge visibility.

usage: python pickplace_candidate_sheet.py SCREEN_JSON TAR_DIR OUT_DIR
"""
import io
import json
import os
import sys
import tarfile

from PIL import Image, ImageDraw

NAMES = {"10": "can_soup", "17": "carton_milk", "13": "bottle_mustard", "21": "food_vegetables"}
T = 240


def frame(tar_dir, run, i):
    clip, local = run[i // 150], i % 150
    with tarfile.open(f"{tar_dir}/clip-{clip:06d}.tar") as tar:
        im = Image.open(io.BytesIO(tar.extractfile(f"{local:06d}.image_214-1.jpg").read()))
        return im.rotate(-90, expand=True).convert("RGB").resize((T, T))


def main(screen, tar_dir, out):
    r = json.load(open(screen))
    os.makedirs(out, exist_ok=True)
    seen, rows = set(), {}
    for k, v in r.items():
        if not v["ok"]:
            continue
        oid = k.split(":")[0]
        key = (oid, tuple(v["run"]), v["move_start"])
        if key in seen:
            continue
        seen.add(key)
        a, b, n = v["move_start"], v["move_end"], 150 * len(v["run"])
        idx = [a + (b - a) * q // 4 for q in range(5)]
        row = Image.new("RGB", (5 * T, T + 20), "white")
        for j, i in enumerate(idx):
            row.paste(frame(tar_dir, v["run"], i), (j * T, 20))
        ImageDraw.Draw(row).text((4, 4), f"{NAMES[oid]}  clips {v['run']}  free frames {a} -> {b}  {v['active_hand']} hand  moved {v['disp_m']:.2f} m", fill="black")
        rows.setdefault(oid, []).append(row)
    for oid, rs in rows.items():
        sheet = Image.new("RGB", (5 * T, len(rs) * (T + 20)), "white")
        for j, row in enumerate(rs):
            sheet.paste(row, (0, j * (T + 20)))
        sheet.save(f"{out}/{NAMES[oid]}.jpg", quality=85)
        print(NAMES[oid], len(rs))


if __name__ == "__main__":
    main(*sys.argv[1:])
