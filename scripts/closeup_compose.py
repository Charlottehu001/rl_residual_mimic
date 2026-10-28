"""Side-by-side base | residual tiles from two grid16.mp4 (same seed => same perturbation per tile), with labels.
usage: python scripts/closeup_compose.py DIR TILE[,TILE...] OUT.mp4   (DIR has base/ and res/ with grid16.mp4 + per_env.json)"""
import json, sys
import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

d, tiles, out = sys.argv[1], [int(t) for t in sys.argv[2].split(',')], sys.argv[3]
LAB = dict(zip(('base', 'res'), (sys.argv[4].split(',') if len(sys.argv) > 4 else ['底座 B1-se2r', '残差 SAC-11'])))
F = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 15)
pe = {k: json.load(open(f'{d}/{k}/per_env.json')) for k in ('base', 'res')}
rd = {k: iio.get_reader(f'{d}/{k}/grid16.mp4') for k in ('base', 'res')}
w = iio.get_writer(out, fps=20, codec='libx264', macro_block_size=1)
for fb, fr in zip(rd['base'], rd['res']):
    rows = []
    for t in tiles:
        r, c = divmod(t, 4)
        pair = []
        for k, f in (('base', fb), ('res', fr)):
            im = Image.fromarray(f[r * 240:(r + 1) * 240, c * 320:(c + 1) * 320]).resize((480, 360))
            e = pe[k][t]; ok = e['success']
            lab = f"{LAB[k]}  #{t}  {'成功' if ok else '失败'}"
            if not ok:
                bad = [x[6:] for x, v in e.items() if x.startswith('check_') and not v]
                lab += ': ' + ', '.join(bad[:2])
            dr = ImageDraw.Draw(im); dr.rectangle([0, 0, 480, 24], fill=(20, 20, 20)); dr.text((6, 3), lab, font=F, fill=(120, 220, 120) if ok else (255, 130, 110))
            pair.append(np.asarray(im))
        rows.append(np.concatenate([pair[0], np.full((360, 6, 3), 255, np.uint8), pair[1]], 1))
    w.append_data(np.concatenate(rows, 0))
w.close(); print('saved', out)
