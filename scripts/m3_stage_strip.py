"""Six-stage strip (env 0 tile) from a rl.m1.b0_eval grid16.mp4, phase times read from the nominal.

usage (tools/hand_mesh_env python): python scripts/m3_stage_strip.py RUN_DIR NOMINAL_DIR [ENV (0-15, tile of the 4x4 grid)]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FF = '/home/jiajia/miniconda3/envs/isaaclab/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
STAGES = [('descend', 0.9, '接近'), ('close', 0.95, '闭合'), ('hold', 0.7, '抬起保持'), ('transport', 0.5, '搬运'),
          ('release', 0.9, '松开放置'), ('observe_clear', 0.8, '撤离后')]


def main(run, nom, env=0):
    run, nom, env = Path(run), Path(nom), int(env); r, c = divmod(env, 4)
    d = np.load(nom / 'nominal.npz'); names = json.load(open(nom / 'meta.json'))['phases']
    f = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 22)
    out = Image.new('RGB', (1200, 600)); tmp = Path(tempfile.mkdtemp())
    for i, (ph, frac, lab) in enumerate(STAGES):
        t = d['time_s'][d['phase_id'] == names.index(ph)]; ts = float(t[0] + frac * (t[-1] - t[0]))
        p = tmp / f'{i}.png'
        subprocess.run([FF, '-loglevel', 'error', '-y', '-ss', f'{ts:.2f}', '-i', str(run / 'grid16.mp4'), '-frames:v', '1', str(p)], check=True)
        im = Image.open(p); w, h = im.size; im = im.crop((c * w // 4, r * h // 4, (c + 1) * w // 4, (r + 1) * h // 4)).resize((400, 300))
        dr = ImageDraw.Draw(im); dr.rectangle((0, 0, 190, 34), fill=(0, 0, 0)); dr.text((8, 4), f'{ts:.1f}s {lab}', fill=(255, 255, 255), font=f)
        out.paste(im, ((i % 3) * 400, (i // 3) * 300))
    out.save(run / f'stages_env{env}.jpg', quality=90); print(run / f'stages_env{env}.jpg')


if __name__ == '__main__':
    main(*sys.argv[1:])
