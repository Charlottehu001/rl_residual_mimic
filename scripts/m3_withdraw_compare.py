"""Withdraw-phase comparison strip: two eval runs (same env tile), frames at close / after_release / withdraw 30% / 60% / observe_clear.

usage (tools/hand_mesh_env or system python with PIL): python scripts/m3_withdraw_compare.py RUN_A LABEL_A RUN_B LABEL_B NOMINAL_DIR OUT.jpg [ENV]
Phase times are read from NOMINAL_DIR/nominal.npz (both runs must share the phase schedule).
"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FF = '/home/jiajia/miniconda3/envs/isaaclab/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
COLS = [('close', 0.95, '闭合'), ('after_release', 0.9, '松开后'), ('withdraw', 0.3, '撤离 30%'), ('withdraw', 0.6, '撤离 60%'), ('observe_clear', 0.8, '撤离后')]


def main(run_a, lab_a, run_b, lab_b, nom, out, env=5):
    env = int(env); r, c = divmod(env, 4)
    d = np.load(Path(nom) / 'nominal.npz'); names = json.load(open(Path(nom) / 'meta.json'))['phases']
    f = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 20); fb = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 24)
    W, H = 320, 240; LW = 330; img = Image.new("RGB", (W * len(COLS) + LW, H * 2), (255, 255, 255)); tmp = Path(tempfile.mkdtemp())
    for row, (run, lab) in enumerate([(run_a, lab_a), (run_b, lab_b)]):
        s = json.load(open(Path(run) / 'summary.json')); e = json.load(open(Path(run) / 'per_env.json'))[env]
        dr = ImageDraw.Draw(img)
        for k, line in enumerate(lab.split('\n') + [f'成功 {int(round(s["success_rate"] * s["num_envs"]))}/{s["num_envs"]}', f'此环境撤离指力 {e["withdraw_finger_force_max_N"]:.1f} N']):
            dr.text((8, row * H + 20 + 30 * k), line, fill=(0, 0, 0), font=fb if k == 0 else f)
        for i, (ph, frac, lab_c) in enumerate(COLS):
            t = d['time_s'][d['phase_id'] == names.index(ph)]; ts = float(t[0] + frac * (t[-1] - t[0])); p = tmp / f'{row}_{i}.png'
            subprocess.run([FF, '-loglevel', 'error', '-y', '-ss', f'{ts:.2f}', '-i', str(Path(run) / 'grid16.mp4'), '-frames:v', '1', str(p)], check=True)
            im = Image.open(p); w, h = im.size; im = im.crop((c * w // 4, r * h // 4, (c + 1) * w // 4, (r + 1) * h // 4)).resize((W, H))
            di = ImageDraw.Draw(im); di.rectangle((0, 0, 170, 30), fill=(0, 0, 0)); di.text((6, 3), f'{ts:.1f}s {lab_c}', fill=(255, 255, 255), font=f)
            img.paste(im, (LW + i * W, row * H))
    img.save(out, quality=90); print(out)


if __name__ == '__main__':
    main(*sys.argv[1:])
