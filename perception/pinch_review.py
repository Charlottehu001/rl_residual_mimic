"""Synchronized real RGB, predicted fingertips and gap curves; no robot execution."""
import argparse
import io
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from perception.mint_rgb_review import overlay
from perception.pinch_diagnostics import BENCH, OUT, METHODS, extract

FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FONT = ImageFont.truetype(FONT_PATH, 21)
SMALL = ImageFont.truetype(FONT_PATH, 17)
TITLE = ImageFont.truetype(FONT_PATH, 26)
COLORS = {'wilor': '#ffbc54', 'hawor': '#71dc94', 'mint': '#c79cff'}
REASONS = {'missing': '无该侧手输出', 'ambiguous_side': '左右身份冲突',
           'tips_outside_image': '预测指尖在画外', 'behind_camera': '预测在相机后方',
           'invalid_geometry': '网格数值无效', 'degenerate_geometry': '网格大小无效'}


def curves(result):
    return {m: np.array([[np.nan if r['relative_gap'] is None else r['relative_gap']
                         for r in frame] for frame in result['records'][m]]) for m in METHODS}


def chart(result, destination):
    fp = FontProperties(fname=FONT_PATH, size=10)
    data = curves(result)
    fig, axes = plt.subplots(1, 2, figsize=(16, 2.9), dpi=100)
    fig.patch.set_facecolor('#14202e')
    for s, ax in enumerate(axes):
        ax.set_facecolor('#14202e')
        for m in METHODS:
            ax.plot(np.arange(150), data[m][:, s], label=m, color=COLORS[m], lw=1.8)
        ax.set_xlim(0, 149)
        ax.set_ylim(bottom=0)
        ax.set_title(('左手' if s == 0 else '右手') + '：三维两指距离 ÷ 手半径',
                     fontproperties=fp, color='white')
        ax.set_xlabel('帧编号（视频中第几张画面）；空白不等于闭合', fontproperties=fp, color='white')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_color('#8da0af')
        ax.grid(alpha=.2)
        ax.legend(ncol=3, fontsize=9, loc='upper right')
    fig.subplots_adjust(left=.045, right=.985, top=.86, bottom=.22, wspace=.16)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor=fig.get_facecolor())
    buf.seek(0)
    image = Image.open(buf).convert('RGB')
    positions = [(ax.get_position().x0 * 1600, ax.get_position().width * 1600,
                  (1 - ax.get_position().y1) * 290, (1 - ax.get_position().y0) * 290) for ax in axes]
    plt.close(fig)
    image.save(destination / 'gap_curves.png')
    return image, positions


def project(v, K):
    q = v @ K.T
    valid = (q[:, 2] > 0) & np.isfinite(q).all(1)
    return q[valid, :2] / q[valid, 2:], valid


def crop_for_side(frame_meshes, side, width, height):
    points = []
    for v, handedness, K, _ in frame_meshes:
        ids = np.flatnonzero(handedness == side)
        if len(ids) != 1:
            continue
        uv, valid = project(v[ids[0]], K)
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)]
        if len(uv):
            points.append(uv)
    if not points:
        return (0, 0, width, height)
    xy = np.concatenate(points)
    lo, hi = xy.min(0), xy.max(0)
    center = (lo + hi) / 2
    size = max(float(max(hi - lo)) * 1.3, 40)
    lo = np.maximum(0, center - size / 2).astype(int)
    hi = np.minimum([width, height], center + size / 2).astype(int)
    return tuple([*lo, *hi])


def predicted_picture(im, geom, rows):
    v, side, K, faces = geom
    pic = overlay(im, v, faces, K) if len(v) else im.copy()
    draw = ImageDraw.Draw(pic)
    radius = max(5, im.width // 160)
    font = ImageFont.truetype(FONT_PATH, max(20, im.width // 42))
    for r in rows:
        if r['tip_uv'] is None:
            continue
        uv = np.asarray(r['tip_uv'])
        if r['trace_valid']:
            draw.line([tuple(x) for x in uv], fill='white', width=max(2, radius // 3))
        for xy, color, text in zip(uv, ['#ffb347', '#00e8ff'], ['T', 'I']):
            x, y = xy
            if not (0 <= x < im.width and 0 <= y < im.height):
                continue
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline='black', width=2)
            draw.text((x+radius+2, y-radius), text, font=font, fill=color, stroke_width=2, stroke_fill='black')
    return pic


def paste_tile(board, pic, x, y, title, subtitle=None, color='white'):
    draw = ImageDraw.Draw(board)
    draw.text((x+9, y+2), title, font=FONT, fill=color)
    top = 33
    if subtitle:
        draw.text((x+9, y+29), subtitle, font=SMALL, fill='#d2dbe2')
        top = 55
    tile = ImageOps.contain(pic, (390, 278-top))
    board.paste(tile, (x+(400-tile.width)//2, y+top+(278-top-tile.height)//2))


def render_frame(result, geometry, index, chart_image, chart_positions):
    src = BENCH / 'expanded_v1/inputs' / result['example']
    with Image.open(src / f'{index:06d}.png') as f:
        im = f.convert('RGB')
    rows = {m: result['records'][m][index] for m in METHODS}
    pics = [im] + [predicted_picture(im, geometry[m][index], rows[m]) for m in METHODS]
    board = Image.new('RGB', (1600, 1280), '#14202e')
    draw = ImageDraw.Draw(board)
    draw.text((12, 7), f"指尖开合诊断 | {result['example']} | 第 {index} / 149 帧", font=TITLE, fill='white')
    draw.text((12, 44), '橙点 T＝拇指尖；蓝点 I＝食指尖。点、手表面、曲线均为预测；不是接触或夹爪命令。', font=FONT, fill='#d2dbe2')
    labels = ['原始彩色画面', 'WiLoR', 'HaWoR', 'MINT']
    for n, (pic, label) in enumerate(zip(pics, labels)):
        suffix = ''
        if n and result['provenance'][METHODS[n-1]]['labels_reviewed']:
            suffix = '（已复查左右标签）'
        paste_tile(board, pic, n*400, 80, label + suffix)
    for s, y in [(0, 365), (1, 650)]:
        side_name = '左手' if s == 0 else '右手'
        roi = crop_for_side([geometry[m][index] for m in METHODS], s, im.width, im.height)
        for n, pic in enumerate(pics):
            if n == 0:
                subtitle = '相同裁剪区域；只用于显示'
            else:
                r = rows[METHODS[n-1]][s]
                subtitle = f"相对两指距离 {r['relative_gap']:.3f}" if r['trace_valid'] else '曲线留空：' + REASONS[r['reason']]
            paste_tile(board, pic.crop(roi), n*400, y, side_name + '放大 | ' + labels[n], subtitle,
                       'white' if n == 0 else COLORS[METHODS[n-1]])
    current_chart = chart_image.copy()
    d = ImageDraw.Draw(current_chart)
    for start, span, top, bottom in chart_positions:
        x = start + index / 149 * span
        d.line((x, top, x, bottom), fill='white', width=2)
    board.paste(current_chart, (0, 940))
    draw.text((12, 1238), '白竖线＝当前帧。曲线向下表示预测相对间距变小；不能直接判定抓住物体。没有补帧或平滑。', font=FONT, fill='white')
    return board


def run(example, still_only=False):
    result, geometry = extract(example)
    dest = OUT / example
    base, positions = chart(result, dest)
    first = render_frame(result, geometry, 99, base, positions)
    first.save(dest / '000099.png')
    print('STILL_READY', dest / '000099.png', flush=True)
    if still_only:
        return
    with imageio.get_writer(dest / 'synchronized.mp4', fps=result['playback_fps'],
                            codec='libx264', macro_block_size=1, quality=8) as writer:
        for i in range(150):
            frame = first if i == 99 else render_frame(result, geometry, i, base, positions)
            writer.append_data(np.asarray(frame))
            if i in [0, 25, 49, 75, 124, 139, 149]:
                frame.save(dest / f'{i:06d}.png')
    with imageio.get_reader(dest / 'synchronized.mp4') as video:
        count = video.count_frames()
        assert count == 150
        # Decode the first, middle and last frames, not only container metadata.
        for i in [0, 75, 149]:
            assert video.get_data(i).shape[:2] == (1280, 1600)
    (dest / 'complete.json').write_text(json.dumps({'verified_video_frames': count,
        'image_size': [1600, 1280], 'ground_truth_used': False, 'robot_commands': False,
        'crop_source': 'union of RGB-predicted projected hand meshes; display only',
        'selection': 'fixed existing examples; frame 99 reused for teaching; no claim of representative accuracy'}, indent=2))
    print('VIDEO_READY', dest / 'synchronized.mp4', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--example', default='epic_P03_02')
    p.add_argument('--still-only', action='store_true')
    args = p.parse_args()
    run(args.example, args.still_only)
