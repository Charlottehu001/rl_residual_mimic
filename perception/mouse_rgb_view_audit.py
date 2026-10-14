"""Uniform RGB-only view review; no annotations, detection or reconstruction."""
import hashlib
import json
import argparse
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path('artifacts/rgb_only/hot3d_long_v1/P0001_10a27bf7/raw_v1')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--details', action='store_true')
    parser.add_argument('--freeze-reference', action='store_true')
    args = parser.parse_args()
    src = ROOT / 'mouse_input'
    out = ROOT / 'rgb_view_audit_v1'
    if args.freeze_reference:
        target = ROOT / 'object_input_close_v1'
        target.mkdir(exist_ok=False)
        manifest = json.loads((src / 'rgb_manifest.json').read_text())
        row = manifest['frames'][120]
        path = src / row['image']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['input_sha256']
        shutil.copyfile(path, target / row['image'])
        manifest.update(frames=[row], sequence_contiguous=False,
                        sampling='frame120 fixed after RGB-only visual review, before this inference',
                        object_prompt='a computer mouse.',
                        selection='assistant selected clearer top view; visible hand occlusion retained; exploratory follow-up to failed frame0/30 meshes')
        (target / 'rgb_manifest.json').write_text(json.dumps(manifest, indent=2))
        print(target)
        return
    if args.details:
        details(src, out)
        return
    out.mkdir(exist_ok=False)
    manifest = json.loads((src / 'rgb_manifest.json').read_text())
    indices = list(range(0, 180, 15))
    board = Image.new('RGB', (1600, 1320), '#14202e')
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 21)
    rows = []
    for j, i in enumerate(indices):
        row = manifest['frames'][i]
        path = src / row['image']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['input_sha256']
        im = Image.open(path).convert('RGB')
        x, y = (j % 4) * 400, (j // 4) * 440
        board.paste(ImageOps.contain(im, (400, 400)), (x, y + 40))
        draw.text((x + 6, y + 5), f"帧{i} · {row['source_time_seconds']:.2f}秒", font=font, fill='white')
        rows.append(row)
    board.save(out / 'uniform_rgb.jpg', quality=94)
    (out / 'audit.json').write_text(json.dumps({
        'source': str(src), 'sampling': 'every 15th frame of existing fixed 180-frame RGB window',
        'frames': rows, 'gt_used': False, 'new_model_inference': False,
        'purpose': 'manual RGB review of apparent size, occlusion and view diversity; not accuracy evaluation'
    }, ensure_ascii=False, indent=2))
    print(out / 'uniform_rgb.jpg')


def details(src, out):
    # Assistant-selected RGB crops for visual inspection only, never model boxes.
    selections = [(0, (620, 680, 800, 860), '桌面：完整外轮廓，但物体小'),
                  (90, (600, 860, 940, 1200), '持物：底面线索，手指挡边缘'),
                  (120, (470, 800, 850, 1180), '持物：顶面较大，手掌挡边缘')]
    board = Image.new('RGB', (1440, 560), '#14202e')
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 21)
    manifest = json.loads((src / 'rgb_manifest.json').read_text())
    rows = []
    for j, (i, box, note) in enumerate(selections):
        row = manifest['frames'][i]
        p = src / row['image']
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row['input_sha256']
        im = Image.open(p).convert('RGB').crop(box).resize((460, 460))
        board.paste(im, (j * 480 + 10, 70))
        draw.text((j * 480 + 10, 5), f"帧{i} · {row['source_time_seconds']:.2f}秒", font=font, fill='white')
        draw.text((j * 480 + 10, 35), note, font=font, fill='white')
        rows.append(dict(frame=i, box=box, note=note, input_sha256=row['input_sha256']))
    board.save(out / 'rgb_details.jpg', quality=95)
    (out / 'manual_inspection_crops.json').write_text(json.dumps({
        'purpose': 'display-only assistant-selected RGB crops, not inference inputs',
        'gt_used': False, 'rows': rows}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
