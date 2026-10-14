"""RGB-only, offline visual screening of already downloaded source sequences.

Archive headers may be listed; only allowlisted RGB payloads may be decoded.
No labels, camera files, CAD, or target sizes are used.
"""
import argparse
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE = Path('artifacts/rgb_only/hand_bench/expanded_v1')
OUT = Path('artifacts/rgb_only/grasp_selection_v1')
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
CAMERA = '104422070969'


def allowed(name, dataset):
    if Path(name).is_absolute() or '..' in Path(name).parts:
        return False
    if dataset == 'hot3d':
        return re.fullmatch(r'[0-9]{6}\.image_214-1\.jpg', name) is not None
    parts = Path(name).parts
    return (len(parts) == 3 and parts[1] == CAMERA
            and re.fullmatch(r'[0-9]+\.png', parts[2]) is not None)


def decode(archive, member, dataset):
    if not member.isfile() or not allowed(member.name, dataset):
        raise ValueError('Forbidden input: ' + member.name)
    payload = archive.extractfile(member).read()
    im = Image.open(io.BytesIO(payload)).convert('RGB')
    if dataset == 'hot3d':
        im = im.transpose(Image.Transpose.ROTATE_270)
    return ImageOps.contain(im, (960, 960)), hashlib.sha256(payload).hexdigest()


def sources():
    plan = json.loads((BASE / 'curated_plan.json').read_text())
    return {
        **{'hot3d_' + n: ('hot3d', Path('tools/hot3d_data') / (n + '.tar')) for n in plan['hot3d']},
        **{f'oakink2_{i+1:02d}': ('oakink2', BASE / 'downloads' / Path(r['path']).name)
           for i, r in enumerate(plan['oakink2'])},
    }


def run(name, dataset, path, full=False, start=0, stop=None):
    dest = OUT / ('windows' if full else 'screen') / name
    if full:
        dest = dest / f'{start:06d}_{stop if stop is not None else "end"}'
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    with tarfile.open(path) as archive:
        members = sorted((m for m in archive.getmembers() if m.isfile() and allowed(m.name, dataset)), key=lambda m: m.name)
        if not members:
            raise ValueError('No allowed RGB images: ' + str(path))
        indices = list(range(start, min(stop or len(members), len(members)))) if full else np.linspace(0, len(members)-1, 20, dtype=int).tolist()
        board = Image.new('RGB', (1440, 5*310), '#14202e')
        font = ImageFont.truetype(FONT, 19)
        preview_indices = np.linspace(0, len(indices)-1, 20, dtype=int).tolist()
        writer = imageio.get_writer(dest/'rgb.mp4', fps=30, codec='libx264', macro_block_size=1) if full else None
        try:
            for j, idx in enumerate(indices):
                im, sha = decode(archive, members[idx], dataset)
                filename = f'{j:06d}.png'
                im.save(dest/filename)
                rows.append({'image': filename, 'source_rgb_member': members[idx].name, 'source_index': idx,
                             'source_sha256': sha, 'input_sha256': hashlib.sha256((dest/filename).read_bytes()).hexdigest()})
                if writer:
                    frame = ImageOps.pad(im, (960, 960), color='#14202e')
                    ImageDraw.Draw(frame).text((8,8), f'{name} | RGB index {idx} | 30fps assumed', font=font, fill='white', stroke_width=2, stroke_fill='black')
                    writer.append_data(np.asarray(frame))
                if j in preview_indices:
                    slot = preview_indices.index(j)
                    tile = ImageOps.contain(im, (350, 270))
                    x, y = slot%4*360, slot//4*310
                    board.paste(tile, (x+(360-tile.width)//2,y+36))
                    ImageDraw.Draw(board).text((x+5,y+5), f'{name.replace("hot3d_clip-", "H ")} | RGB {idx}', font=font, fill='white')
        finally:
            if writer:
                writer.close()
    board.save(dest/'timeline.jpg', quality=88)
    manifest = {'protocol':'RGB_ONLY_ZERO_SHOT_V1','dataset':dataset,'source_archive':str(path),
                'annotation_payloads_read':False,'camera_parameters_used':False,'metric_scale_known':False,
                'archive_rgb_frames':len(members),'sequence_contiguous':full,'playback_fps':30.,
                'cadence_note':'30fps presentation assumption; no timestamp or calibration JSON used',
                'selection':'uniform full-sequence screening before new inference' if not full else 'assistant visual RGB selection; exploratory, not held-out',
                'sampling':'every RGB image in selected interval' if full else '20 uniformly spaced RGB images; NOT continuous',
                'resize':'aspect preserved; image fitted to 960x960, possibly upscaled; no calibration',
                'frames':rows}
    (dest/'rgb_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({'name':name,'frames':len(rows),'archive_rgb_frames':len(members),'output':str(dest)}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['hot3d','oakink2'])
    p.add_argument('--name')
    p.add_argument('--extra-hot3d', nargs='*', default=[])
    p.add_argument('--full', action='store_true')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int)
    a = p.parse_args()
    for clip in a.extra_hot3d:
        if re.fullmatch(r'clip-[0-9]{6}', clip) is None:
            raise ValueError('Invalid clip name')
        run('hot3d_'+clip, 'hot3d', Path('tools/hot3d_data')/(clip+'.tar'), a.full, a.start, a.stop)
    if a.extra_hot3d:
        raise SystemExit(0)
    for name, (dataset,path) in sources().items():
        if (a.name is None or name == a.name) and (a.dataset is None or dataset == a.dataset):
            run(name,dataset,path,a.full,a.start,a.stop)
