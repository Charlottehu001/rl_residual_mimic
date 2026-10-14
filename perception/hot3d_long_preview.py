"""Download one authorized RGB preview without exposing signed URLs or reading GT."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import av
from PIL import Image, ImageDraw, ImageOps
from perception.grasp_candidate_review import f, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--links', type=Path, required=True)
    p.add_argument('--sequence', default='P0003_c701bd11')
    a = p.parse_args()
    data = json.loads(a.links.read_text())
    if a.sequence not in data['sequences'] or Path(a.sequence).name != a.sequence:
        raise ValueError('Invalid sequence')
    item = data['sequences'][a.sequence]['video_main_rgb']
    size = int(item['file_size_bytes'])
    if not 0 < size <= 512 * 1024**2:
        raise ValueError('Preview exceeds 512 MiB limit')
    out = Path('artifacts/rgb_only/hot3d_long_v1') / a.sequence
    out.mkdir(parents=True, exist_ok=True)
    video = out / 'official_rgb_preview.mp4'
    if not video.exists():
        part = out / 'official_rgb_preview.mp4.partial'
        try:
            with urllib.request.urlopen(item['download_url'], timeout=30) as r, part.open('wb') as w:
                count = 0
                while chunk := r.read(1024**2):
                    count += len(chunk)
                    if count > size:
                        raise ValueError('Size exceeded')
                    w.write(chunk)
            if count != size or hashlib.sha1(part.read_bytes()).hexdigest() != item['sha1sum']:
                raise ValueError('Checksum or length mismatch')
            part.rename(video)
        except Exception as e:
            # Exceptions may contain signed URLs; never print their messages.
            raise SystemExit('Preview download failed: ' + type(e).__name__) from None
    if video.stat().st_size != size or hashlib.sha1(video.read_bytes()).hexdigest() != item['sha1sum']:
        raise ValueError('Existing preview failed verification')
    print('DOWNLOAD_VERIFIED', a.sequence, size, flush=True)
    rows = []
    with av.open(str(video)) as c:
        stream = c.streams.video[0]
        duration = float(stream.duration * stream.time_base)
        fps = float(stream.average_rate)
        # Uniform RGB-only coverage fixed before viewing model outputs.
        for i in range(30):
            t = duration * i / 30
            c.seek(int(t / stream.time_base), stream=stream)
            for frame in c.decode(stream):
                if frame.time is not None and frame.time >= t:
                    im = ImageOps.contain(frame.to_image().convert('RGB'), (960,960))
                    path = out / f'rgb_{i:03d}.jpg'
                    im.save(path, quality=95)
                    rows.append({'image': path.name, 'source_time_s': float(frame.time),
                                 'sha256': sha(path), 'requested_time_s': t})
                    break
    if len(rows) != 30:
        raise ValueError('Incomplete screening')
    for start in (0, 15):
        board = Image.new('RGB', (1440, 5*350), '#14202e')
        draw = ImageDraw.Draw(board)
        for j, row in enumerate(rows[start:start+15]):
            x, y = j % 3 * 480, j // 3 * 350
            im = ImageOps.contain(Image.open(out/row['image']), (470,300))
            board.paste(im, (x+(480-im.width)//2,y+40))
            draw.text((x+8,y+5), f"{a.sequence} | {row['source_time_s']:.2f}s", font=f(20), fill='white')
        board.save(out/f'timeline_{start:03d}.jpg', quality=93)
    report = {'sequence': a.sequence, 'data_group': 'video_main_rgb',
              'source': 'user-supplied authorized HOT3D Aria download manifest',
              'release': data['sequence_config'].get('release'),
              'preview_not_original_vrs': True, 'sha1_verified': item['sha1sum'],
              'video_bytes': size, 'duration_s': duration, 'fps': fps,
              'gt_payloads_read': False, 'camera_parameters_used': False,
              'sampling': '30 uniformly spaced RGB frames; not continuous action verification',
              'sequence_selection': 'official tutorial example, before visual screening',
              'frames': rows}
    (out/'rgb_manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print('RGB_SCREEN_READY', str(out), 'duration_s', duration, flush=True)


if __name__ == '__main__':
    main()
