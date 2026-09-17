"""Export only RGB images from the official EgoHOS demo archive; never labels."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile
from PIL import Image, ImageDraw, ImageOps


def allowed_member(name):
    p = PurePosixPath(name)
    return len(p.parts) == 3 and p.parts[:2] == ('testimages', 'images') and p.suffix.lower() in ('.jpg', '.png') and '..' not in p.parts


def read_rgb(z, name):
    if not allowed_member(name):
        raise ValueError('Forbidden non-RGB member')
    info = z.getinfo(name)
    if stat.S_ISLNK(info.external_attr >> 16) or info.file_size > 30_000_000:
        raise ValueError('Invalid RGB member')
    data = z.read(name)
    im = Image.open(io.BytesIO(data)); im.load()
    if im.mode not in ('RGB', 'RGBA'):
        raise ValueError('Not a color input image')
    return im.convert('RGB'), hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False); rows = []; tiles = []
    with zipfile.ZipFile(a.archive) as z:
        names = sorted(n for n in z.namelist() if allowed_member(n))
        if not names: raise ValueError('No allowed RGB images')
        for i, name in enumerate(names):
            im, digest = read_rgb(z, name); output = f'{i:06d}.png'; im.save(a.output/output)
            tile = Image.new('RGB', (320, 220), '#151b25')
            tile.paste(ImageOps.contain(im, (320, 190)), (0, 30))
            ImageDraw.Draw(tile).text((5, 5), f'{i:02d} '+Path(name).stem[:38], fill='white')
            tiles.append(tile); rows.append({'image':output, 'source_rgb_member':name, 'rgb_sha256':digest})
    preview = Image.new('RGB', (1280, 220*((len(tiles)+3)//4)), '#151b25')
    for i, tile in enumerate(tiles): preview.paste(tile, ((i%4)*320, (i//4)*220))
    preview.save(a.output/'input_preview.png')
    manifest = {'protocol':'RGB_ONLY_ZERO_SHOT_V1', 'dataset':'EgoHOS official demo collection',
        'source':'https://github.com/owenzlz/EgoHOS/blob/main/download_testimages.sh',
        'archive_sha256':hashlib.sha256(a.archive.read_bytes()).hexdigest(),
        'sampling':'all allowed RGB images, sorted before inference',
        'read_member_allowlist':'testimages/images/*.{png,jpg} direct regular files only',
        'annotation_payloads_read':False, 'camera_parameters_used':False, 'metric_scale_known':False,
        'limitations':'Public mixed-origin demo sample, not a representative independent benchmark; no sequence timing.',
        'frames':rows}
    (a.output/'rgb_manifest.json').write_text(json.dumps(manifest, indent=2)); print(json.dumps(manifest, indent=2))


if __name__ == '__main__': main()
