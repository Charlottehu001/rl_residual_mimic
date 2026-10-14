"""Audit saved RGB preprocessing, without new inference or annotation inputs."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import PIL.Image
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path('artifacts/rgb_only/contact_cylinder_v1')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    out = ROOT / 'input_audit_v1'
    out.mkdir(exist_ok=False)
    report = json.loads((ROOT / 'mesh_frame0/report.json').read_text())
    source = ROOT / 'object_segmentation/000000_rgba.png'
    assert report['gt_inputs_used'] is False
    assert str(source) == report['input_rgba'] and sha(source) == report['input_sha256']
    seg = ROOT / 'object_segmentation/report.json'
    assert sha(seg) == report['segmentation_report_sha256']
    row = json.loads(seg.read_text())['frames'][0]
    rgb = Image.open(ROOT / 'input/000000.png').convert('RGB')
    crop = rgb.crop(row['crop_xyxy'])
    rgba = Image.open(source).convert('RGBA')
    a = np.array(rgba)
    rgb_preserved = bool(np.array_equal(np.array(crop)[a[:,:,3] > 0], a[:,:,:3][a[:,:,3] > 0]))
    # Execute only the author's self-contained preprocessing function, with
    # no imports of network code, data loaders, weights, or annotations.
    utils = Path('tools/TripoSR/tsr/utils.py')
    tree = ast.parse(utils.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'resize_foreground')
    ns = {'np': np, 'PIL': __import__('PIL')}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(utils), 'exec'), ns)
    padded = ns['resize_foreground'](rgba, .85)
    arr = np.array(padded).astype(np.float32) / 255
    expected = (255 * (arr[:,:,:3] * arr[:,:,3:4] + .5 * (1-arr[:,:,3:4]))).astype(np.uint8)
    saved = np.array(Image.open(ROOT / 'mesh_frame0/model_input.png').convert('RGB'))
    assert expected.shape == saved.shape
    delta = int(np.abs(expected.astype(int)-saved.astype(int)).max())
    ys,xs = np.where(a[:,:,3]>0)
    result = dict(gt_inputs_used=False,network_inference_run=False,
                  source_sha256=sha(source),author_utils_sha256=sha(utils),
                  source_rgb_preserved_inside_mask=rgb_preserved,
                  expected_saved_max_pixel_difference=delta,
                  rgba_size=list(rgba.size),model_input_size=list(padded.size),
                  foreground_bbox_inclusive=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())],
                  anisotropic_resize_in_preprocessing=False,
                  author_max_bound_excluded=True,
                  limitations=['Author slicing excludes maximal x/y pixel; reproduced exactly.',
                               'Pixel consistency does not establish correct segmentation or 3D geometry.',
                               'No source camera calibration, metric scale or contact validation.'])
    assert rgb_preserved and delta == 0
    fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font=ImageFont.truetype(fontpath,21)
    board=Image.new('RGB',(1440,620),'#172230');d=ImageDraw.Draw(board)
    panels=[('Actual RGB crop',crop),('Predicted cutout',rgba),('Saved model input',Image.fromarray(saved))]
    for i,(label,im) in enumerate(panels):
        d.text((i*480+20,20),label,font=font,fill='white')
        tile=Image.new('RGBA',im.size,(128,128,128,255));tile.alpha_composite(im.convert('RGBA'))
        tile=ImageOps.contain(tile.convert('RGB'),(440,440))
        board.paste(tile,(i*480+(480-tile.width)//2,70+(440-tile.height)//2))
    d.text((20,530),'Visible RGB pixels preserved: YES | Author preprocessing reproduced: max difference 0',font=font,fill='#9ee7c6')
    d.text((20,565),'No width/height stretching here. This does NOT validate hidden shape or depth.',font=font,fill='#ffda8b')
    board.save(out/'comparison.jpg',quality=94)
    (out/'report.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))

if __name__ == '__main__':
    main()
