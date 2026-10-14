"""Display fixed raw RGB samples for an explicitly qualitative task-suitability review."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from perception.expanded_summary import names
from perception.hand_benchmark import load_inputs
from perception.pinch_diagnostics import BENCH, digest

OUT = BENCH / 'single_gripper_v1'
FRAMES = [0, 49, 99, 149]
FONT = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 20)


def main():
    OUT.mkdir(exist_ok=True)
    records = []
    for dataset in ['hot3d', 'oakink2', 'epic']:
        board = Image.new('RGB', (1600, 1450), '#14202e')
        draw = ImageDraw.Draw(board)
        draw.text((10, 8), '原始彩色画面选例：寻找单手拿起物体；不读取动作、物体或姿态标注', font=FONT, fill='white')
        examples = [n for n in names() if n.startswith(dataset + '_')]
        for row, example in enumerate(examples):
            src = BENCH / 'expanded_v1/inputs' / example
            manifest = load_inputs(src)
            for col, i in enumerate(FRAMES):
                path = src / manifest['frames'][i]['image']
                assert digest(path) == manifest['frames'][i]['input_sha256']
                with Image.open(path) as im:
                    tile = ImageOps.contain(im.convert('RGB'), (390, 235))
                x, y = col * 400, row * 280 + 45
                board.paste(tile, (x + (400 - tile.width) // 2, y + 35))
                draw.text((x+5, y+3), f'{example} | {i}', font=FONT, fill='white')
            records.append({'example': example, 'preview_frames': FRAMES,
                            'rgb_manifest_sha256': digest(src / 'rgb_manifest.json')})
        board.save(OUT / f'{dataset}_raw_candidates.png')
    (OUT / 'selection_protocol.json').write_text(json.dumps({
        'purpose': 'Qualitative selection of a simple single-gripper teaching case, not benchmark model ranking.',
        'criteria_before_review': ['One active manipulation hand', 'A separable rigid object',
            'Visible approach/object motion when available', 'No required second-hand stabilization, articulation, cutting or liquid handling'],
        'gt_inputs_used': False, 'selection_uses_manual_rgb_interpretation': True,
        'selection_after_existing_model_benchmark': True,
        'limitations': 'Four preview frames cannot certify a complete pickup. Inspect the consecutive video before assigning action suitability.',
        'records': records}, indent=2))
    print('RAW_CANDIDATE_SHEETS_READY', flush=True)


if __name__ == '__main__':
    main()
