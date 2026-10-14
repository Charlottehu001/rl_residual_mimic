"""Exploratory class-free grid SAM candidates; not an object identity tracker."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from transformers import SamModel, SamProcessor

ROOT = Path('artifacts/rgb_only/contact_cylinder_v1')
OUT = ROOT / 'category_free_v1'
REV = '70c1a07f894ebb5b307fd9eaaee97b9dfc16068f'
MODEL = Path('tools/rgb_models/huggingface/models--facebook--sam-vit-base/snapshots') / REV
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rank_mask(mask, boxes, width, height):
    """Hand proximity heuristic only; no side or class preference."""
    ys, xs = np.where(mask)
    if not len(xs):
        return 0., 0., 1.
    h, w = mask.shape
    best, overlap = 0., 0.
    for box in boxes:
        b = np.array(box) * [w / width, h / height, w / width, h / height]
        dx = np.maximum(np.maximum(b[0] - xs, xs - b[2]), 0)
        dy = np.maximum(np.maximum(b[1] - ys, ys - b[3]), 0)
        distance = float(np.min(np.hypot(dx, dy))) / max(h, w)
        best = max(best, float(np.exp(-distance / .08)))
        inside = (xs >= b[0]) & (xs <= b[2]) & (ys >= b[1]) & (ys <= b[3])
        overlap = max(overlap, float(inside.mean()))
    return best * (1 - overlap), best, overlap

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--frames', type=int, nargs='+', default=[0])
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest_path = ROOT / 'input/rgb_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    locator_path = ROOT / 'locator/report.json'
    locator = json.loads(locator_path.read_text())
    assert manifest['annotation_payloads_read'] is False
    assert locator['gt_inputs_used'] is False and locator['manifest_sha256'] == sha(manifest_path)
    protocol = dict(model='facebook/sam-vit-base', revision=REV, grid_side=24,
                    quality_threshold=.88, stability_threshold=.90, min_area_fraction=.0005,
                    max_area_fraction=.35, mask_iou_dedup=.8, manual_prompts=False,
                    category_text=False, manual_active_hand=False, network_finetuned=False,
                    gt_inputs_used=False, source_clip_manually_selected=True,
                    pretraining_overlap='unknown', hand_predictions_sha256=sha(locator_path),
                    implementation='Custom fixed point grid using cached Transformers SAM; automatic image-coordinate prompts.',
                    ranking='distance to either predicted hand box, penalize region fraction inside hand box; not contact probability',
                    limitation='Candidate generation only; no temporal identity, motion or 3D contact inference.')
    OUT.mkdir(exist_ok=True)
    if (OUT / 'protocol.json').exists():
        assert json.loads((OUT / 'protocol.json').read_text()) == protocol
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    processor = SamProcessor.from_pretrained(MODEL, local_files_only=True)
    model = SamModel.from_pretrained(MODEL, local_files_only=True).cuda().eval().requires_grad_(False)
    font = ImageFont.truetype(FONT, 19)
    for index in args.frames:
        row = manifest['frames'][index]
        assert row['image'] == f'{index:06d}.png'
        path = ROOT / 'input' / row['image']
        assert not path.is_symlink() and sha(path) == row['input_sha256']
        handrow = locator['frames'][index]
        assert handrow['image'] == row['image'] and handrow['input_sha256'] == row['input_sha256']
        target = OUT / f'{index:06d}'
        target.mkdir(exist_ok=False)
        im = Image.open(path).convert('RGB')
        width, height = im.size
        boxes = [r['predicted_box'] for r in handrow['hands']]
        grid = np.array([[(x + .5) * width / 24, (y + .5) * height / 24] for y in range(24) for x in range(24)])
        candidates = []
        with torch.inference_mode():
            image_inputs = processor(images=im, return_tensors='pt').to('cuda')
            embedding = model.get_image_embeddings(image_inputs.pixel_values)
            for start in range(0, len(grid), 32):
                pts = grid[start:start + 32]
                inputs = processor(images=im, input_points=pts[None, :, None, :].tolist(), return_tensors='pt').to('cuda')
                result = model(image_embeddings=embedding, input_points=inputs.input_points, multimask_output=True)
                quality = result.iou_scores[0].cpu().numpy().reshape(-1)
                logits = result.pred_masks[0].reshape(-1, 256, 256)
                for j in np.where(quality >= .88)[0]:
                    raw = logits[j]
                    stability = float((raw > 1).sum() / (raw > -1).sum().clamp(min=1))
                    if stability < .90:
                        continue
                    # SAM pads to a square; remove padding before low-resolution audit.
                    original = processor.image_processor.post_process_masks([raw[None, None].cpu()],
                        inputs.original_sizes.cpu(), inputs.reshaped_input_sizes.cpu())[0][0, 0].numpy()
                    mask = cv2.resize(original.astype(np.uint8), (352, round(height / width * 352)), interpolation=cv2.INTER_NEAREST).astype(bool)
                    area = float(mask.mean())
                    if not .0005 <= area <= .35:
                        continue
                    candidates.append(dict(mask=mask, quality=float(quality[j]), stability=stability,
                                           point=pts[j // 3].tolist(), area_fraction=area))
                print('GRID', index, start + len(pts), 'RAW', len(candidates), flush=True)
        kept = []
        for candidate in sorted(candidates, key=lambda c: -c['quality']):
            mask = candidate['mask']
            if any(np.logical_and(mask, c['mask']).sum() / np.logical_or(mask, c['mask']).sum() > .8 for c in kept):
                continue
            score, proximity, overlap = rank_mask(mask, boxes, width, height)
            candidate.update(score=score, proximity=proximity, hand_box_overlap=overlap)
            kept.append(candidate)
        kept.sort(key=lambda c: -(c['score'] * c['quality']))
        board = Image.new('RGB', (1440, 1100), '#152331')
        draw = ImageDraw.Draw(board)
        draw.text((15, 8), f'帧{index}：无类别网格分割；展示靠近任一预测手的前8个候选', font=font, fill='white')
        draw.text((15, 35), '不是自动目标身份结论；红框=预测手框。旧文字检测/物体掩码未读取。', font=font, fill='#ffda8a')
        rgb = np.asarray(im)
        rows = []
        for rank, c in enumerate(kept):
            mask = c.pop('mask')
            mp = target / f'candidate_{rank:03d}.png'
            Image.fromarray(mask.astype(np.uint8) * 255).save(mp)
            rows.append(dict(rank=rank, mask=mp.name, mask_sha256=sha(mp), **c))
            if rank >= 8:
                continue
            full = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
            overlay = rgb.copy()
            overlay[full] = (.45 * rgb[full] + .55 * np.array([0, 255, 130])).astype(np.uint8)
            tile = Image.fromarray(overlay)
            td = ImageDraw.Draw(tile)
            for b in boxes:
                td.rectangle(b, outline='#ff4444', width=5)
            tile = ImageOps.contain(tile, (350, 440))
            x, y = rank % 4 * 360, 75 + rank // 4 * 510
            board.paste(tile, (x, y + 42))
            draw.text((x + 5, y), f'候选{rank} 接近分{c["score"]:.2f}', font=font, fill='white')
        board.save(target / 'candidates.jpg', quality=92)
        (target / 'report.json').write_text(json.dumps(dict(frame=index, rgb_sha256=sha(path),
            candidates=rows, candidate_count=len(rows), selected_target=None), indent=2))
        print('FRAME_COMPLETE', index, len(rows), flush=True)

if __name__ == '__main__':
    main()
