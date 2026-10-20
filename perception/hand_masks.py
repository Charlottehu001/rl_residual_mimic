"""Per-frame hand masks from RGB: WiLoR detector boxes -> SAM ViT-B box prompts -> union mask.

Used by the occlusion-aware silhouette fit of perception/track_object_6d.py (rule v2c).
No GT is read. Local weights only, no fine-tuning.

usage (repo root, tools/hand_mesh_env python, YOLO_AUTOINSTALL=false):
    python -m perception.hand_masks FRAMES_DIR FIRST LAST OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import SamModel, SamProcessor

from perception.detect_mask import snap
from perception.hand_locator_v2 import make_detector


def main(frames_dir, first, last, out):
    frames_dir, out = Path(frames_dir), Path(out); (out / "masks").mkdir(parents=True, exist_ok=True)
    det = make_detector()
    sp = snap("facebook--sam-vit-base")
    proc = SamProcessor.from_pretrained(sp, local_files_only=True)
    sam = SamModel.from_pretrained(sp, local_files_only=True).cuda().eval()
    rows = []
    for f in range(int(first), int(last) + 1):
        im = Image.open(frames_dir / f"{f:06d}.png").convert("RGB")
        r = det(np.asarray(im)[:, :, ::-1].copy(), conf=.3, iou=.5, agnostic_nms=True, imgsz=640, verbose=False, device=0)[0]
        boxes = [b[:4] for b in r.boxes.data.cpu().tolist()]
        m = np.zeros(im.size[::-1], bool)
        if boxes:
            si = proc(images=im, input_boxes=[boxes], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                p = sam(**si, multimask_output=False)
            ms = proc.image_processor.post_process_masks(p.pred_masks.cpu(), si.original_sizes.cpu(), si.reshaped_input_sizes.cpu())[0]
            m = ms[:, 0].numpy().any(0)
        Image.fromarray((m * 255).astype(np.uint8)).save(out / "masks" / f"{f:06d}.png")
        rows.append(dict(frame=f, boxes=boxes, area=int(m.sum())))
    json.dump(dict(detector="WiLoR YOLO detector (conf .3)", segmenter=f"sam-vit-base@{sp.name}", gt_used=False, frames=rows),
              open(out / "report.json", "w"), indent=1)
    print("frames", len(rows), "with hands", sum(r["area"] > 0 for r in rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
