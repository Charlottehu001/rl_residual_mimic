"""Propagate one predicted object mask through a clip with SAM 2.1 tiny (forward and backward).

Input: undistorted pinhole frames (perception/undistort_aria.py --frames) and the RGB-arm predicted
mask of the start frame. Output: masks/{frame:06d}.png for every frame and report.json.
The backward pass feeds frames in reverse order from the start frame (uses no other frame's labels).
No GT is read. SAM 2.1 tiny via Transformers (not the author repository), no fine-tuning.

usage (repo root, tools/hand_mesh_env python):
    python -m perception.sam2_propagate FRAMES_DIR START_FRAME MASK OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam2VideoModel, Sam2VideoProcessor

MODEL = "facebook/sam2.1-hiera-tiny"
REV = "de431c4043854a71d8101e17995dfe596bf101a5"


def run(model, processor, frames, seed_mask):
    session = processor.init_video_session(inference_device="cuda", inference_state_device="cuda", dtype=torch.float32)
    out = []
    for step, p in enumerate(frames):
        im = Image.open(p).convert("RGB"); w, h = im.size
        inputs = processor(images=im, device="cuda", return_tensors="pt").to("cuda")
        if step == 0:
            processor.add_inputs_to_inference_session(inference_session=session, frame_idx=0, obj_ids=1,
                                                      input_masks=seed_mask, original_size=(h, w))
        pred = model(inference_session=session, frame=inputs.pixel_values[0])
        m = processor.post_process_masks([pred.pred_masks], original_sizes=inputs.original_sizes, binarize=False)[0][0, 0].cpu().numpy() > 0
        out.append(m)
    return out


def main(frames_dir, start, mask_path, out):
    frames_dir, out, start = Path(frames_dir), Path(out), int(start)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    und = json.load(open(frames_dir / "undistort_report.json"))
    frames = [frames_dir / f"{f:06d}.png" for f in und["frames"]]
    seed = np.array(Image.open(mask_path).convert("L")) > 127
    common = dict(revision=REV, cache_dir="tools/rgb_models/huggingface", token=False)
    processor = Sam2VideoProcessor.from_pretrained(MODEL, **common)
    model = Sam2VideoModel.from_pretrained(MODEL, use_safetensors=True, **common).to("cuda").eval()
    with torch.inference_mode():
        fwd = run(model, processor, frames[start:], seed)
        bwd = run(model, processor, frames[start::-1], seed)
    masks = {start + i: m for i, m in enumerate(fwd)}
    masks.update({start - i: m for i, m in enumerate(bwd) if i > 0})
    rows = []
    for i in sorted(masks):
        m = masks[i]; Image.fromarray((m * 255).astype(np.uint8)).save(out / "masks" / f"{i:06d}.png")
        border = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
        rows.append(dict(frame=i, area=int(m.sum()), touches_border=border))
    json.dump(dict(model=MODEL, revision=REV, start_frame=start, seed_mask=str(mask_path), gt_used=False,
                   uses_future_frames=False, directions="forward and backward from start frame", frames=rows),
              open(out / "report.json", "w"), indent=1)
    print("masks", len(rows), "empty", sum(r["area"] == 0 for r in rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
