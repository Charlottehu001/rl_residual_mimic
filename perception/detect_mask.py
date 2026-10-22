"""Text-prompted box (Grounding DINO tiny) -> SAM mask for one RGB image.

The prompt is disclosed in report.json. No GT is read. Local weights only.
usage: python perception/detect_mask.py IMAGE "PROMPT." OUT_DIR [--no-border]
--no-border (M3, 2026-10-23): ignore boxes within 10 px of the image border (cut-off objects), then highest score.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor

HF = Path("tools/rgb_models/huggingface")


def snap(name):
    return next((HF / f"models--{name}" / "snapshots").iterdir())


def main(image, prompt, out, flag=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    im = Image.open(image).convert("RGB")
    dp = snap("IDEA-Research--grounding-dino-tiny")
    proc = AutoProcessor.from_pretrained(dp, local_files_only=True)
    det = AutoModelForZeroShotObjectDetection.from_pretrained(dp, local_files_only=True).cuda().eval()
    inp = proc(images=im, text=prompt, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        pred = det(**inp)
    res = proc.post_process_grounded_object_detection(pred, inp.input_ids, threshold=.25, text_threshold=.25,
                                                       target_sizes=[im.size[::-1]])[0]
    boxes = [(b.tolist(), float(s)) for b, s in zip(res["boxes"].cpu(), res["scores"].cpu())]
    del det; torch.cuda.empty_cache()
    if not boxes:
        raise SystemExit("no detection")
    cand = boxes
    if flag == "--no-border":
        W, H = im.size
        cand = [x for x in boxes if x[0][0] > 10 and x[0][1] > 10 and x[0][2] < W - 10 and x[0][3] < H - 10]
        if not cand:
            raise SystemExit("no detection away from the border")
    box, score = max(cand, key=lambda x: x[1])
    sp = snap("facebook--sam-vit-base")
    sproc = SamProcessor.from_pretrained(sp, local_files_only=True)
    sam = SamModel.from_pretrained(sp, local_files_only=True).cuda().eval()
    si = sproc(images=im, input_boxes=[[box]], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        p = sam(**si, multimask_output=False)
    mask = sproc.image_processor.post_process_masks(p.pred_masks.cpu(), si.original_sizes.cpu(),
                                                    si.reshaped_input_sizes.cpu())[0][0, 0].numpy().astype(bool)
    Image.fromarray((mask * 255).astype(np.uint8)).save(out / "mask.png")
    arr = np.array(im); arr[mask] = (.5 * arr[mask] + .5 * np.array([0, 255, 140])).astype(np.uint8)
    ov = Image.fromarray(arr); d = ImageDraw.Draw(ov)
    for b, s in boxes:
        d.rectangle(b, outline=(255, 0, 0) if b == box else (255, 255, 0), width=4)
        d.text((b[0] + 4, b[1] + 4), f"{s:.2f}", fill=(255, 255, 255))
    ov.save(out / "mask_overlay.jpg", quality=90)
    json.dump({"image": str(image), "prompt": prompt, "detector": f"grounding-dino-tiny@{dp.name}",
               "segmenter": f"sam-vit-base@{sp.name}", "all_boxes": boxes, "selected_box": box,
               "selected_score": score, "selection": flag or "highest score", "mask_pixels": int(mask.sum()), "gt_used": False},
              open(out / "mask_report.json", "w"), indent=1)
    print("boxes", len(boxes), "score", round(score, 3), "mask_px", int(mask.sum()))


if __name__ == "__main__":
    main(*sys.argv[1:])
