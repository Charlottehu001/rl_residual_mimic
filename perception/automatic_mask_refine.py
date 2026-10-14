"""Refine every automatically selected region using a predicted-box RGB crop."""
from pathlib import Path
import json
import numpy as np
import cv2, torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from transformers import SamModel, SamProcessor
from perception.category_free_candidates import MODEL, REV, sha, FONT
BASE=Path('artifacts/rgb_only/contact_cylinder_v1')
def main():
    source=BASE/'appearance_proposals_v1';out=BASE/'automatic_refined_inputs_v1';out.mkdir(exist_ok=False)
    entries=json.loads((source/'manifest.json').read_text())['entries']
    rgbmanifest=json.loads((BASE/'input/rgb_manifest.json').read_text())
    processor=SamProcessor.from_pretrained(MODEL,local_files_only=True)
    model=SamModel.from_pretrained(MODEL,local_files_only=True).cuda().eval().requires_grad_(False)
    records=[];board=Image.new('RGB',(1440,400*max(1,len(entries))),'#142331');font=ImageFont.truetype(FONT,20)
    for n,e in enumerate(entries):
        fi=e['source']['frame'];cid=e['source']['candidate_id'];rgbpath=BASE/'input'/f'{fi:06d}.png'
        assert sha(rgbpath)==rgbmanifest['frames'][fi]['input_sha256']
        mp=BASE/'category_free_v1'/f'{fi:06d}'/f'candidate_{cid:03d}.png'
        assert sha(mp)==e['source']['mask_sha256']
        im=Image.open(rgbpath).convert('RGB');old=cv2.resize(np.array(Image.open(mp)),im.size,interpolation=cv2.INTER_NEAREST)>0
        ys,xs=np.where(old);lo=np.array([xs.min(),ys.min()]);hi=np.array([xs.max()+1,ys.max()+1]);margin=int(max(hi-lo)*.3)
        c0=np.maximum(lo-margin,0);c1=np.minimum(hi+margin,im.size);crop=tuple(map(int,np.r_[c0,c1]))
        box=np.r_[lo-c0,hi-c0].tolist()
        inputs=processor(images=im.crop(crop),input_boxes=[[box]],return_tensors='pt').to('cuda')
        with torch.inference_mode():prediction=model(**inputs,multimask_output=False)
        masks=processor.image_processor.post_process_masks(prediction.pred_masks.cpu(),inputs.original_sizes.cpu(),inputs.reshaped_input_sizes.cpu())
        mask=masks[0][0,0].numpy().astype(bool)
        if not mask.any():raise ValueError('No refined region')
        full=np.zeros(old.shape,bool);full[c0[1]:c1[1],c0[0]:c1[0]]=mask
        rgba=np.dstack([np.asarray(im),(full*255).astype(np.uint8)])
        target=out/e['image'];Image.fromarray(rgba).crop(crop).save(target)
        maskpath=out/(Path(e['image']).stem+'_mask.png');Image.fromarray((full*255).astype(np.uint8)).save(maskpath)
        row=dict(e);row.update(sha256=sha(target),quality_approved=False,refinement=dict(model_revision=REV,rgb_sha256=sha(rgbpath),source_mask_sha256=sha(mp),crop_xyxy=crop,predicted_box_in_crop=box,mask_sha256=sha(maskpath),old_new_mask_iou=float((old&full).sum()/(old|full).sum()),predicted_quality=float(prediction.iou_scores[0,0,0])))
        records.append(row)
        d=ImageDraw.Draw(board);d.text((10,n*400+5),f'{e["image"]}：原始RGB / 自动粗分割 / 自动局部重新分割',font=font,fill='white')
        panels=[im.crop(crop)]
        for m in [old,full]:
            rgb=np.asarray(im).copy();rgb[~m]=230
            panels.append(Image.fromarray(rgb).crop(crop))
        for k,panel in enumerate(panels):board.paste(ImageOps.contain(panel,(450,350)),(k*480+10,n*400+42))
        print('REFINED',e['image'],row['refinement'],flush=True)
    board.save(out/'inputs.jpg',quality=94)
    (out/'manifest.json').write_text(json.dumps(dict(entries=records,gt_used=False,network_training=False,manual_class=False,manual_geometry=False,manual_prompts=False,source='All four existing automatic appearance candidates, unchanged order',refinement='SAM predicted bounding box on local RGB crop, no target identity correction'),indent=2))
if __name__=='__main__':main()
