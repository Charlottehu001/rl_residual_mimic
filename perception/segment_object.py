"""SAM prompted ONLY by frozen Grounding DINO predictions, no manual/GT masks."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import SamModel, SamProcessor
from huggingface_hub import HfApi


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True)
    p.add_argument('--detections',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    args=p.parse_args();torch.set_num_threads(4)
    report=json.loads((args.detections/'report.json').read_text())
    if report.get('gt_inputs_used') is not False or report.get('network_finetuned') is not False:
        raise ValueError('Requires zero-shot RGB predictions')
    model_id='facebook/sam-vit-base';revision=HfApi(token=False).model_info(model_id).sha
    common=dict(revision=revision,cache_dir='tools/rgb_models/huggingface',token=False,trust_remote_code=False)
    processor=SamProcessor.from_pretrained(model_id,**common)
    model=SamModel.from_pretrained(model_id,use_safetensors=True,**common).to(args.device).eval().requires_grad_(False)
    args.output.mkdir(parents=True,exist_ok=False);tiles=[];records=[]
    for row in report['frames']:
        name=row['image']
        if not re.fullmatch(r'[0-9]{6}\.png',name):raise ValueError('Forbidden image path')
        path=args.input/name
        if path.is_symlink() or path.resolve().parent!=args.input.resolve():raise ValueError('Image escapes input directory')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['input_sha256']:raise ValueError('RGB changed since detection')
        im=Image.open(path).convert('RGB');rgb=np.array(im)
        if not row['scores']:
            records.append({'image':name,'status':'no_detection'});continue
        index=int(np.argmax(row['scores']));box=row['boxes_xyxy'][index]
        inputs=processor(images=im,input_boxes=[[box]],return_tensors='pt').to(args.device)
        with torch.inference_mode():out=model(**inputs,multimask_output=False)
        masks=processor.image_processor.post_process_masks(out.pred_masks.cpu(),
            inputs['original_sizes'].cpu(),inputs['reshaped_input_sizes'].cpu())
        mask=masks[0][0,0].numpy().astype(bool)
        if not mask.any():raise ValueError('Empty predicted mask; do not fabricate mesh input')
        Image.fromarray((mask*255).astype(np.uint8)).save(args.output/(path.stem+'_mask.png'))
        overlay=rgb.copy();overlay[mask]=(.5*rgb[mask]+.5*np.array([0,255,80])).astype(np.uint8)
        ys,xs=np.where(mask);bbox=(int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1))
        margin=round(max(bbox[2]-bbox[0],bbox[3]-bbox[1])*.15)
        crop=(max(0,bbox[0]-margin),max(0,bbox[1]-margin),min(im.width,bbox[2]+margin),min(im.height,bbox[3]+margin))
        rgba=np.concatenate([rgb,(mask*255).astype(np.uint8)[:,:,None]],axis=2)
        Image.fromarray(rgba).crop(crop).save(args.output/(path.stem+'_rgba.png'))
        cutout=np.where(mask[:,:,None],rgb,255).astype(np.uint8)
        # Zoomed triplet uses the exact same predicted crop; no hand-editing.
        tile=Image.new('RGB',(768,288))
        for j,(a,label) in enumerate([(rgb,'RGB crop'),(overlay,'Predicted mask'),(cutout,'Reconstruction input')]):
            tile.paste(Image.fromarray(a).crop(crop).resize((256,256)),(j*256,32))
            ImageDraw.Draw(tile).text((j*256+5,8),path.stem+' '+label,fill='white')
        tile.save(args.output/(path.stem+'_comparison.png'));tiles.append(tile)
        record={'image':name,'mask_area_px':int(mask.sum()),'predicted_quality_score':float(out.iou_scores[0,0,0]),
            'prompt_box':box,'crop_xyxy':crop,'mask_sha256':hashlib.sha256((args.output/(path.stem+'_mask.png')).read_bytes()).hexdigest()}
        records.append(record);print(json.dumps(record),flush=True)
    preview=Image.new('RGB',(768,288*len(tiles)))
    for i,tile in enumerate(tiles):preview.paste(tile,(0,i*288))
    preview.save(args.output/'segmentation.png')
    result={'model':model_id,'revision':revision,'prompt_source':'Grounding DINO predicted box, highest score',
        'device':args.device,'gt_inputs_used':False,'network_finetuned':False,'manual_mask_edits':False,
        'capability':'visible object segmentation only; NOT hidden geometry or 3D reconstruction',
        'frames':records}
    (args.output/'report.json').write_text(json.dumps(result,indent=2));print('[RESULT]',args.output,flush=True)


if __name__=='__main__':main()
