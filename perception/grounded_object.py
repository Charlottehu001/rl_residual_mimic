"""Frozen pretrained text-prompted detection on the isolated RGB input only."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from PIL import Image, ImageDraw
import torch
import transformers
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from huggingface_hub import HfApi


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--prompt',default="a rubik's cube.")
    p.add_argument('--model-revision')
    p.add_argument('--local-files-only',action='store_true')
    args=p.parse_args();torch.set_num_threads(4)
    manifest=json.loads((args.input/'rgb_manifest.json').read_text())
    if manifest.get('protocol')!='RGB_ONLY_ZERO_SHOT_V1' or manifest.get('annotation_payloads_read') is not False:
        raise ValueError('Requires audited RGB-only input')
    paths=[]
    for record in manifest['frames']:
        name=record['image']
        if not re.fullmatch(r'[0-9]{6}\.png',name):raise ValueError('Only exported RGB filenames allowed')
        path=args.input/name
        if path.is_symlink() or path.resolve().parent!=args.input.resolve():raise ValueError('Image escapes input directory')
        digest=record.get('input_sha256',record.get('sha256'))
        if digest is not None and hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('RGB changed since input manifest')
        paths.append(path)
    model_id='IDEA-Research/grounding-dino-tiny'
    if args.local_files_only and not args.model_revision:raise ValueError('Offline run requires fixed revision')
    revision=args.model_revision or HfApi(token=False).model_info(model_id).sha
    cache='tools/rgb_models/huggingface'
    processor=AutoProcessor.from_pretrained(model_id,revision=revision,cache_dir=cache,token=False,trust_remote_code=False,local_files_only=args.local_files_only)
    model=AutoModelForZeroShotObjectDetection.from_pretrained(model_id,revision=revision,cache_dir=cache,
        token=False,trust_remote_code=False,use_safetensors=True,local_files_only=args.local_files_only).to(args.device).eval().requires_grad_(False)
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[];tiles=[]
    for path in paths:
        im=Image.open(path).convert('RGB')
        inputs=processor(images=im,text=args.prompt,return_tensors='pt').to(args.device)
        with torch.inference_mode():outputs=model(**inputs)
        results=processor.post_process_grounded_object_detection(outputs,inputs.input_ids,
            threshold=.25,text_threshold=.25,target_sizes=[im.size[::-1]])[0]
        boxes=results['boxes'].detach().cpu().tolist();scores=results['scores'].detach().cpu().tolist()
        annotated=im.copy();draw=ImageDraw.Draw(annotated)
        for box,score in zip(boxes,scores):
            draw.rectangle(box,outline='red',width=5);draw.text((box[0],max(0,box[1]-18)),f'predicted {score:.3f}',fill='red')
        annotated.save(args.output/(path.stem+'_detection.png'))
        if scores:
            best=max(range(len(scores)),key=lambda i:scores[i]);box=boxes[best]
            crop=(max(0,int(box[0])),max(0,int(box[1])),min(im.width,int(box[2])+1),min(im.height,int(box[3])+1))
            if crop[2]>crop[0] and crop[3]>crop[1]:im.crop(crop).save(args.output/(path.stem+'_predicted_crop.png'))
        tile=Image.new('RGB',(384,416));tile.paste(annotated.resize((384,384)),(0,32))
        ImageDraw.Draw(tile).text((5,8),path.stem+f' | {len(boxes)} predicted boxes',fill='white');tiles.append(tile)
        row={'image':path.name,'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'boxes_xyxy':boxes,'scores':scores}
        rows.append(row);print(json.dumps(row),flush=True)
    preview=Image.new('RGB',(1152,416*((len(tiles)+2)//3)))
    for i,tile in enumerate(tiles):preview.paste(tile,((i%3)*384,(i//3)*416))
    preview.save(args.output/'detections.png')
    report={'model':model_id,'revision':revision,'transformers_version':transformers.__version__,
        'prompt':args.prompt,'box_threshold':.25,'text_threshold':.25,'device':args.device,
        'network_finetuned':False,'gt_inputs_used':False,'pretraining_overlap_with_clip':'unknown',
        'capability':'2D text-prompted detection only; NOT segmentation, mesh, 6D pose, hand or contact',
        'camera_calibration_used':False,'metric_scale_known':False,'frames':rows}
    (args.output/'report.json').write_text(json.dumps(report,indent=2));print('[RESULT] saved',args.output,flush=True)


if __name__=='__main__':main()
