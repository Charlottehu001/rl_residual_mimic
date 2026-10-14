"""Frozen video segmentation from one RGB-predicted mask, with a review pause."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch,transformers
from PIL import Image,ImageDraw,ImageFont,ImageOps
import imageio.v2 as imageio
from transformers import Sam2VideoModel,Sam2VideoProcessor

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')
MODEL='facebook/sam2.1-hiera-tiny'
REV='de431c4043854a71d8101e17995dfe596bf101a5'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reverse',action='store_true')
    parser.add_argument('--automatic-seed',action='store_true')
    parser.add_argument('--no-review-pause',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4);torch.manual_seed(0)
    out=ROOT/(('sam2_automatic_reverse_v1' if args.reverse else 'sam2_automatic_v1') if args.automatic_seed else ('sam2_reverse_v1' if args.reverse else 'sam2_track_v1'));out.mkdir(exist_ok=False);(out/'masks').mkdir();(out/'review').mkdir()
    manifest=json.loads((ROOT/'input/rgb_manifest.json').read_text())
    assert manifest['annotation_payloads_read'] is False
    if args.automatic_seed:
        qpath=ROOT/'appearance_proposals_v1/manifest.json';queue=json.loads(qpath.read_text())
        assert queue['gt_used'] is False and queue['manual_class'] is False
        chosen=max(queue['entries'],key=lambda x:x['similarity'])
        if args.reverse:
            ar=json.loads((qpath.parent/'report.json').read_text());features=np.load(qpath.parent/'features.npy');candidates=ar['candidates']
            ix=next(i for i,c in enumerate(candidates) if c['frame']==chosen['source']['frame'] and c['candidate_id']==chosen['source']['candidate_id'])
            others=[e for e in queue['entries'] if e['source']['frame']!=chosen['source']['frame']]
            def similarity(e):
                j=next(i for i,c in enumerate(candidates) if c['frame']==e['source']['frame'] and c['candidate_id']==e['source']['candidate_id'])
                return float(features[ix]@features[j])
            chosen=max(others,key=similarity)
        assert chosen['source']['frame']==(149 if args.reverse else 0),'No silent endpoint reassignment'
        seed=ROOT/'category_free_v1'/f'{chosen["source"]["frame"]:06d}'/f'candidate_{chosen["source"]["candidate_id"]:03d}.png'
        assert sha(seed)==chosen['source']['mask_sha256']
    else:
        seed=ROOT/('object_segmentation_reviewed/000149_mask.png' if args.reverse else 'object_segmentation/000000_mask.png')
        sr=json.loads((seed.parent/'report.json').read_text())
        assert sr['gt_inputs_used'] is False and sha(seed)==sr['frames'][0]['mask_sha256']
    provenance=dict(model=MODEL,revision=REV,transformers_version=transformers.__version__,
                    gt_inputs_used=False,network_finetuned=False,seed_source=str(seed),seed_sha256=sha(seed),
                    manual_target_selection=not args.automatic_seed,additional_clicks=False,uses_future_frames=args.reverse or args.automatic_seed,
                    automatic_seed_queue_sha256=sha(qpath) if args.automatic_seed else None,
                    source_clip_manually_selected=True,
                    manual_seed_identity_review=args.reverse and not args.automatic_seed,direction='reverse' if args.reverse else 'forward',
                    pretraining_overlap='unknown',source_is_preview=True,dtype='float32',
                    implementation='Transformers Sam2VideoModel, not author repository execution',
                    limitation='Visible-region tracking only; masks do not recover hidden shape, metric scale, 6D pose or contact.')
    (out/'protocol.json').write_text(json.dumps(provenance,indent=2))
    common=dict(revision=REV,cache_dir='tools/rgb_models/huggingface',token=False,trust_remote_code=False)
    processor=Sam2VideoProcessor.from_pretrained(MODEL,**common)
    model,loading=Sam2VideoModel.from_pretrained(MODEL,use_safetensors=True,output_loading_info=True,**common)
    assert not loading.get('missing_keys') and not loading.get('unexpected_keys'),loading
    model=model.to('cuda').eval().requires_grad_(False)
    session=processor.init_video_session(inference_device='cuda',inference_state_device='cuda',dtype=torch.float32)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',20)
    rows=[]
    with torch.inference_mode(),imageio.get_writer(out/'tracking.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        sequence=list(reversed(manifest['frames'])) if args.reverse else manifest['frames']
        for step,row in enumerate(sequence):
            i=int(row['image'][:6])
            p=ROOT/'input'/row['image'];assert p.name==f'{i:06d}.png' and sha(p)==row['input_sha256']
            im=Image.open(p).convert('RGB');rgb=np.array(im);h,w=rgb.shape[:2]
            inputs=processor(images=im,device='cuda',return_tensors='pt').to('cuda')
            if step==0:
                processor.add_inputs_to_inference_session(inference_session=session,frame_idx=0,obj_ids=1,
                   input_masks=np.array(Image.open(seed).resize((w,h),Image.Resampling.NEAREST))>0,original_size=(h,w))
            pred=model(inference_session=session,frame=inputs.pixel_values[0])
            mask=processor.post_process_masks([pred.pred_masks],original_sizes=inputs.original_sizes,binarize=False)[0][0,0].cpu().numpy()>0
            mp=out/'masks'/f'{i:06d}.png';Image.fromarray((mask*255).astype(np.uint8)).save(mp)
            ys,xs=np.where(mask);box=None if not len(xs) else [int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
            overlay=rgb.copy();overlay[mask]=(.55*rgb[mask]+.45*np.array([0,255,160])).astype(np.uint8)
            canvas=Image.new('RGB',(1104,764),'#142331');canvas.paste(Image.fromarray(overlay).resize((704,704)),(0,60))
            d=ImageDraw.Draw(canvas);d.text((12,8),f'帧{i}：SAM 2 '+('自动选择起点；离线外观关联，使用未来帧' if args.automatic_seed else ('倒序；149帧人工确认起点，使用未来帧' if args.reverse else '视频预测；仅第0帧给定预测区域')),font=font,fill='white')
            d.text((12,33),'绿色是预测可见区域，不是完整物体，也不是接触。',font=font,fill='#ffdf91')
            if box:
                margin=35;crop=[max(0,box[0]-margin),max(0,box[1]-margin),min(w,box[2]+margin),min(h,box[3]+margin)]
                tile=ImageOps.contain(Image.fromarray(overlay).crop(crop),(390,390));canvas.paste(tile,(710,170))
            d.text((715,90),f'预测面积：{int(mask.sum())}像素',font=font,fill='white')
            writer.append_data(np.array(canvas))
            if i%10==0 or i in [11,29,139,149]:canvas.save(out/'review'/f'{i:06d}.jpg',quality=94)
            rows.append(dict(frame=i,rgb_sha256=row['input_sha256'],mask_sha256=sha(mp),area=int(mask.sum()),box=box))
            if i%10==0:print('FRAME',i,'AREA',int(mask.sum()),flush=True)
            if not args.no_review_pause and step==(10 if args.reverse else 29):
                (out/'checkpoint.json').write_text(json.dumps(dict(frames=rows,stage='awaiting_visual_review'),indent=2))
                print('PAUSED_FOR_VISUAL_REVIEW: create continue_after_review to proceed',flush=True)
                while not (out/'continue_after_review').exists():time.sleep(1)
    with imageio.get_reader(out/'tracking.mp4') as reader:decoded=sum(1 for _ in reader)
    assert decoded==150
    provenance.update(frames=rows,decoded_video_frames=decoded,nonempty_frames=sum(r['area']>0 for r in rows),loading_info=loading)
    (out/'report.json').write_text(json.dumps(provenance,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x)));print('COMPLETE',decoded,flush=True)

if __name__=='__main__':main()
