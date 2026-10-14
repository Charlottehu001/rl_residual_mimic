"""Bidirectional SAM2 identity hypotheses on development RGB, never GT."""
import argparse,gc,json,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
import imageio.v2 as imageio
from perception.dev_identity_pipeline import ROOT,CLIPS,FONT,sha,dump

def pair_evidence(a,b,iou_threshold=.8,min_joint=5,min_fraction=.8):
    intersection=(a&b).sum((1,2));union=(a|b).sum((1,2))
    joint=(a.any((1,2))&b.any((1,2)))
    scores=np.divide(intersection,union,out=np.zeros(len(union),float),where=union>0)
    good=joint&(scores>=iou_threshold);n=int(joint.sum())
    return dict(joint_frames=n,matching_frames=int(good.sum()),match_fraction=float(good.sum()/n) if n else 0.,median_iou=float(np.median(scores[joint])) if n else None,merge_supported=bool(n>=min_joint and good.sum()/max(n,1)>=min_fraction))

def complete_link_groups(compatible):
    groups=[]
    for i in range(len(compatible)):
        for group in groups:
            if all(compatible[i,j] for j in group):group.append(i);break
        else:groups.append([i])
    return groups

def evidence(case,masks,entries):
    n=len(entries);matrix=np.eye(n,dtype=bool);pairs=[]
    for i in range(n):
        for j in range(i+1,n):
            r=pair_evidence(masks[i],masks[j]);r.update(a=i,b=j);pairs.append(r);matrix[i,j]=matrix[j,i]=r['merge_supported']
    groups=complete_link_groups(matrix)
    locator=json.loads((case/'locator/report.json').read_text());manifest=json.loads((case/'input/rgb_manifest.json').read_text())
    handlink=json.loads((case/'hand_link.json').read_text());hp=Path(handlink['hand_report'])
    assert sha(hp)==handlink['hand_report_sha256']
    assert sha(case/'locator/report.json')==handlink['locator_sha256']
    assert sha(case/'input/rgb_manifest.json')==handlink['rgb_manifest_sha256']==locator['manifest_sha256']
    hr=json.loads(hp.read_text())
    for f,row in enumerate(hr['frames']):assert row['input_sha256']==manifest['frames'][f]['input_sha256']
    image_size=Image.open(case/'input/000000.png').size;rows=[]
    for i,e in enumerate(entries):
        frames=[]
        for f,mask in enumerate(masks[i]):
            y,x=np.where(mask);hands=locator['frames'][f]['hands'];associations=[]
            for h in hands:
                # Separate arrays avoid treating a pixel distance as physical contact.
                box=np.array(h['predicted_box'])*np.array([mask.shape[1]/image_size[0],mask.shape[0]/image_size[1]]*2)
                inside=(x>=box[0])&(x<=box[2])&(y>=box[1])&(y<=box[3])
                associations.append(dict(side=h['handedness'],mask_fraction_inside_hand_box=float(inside.mean()) if len(x) else None))
            components=cv2.connectedComponents(mask.astype(np.uint8),8)[0]-1 if len(x) else 0
            handfile=hp.parent/f'{f:06d}_predicted_mesh.npz'
            frames.append(dict(frame=f,rgb_sha256=manifest['frames'][f]['input_sha256'],area=int(mask.sum()),components=int(components),touches_image_border=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()),hand_candidates=associations,hand_prediction_file=str(handfile) if handfile.exists() else None,hand_prediction_sha256=sha(handfile) if handfile.exists() else None))
        rows.append(dict(id=i,seed=e['source'],frames=frames,nonempty_frames=sum(r['area']>0 for r in frames)))
    return dict(clip=case.name,candidate_regions=n,temporal_hypothesis_groups=groups,group_count=len(groups),pairs=pairs,tracks=rows,source_rgba_manifest_sha256=sha(case/'automatic_refined_inputs_v1/manifest.json'),same_rgb_hand_provenance=handlink,gt_used=False,network_training=False,uses_future_frames=True,rigid_objects_certified=None,contact_verified=False,physical_execution_allowed=False,limitation='Mask agreement only, not physical object identity. No across-video identity merging. Hand box overlap is not 3D contact. Complete-link grouping is deterministic in frozen candidate order.')

def render(case,masks,report):
    from perception.mint_rgb_review import overlay
    out=case/'identity_tracks';font=ImageFont.truetype(FONT,19);colors=[(0,220,160),(255,190,40),(70,150,255),(240,90,170),(180,130,255),(240,100,70)]
    handfolder=Path(report['same_rgb_hand_provenance']['hand_report']).parent
    previews=[]
    with imageio.get_writer(out/'identity.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        for f in range(150):
            rgb=Image.open(case/'input'/f'{f:06d}.png').convert('RGB');canvas=Image.new('RGB',(1200,760),'#142231');draw=ImageDraw.Draw(canvas)
            hp=handfolder/f'{f:06d}_predicted_mesh.npz'
            handpic=rgb
            if hp.exists():
                with np.load(hp,allow_pickle=False) as z:
                    focal=float(z['focal_length']);K=np.array([[focal,0,rgb.width/2],[0,focal,rgb.height/2],[0,0,1.]])
                    handpic=overlay(rgb,z['vertices']+z['camera_translation'][:,None,:],z['faces'],K)
            draw.text((10,5),f'{case.name} / 帧{f}：青色=HaWoR手投影；其他颜色=候选；不是3D接触',font=font,fill='white')
            draw.text((10,33),f'{len(masks)} 个候选区域 → {report["group_count"]} 组时间一致性假设；真实物体数未认证',font=font,fill='#ffcf8a')
            for k in range(6):
                x=k%3*400;y=k//3*344+70
                if k>=len(masks):continue
                im=np.asarray(handpic.resize((320,320))).copy();mask=cv2.resize(masks[k,f].astype(np.uint8),(320,320),interpolation=cv2.INTER_NEAREST)>0
                im[mask]=(.6*im[mask]+.4*np.array(colors[k])).astype(np.uint8)
                canvas.paste(Image.fromarray(im),(x+40,y+20));group=next(j for j,g in enumerate(report['temporal_hypothesis_groups']) if k in g)
                draw.text((x+5,y-5),f'候选{k} / 组{group} / 面积{int(masks[k,f].sum())}',font=font,fill=colors[k])
            if not len(masks):draw.text((30,200),'固定规则未产生候选；保留该开发片段',font=font,fill='white')
            writer.append_data(np.asarray(canvas))
            if f in [0,49,99,149]:canvas.save(out/f'frame_{f:06d}.jpg',quality=92);previews.append(canvas.resize((600,380)))
    board=Image.new('RGB',(1200,760))
    for i,p in enumerate(previews):board.paste(p,(i%2*600,i//2*380))
    board.save(out/'overview.jpg',quality=94)
    with imageio.get_reader(out/'identity.mp4') as v:assert sum(1 for _ in v)==150

def run(clip):
    if clip not in CLIPS:raise ValueError('Development allowlist only')
    import torch,transformers
    from transformers import Sam2VideoModel,Sam2VideoProcessor
    torch.set_num_threads(4);torch.manual_seed(0);cv2.setNumThreads(4)
    case=ROOT/clip;out=case/'identity_tracks'
    if (out/'report.json').exists():return
    out.mkdir(exist_ok=True)
    manifest=json.loads((case/'input/rgb_manifest.json').read_text());q=json.loads((case/'automatic_refined_inputs_v1/manifest.json').read_text())
    assert manifest['annotation_payloads_read'] is False and q['gt_used'] is False
    entries=q['entries'];images=[]
    for r in manifest['frames']:
        p=case/'input'/r['image'];assert sha(p)==r['input_sha256']
        images.append(Image.open(p).convert('RGB'))
    masks=np.zeros((len(entries),150,352,352),bool)
    if entries:
        local=Path('tools/rgb_models/huggingface/models--facebook--sam2.1-hiera-tiny/snapshots/de431c4043854a71d8101e17995dfe596bf101a5')
        proc=Sam2VideoProcessor.from_pretrained(local,local_files_only=True)
        model,info=Sam2VideoModel.from_pretrained(local,local_files_only=True,output_loading_info=True,use_safetensors=True)
        assert not info.get('missing_keys') and not info.get('unexpected_keys')
        model=model.cuda().eval().requires_grad_(False)
        for k,e in enumerate(entries):
            cache=out/f'track_{k:02d}.npz'
            stamp=cache.with_suffix('.json')
            expected=dict(rgb_manifest_sha256=sha(case/'input/rgb_manifest.json'),candidate_manifest_sha256=sha(case/'automatic_refined_inputs_v1/manifest.json'),implementation_sha256=sha(__file__))
            if cache.exists():
                previous=json.loads(stamp.read_text())
                assert all(previous[key]==value for key,value in expected.items())
                assert previous['mask_npz_sha256']==sha(cache)
                masks[k]=np.load(cache,allow_pickle=False)['masks'];continue
            seed=case/'automatic_refined_inputs_v1'/(Path(e['image']).stem+'_mask.png')
            assert sha(seed)==e['refinement']['mask_sha256'];fi=e['source']['frame']
            for order in [list(range(fi,150)),list(range(fi,-1,-1))]:
                session=proc.init_video_session(inference_device='cuda',inference_state_device='cuda',dtype=torch.float32)
                with torch.inference_mode():
                    for step,f in enumerate(order):
                        im=images[f];w,h=im.size;inputs=proc(images=im,device='cuda',return_tensors='pt').to('cuda')
                        if step==0:proc.add_inputs_to_inference_session(inference_session=session,frame_idx=0,obj_ids=1,input_masks=np.asarray(Image.open(seed).resize((w,h),Image.Resampling.NEAREST))>0,original_size=(h,w))
                        pred=model(inference_session=session,frame=inputs.pixel_values[0]);mask=proc.post_process_masks([pred.pred_masks],original_sizes=inputs.original_sizes,binarize=False)[0][0,0].cpu().numpy()>0
                        masks[k,f]=cv2.resize(mask.astype(np.uint8),(352,352),interpolation=cv2.INTER_NEAREST)>0
                del session;gc.collect();torch.cuda.empty_cache()
            np.savez_compressed(cache,masks=masks[k]);dump(stamp,dict(**expected,mask_npz_sha256=sha(cache)));print('TRACK',clip,k,fi,int(masks[k].any((1,2)).sum()),flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    report=evidence(case,masks,entries);report.update(transformers_version=transformers.__version__,tracking_code_sha256=sha(__file__))
    render(case,masks,report);dump(out/'report.json',report);print('IDENTITY_DONE',clip,len(entries),report['group_count'],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--clip',required=True,choices=CLIPS);a=p.parse_args();run(a.clip)
if __name__=='__main__':main()
