"""Bounded development repair: generic held-object detection, never target category text."""
import argparse,gc,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.dev_identity_pipeline import ROOT as OLD,CLIPS,FONT,sha,dump

DEV=Path('artifacts/rgb_only/WHOLE-OBJECT-DEV-v1')
ROUND=Path('artifacts/rgb_only/WHOLE-OBJECT-ROUND1')
PROMPT='an object held in hands.'

def detect():
    import torch
    from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection,SamProcessor,SamModel
    from perception.category_free_candidates import MODEL
    torch.set_num_threads(4);torch.manual_seed(0);DEV.mkdir(exist_ok=False)
    dpath=next(Path('tools/rgb_models/huggingface/models--IDEA-Research--grounding-dino-tiny/snapshots').iterdir())
    dump(DEV/'protocol.json',dict(prompt=PROMPT,threshold=.25,frames=[0,30,60,90,120,149],selection='highest confidence / (1 + nearest predicted hand-box distance / image diagonal), box area .01-.65 image; one candidate per clip; no replacement',source='five existing development RGB windows',manual_target_class=False,manual_geometry=False,uses_generic_task_text=True,gt_used=False,source_sha256=sha(__file__),detector_revision=dpath.name))
    processor=AutoProcessor.from_pretrained(dpath,local_files_only=True);model=AutoModelForZeroShotObjectDetection.from_pretrained(dpath,local_files_only=True).cuda().eval().requires_grad_(False)
    selected=[]
    for clip in CLIPS:
        case=DEV/clip;case.mkdir();shutil.copytree(OLD/clip/'input',case/'input',copy_function=os.link);shutil.copytree(OLD/clip/'locator',case/'locator',copy_function=os.link);shutil.copyfile(OLD/clip/'hand_link.json',case/'hand_link.json');loc=json.loads((case/'locator/report.json').read_text());allrows=[];options=[]
        for f in [0,30,60,90,120,149]:
            im=Image.open(case/'input'/f'{f:06d}.png').convert('RGB');inp=processor(images=im,text=PROMPT,return_tensors='pt').to('cuda')
            with torch.inference_mode():pred=model(**inp)
            res=processor.post_process_grounded_object_detection(pred,inp.input_ids,threshold=.25,text_threshold=.25,target_sizes=[im.size[::-1]])[0]
            for b,score in zip(res['boxes'].cpu().numpy(),res['scores'].cpu().numpy()):
                area=float(np.prod(b[2:]-b[:2])/np.prod(im.size));distances=[]
                for hand in loc['frames'][f]['hands']:
                    h=np.array(hand['predicted_box']);sep=np.maximum(0,np.maximum(b[:2]-h[2:],h[:2]-b[2:]));distances.append(float(np.linalg.norm(sep)/np.linalg.norm(im.size)))
                row=dict(frame=f,box=b.tolist(),score=float(score),area_fraction=area,rank=float(score)/(1+min(distances)) if distances else None);allrows.append(row)
                if .01<area<.65 and distances:options.append(row)
        winner=max(options,key=lambda r:r['rank']) if options else None;dump(case/'detection.json',dict(predictions=allrows,selected=winner,gt_used=False,prompt=PROMPT));selected.append((clip,winner));print('WHOLE_DETECT',clip,winner,flush=True)
    del model,processor;gc.collect();torch.cuda.empty_cache()
    processor=SamProcessor.from_pretrained(MODEL,local_files_only=True);model=SamModel.from_pretrained(MODEL,local_files_only=True).cuda().eval().requires_grad_(False)
    for clip,w in selected:
        case=DEV/clip;dest=case/'automatic_refined_inputs_v1';dest.mkdir();entries=[]
        if w:
            f=w['frame'];im=Image.open(case/'input'/f'{f:06d}.png').convert('RGB');inp=processor(images=im,input_boxes=[[w['box']]],return_tensors='pt').to('cuda')
            with torch.inference_mode():p=model(**inp,multimask_output=False)
            mask=processor.image_processor.post_process_masks(p.pred_masks.cpu(),inp.original_sizes.cpu(),inp.reshaped_input_sizes.cpu())[0][0,0].numpy().astype(bool)
            if mask.any():
                name=f'{f:06d}_candidate_000.png';mp=dest/(Path(name).stem+'_mask.png');Image.fromarray((mask*255).astype(np.uint8)).save(mp);rgba=Image.fromarray(np.dstack([np.array(im),mask.astype(np.uint8)*255]));rgba.save(dest/name)
                entries=[dict(image=name,sha256=sha(dest/name),source=dict(frame=f,candidate_id=0,selection='generic held-object detector; no target-class text'),refinement=dict(mask_sha256=sha(mp)),quality_approved=False)]
                arr=np.array(im);arr[mask]=(.6*arr[mask]+.4*np.array([0,255,140])).astype(np.uint8);Image.fromarray(arr).save(dest/'inputs.jpg',quality=93)
        dump(dest/'manifest.json',dict(entries=entries,gt_used=False,network_training=False,manual_class=False,manual_geometry=False,generic_task_prompt=PROMPT))

def tracks():
    from perception import dev_identity_tracks as t
    t.ROOT=DEV
    for c in CLIPS:t.run(c)

def mesh():
    from perception import dev_round1 as r,instantmesh_run as m
    import huggingface_hub as hub
    r.ROOT=ROUND;r.DEV=DEV;r.prepare();m.validate_source=r.validate
    models=Path('tools/rgb_models/InstantMesh').resolve();revs=json.loads((models/'revisions.json').read_text())
    def local(repo,revision=None,**kw):
        assert revs[repo]==revision
        return str(models/('dino' if repo=='facebook/dino-vitb16' else 'zero123plus'))
    hub.snapshot_download=local
    sys.argv=['instantmesh_run','--input',str(ROUND/'inputs'),'--output',str(ROUND/'meshes_completed'),'--mesh-variant','--limit','16','--steps','75'];m.main()

def post():
    from perception import dev_round1 as r,dev_round1_depth as depth,dev_round1_cases as cases
    r.ROOT=ROUND;r.DEV=DEV;depth.ROOT=ROUND;depth.DEV=DEV;cases.ROOT=ROUND;cases.DEV=DEV;cases.validate=r.validate
    source_depth=Path('artifacts/rgb_only/DEV-BASELINE-ROUND1/depth')
    if not (ROUND/'depth').exists():shutil.copytree(source_depth,ROUND/'depth',copy_function=os.link)
    else:
        for original in source_depth.glob('*/*.npz'):assert sha(original)==sha(ROUND/'depth'/original.relative_to(source_depth))
    depth.motion();cases.main()
    for p in (ROUND/'cases').glob('*/case.json'):
        case=json.loads(p.read_text());e=next(e for e in json.loads((ROUND/'inputs/manifest.json').read_text())['entries'] if Path(e['image']).stem==p.parent.name)
        detection=DEV/e['development']['clip']/'detection.json'
        case['whole_object_proposal']=True
        case['whole_object_proposal_is_not_rigidity_certification']=True
        case['sources'].append(dict(path=str(detection),sha256=sha(detection)))
        case['generic_task_prompt']=PROMPT
        dump(p,case)

def batch():
    env=dict(os.environ,XFORMERS_IGNORE_FLASH_VERSION_CHECK='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for stage,python in [('detect','tools/hand_mesh_env/bin/python'),('tracks','tools/hand_mesh_env/bin/python'),('mesh','tools/object_mesh_env/bin/python'),('post','tools/hand_mesh_env/bin/python')]:
        log=Path('artifacts/rgb_only')/f'whole_round1_{stage}.log'
        with open(log,'w') as f:result=subprocess.run([python,'-m','perception.dev_whole_round1',stage],env=env,stdout=f,stderr=subprocess.STDOUT)
        print('WHOLE_STAGE',stage,result.returncode,flush=True)
        if result.returncode:break

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['detect','tracks','mesh','post','batch']);a=p.parse_args();globals()[a.stage]()

if __name__=='__main__':main()
