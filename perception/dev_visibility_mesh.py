"""One deterministic lower-occlusion geometry view per already tracked identity.

No selection from mesh quality, no new target class, no replacement identity.
Original held-view predictions are retained as a separate development arm.
"""
import argparse,copy,json,os,sys,shutil
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.dev_success_round import ROOT,DEV,ROUND,CLIPS
from perception.dev_identity_pipeline import sha,dump,FONT
from perception.dev_whole_resume import prepared

OUT=ROOT/'visibility_mesh_v1'

def choose_view(masks,locator):
    rows=[]
    for f,mask in enumerate(masks):
        y,x=np.where(mask)
        if len(x)<100 or mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():continue
        human=np.zeros_like(mask)
        for hand in locator['frames'][f]['hands']:
            b=np.array(hand['predicted_box'])*352/960;lo=np.maximum(b[:2].astype(int),0);hi=np.minimum(b[2:].astype(int)+1,352);human[lo[1]:hi[1],lo[0]:hi[0]]=True
        overlap=float((mask&human).sum()/len(x));n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8));dominant=float(stats[1:,cv2.CC_STAT_AREA].max()/len(x))
        if dominant<.9:continue
        rows.append(dict(frame=f,area=int(len(x)),hand_box_overlap=overlap,dominant_fraction=dominant,clear=overlap<.1))
    if not rows:raise ValueError('no_valid_tracked_visibility_view')
    clear=[r for r in rows if r['clear']]
    chosen=max(clear,key=lambda r:r['area']) if clear else min(rows,key=lambda r:(r['hand_box_overlap'],-r['area']))
    return chosen,rows

def prepare():
    import torch
    from transformers import SamModel,SamProcessor
    from perception.category_free_candidates import MODEL
    OUT.mkdir(exist_ok=False);dest=OUT/'inputs';dest.mkdir();torch.set_num_threads(4);torch.manual_seed(0)
    protocol=json.loads((ROUND/'protocol.json').read_text());protocol.update(selection='same identities, largest-area tracked frame with <10% predicted hand-box overlap and >90% connected dominance; fallback least overlap',created_before_visibility_selection=True,adapter_sha256=sha(__file__),physics_gate='separate stable-pose planner; no direct execution approval')
    dump(OUT/'protocol.json',protocol)
    old=json.loads((ROUND/'inputs/manifest.json').read_text());entries=[];choices=[]
    processor=SamProcessor.from_pretrained(MODEL,local_files_only=True);model=SamModel.from_pretrained(MODEL,local_files_only=True).cuda().eval().requires_grad_(False)
    board=Image.new('RGB',(1440,540),'#142231');font=ImageFont.truetype(FONT,19)
    for k,original in enumerate(old['entries']):
        e=copy.deepcopy(original);clip=e['development']['clip'];c=DEV/clip;masks=np.load(c/'identity_tracks/track_00.npz')['masks'];loc=json.loads((c/'locator/report.json').read_text());choice,rows=choose_view(masks,loc);f=choice['frame'];y,x=np.where(masks[f]);b=np.array([x.min(),y.min(),x.max()+1,y.max()+1])*960/352
        margin=.03*max(b[2:]-b[:2]);b+=np.array([-margin,-margin,margin,margin]);im=Image.open(c/'input'/f'{f:06d}.png').convert('RGB');inp=processor(images=im,input_boxes=[[b.tolist()]],return_tensors='pt').to('cuda')
        with torch.inference_mode():pred=model(**inp,multimask_output=False)
        mask=processor.image_processor.post_process_masks(pred.pred_masks.cpu(),inp.original_sizes.cpu(),inp.reshaped_input_sizes.cpu())[0][0,0].numpy().astype(bool)
        rgba=Image.fromarray(np.dstack([np.array(im),mask.astype(np.uint8)*255]));bbox=rgba.getchannel('A').getbbox()
        if bbox is None:raise ValueError('empty_refined_visibility_mask')
        raw=OUT/(clip+'_full_rgba.png');rgba.save(raw);margin=max(2,round(max(bbox[2]-bbox[0],bbox[3]-bbox[1])*.15));crop=rgba.crop((bbox[0]-margin,bbox[1]-margin,bbox[2]+margin,bbox[3]+margin));assert np.array_equal(prepared(rgba),prepared(crop));p=dest/e['image'];crop.save(p)
        e.update(sha256=sha(p),source=dict(frame=f,candidate_id=0,selection='same tracked identity, visibility-selected frame'))
        e['development'].update(original_rgba=str(raw),original_rgba_sha256=sha(raw));entries.append(e)
        choices.append(dict(clip=clip,chosen=choice,all_options=rows,source_rgb_sha256=sha(c/'input'/f'{f:06d}.png'),source_mask_sha256=sha(c/'identity_tracks/track_00.npz'),refined_rgba_sha256=sha(raw),prepared_pixels_identical=True,seed_detection_retained=True))
        bg=Image.new('RGBA',crop.size,'#eeeeee');bg.alpha_composite(crop);tile=ImageOps.contain(bg.convert('RGB'),(470,410));board.paste(tile,(k*480+(480-tile.width)//2,70));ImageDraw.Draw(board).text((k*480+10,10),f'{clip} / frame {f} / overlap {choice["hand_box_overlap"]:.3f}',font=font,fill='white')
        print('VISIBLE_INPUT',clip,choice,flush=True)
    dump(dest/'manifest.json',dict(entries=entries,gt_used=False,network_training=False,manual_class=False,manual_geometry=False));dump(OUT/'selection.json',dict(records=choices,source_sha256=sha(__file__),mesh_quality_not_used=True));board.save(OUT/'inputs.jpg',quality=93)
    shutil.copytree(ROUND/'depth',OUT/'depth',copy_function=os.link);shutil.copytree(ROUND/'motion',OUT/'motion',copy_function=os.link)

def mesh():
    os.environ['XFORMERS_IGNORE_FLASH_VERSION_CHECK']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    from perception import instantmesh_run as m,dev_round1 as r
    import huggingface_hub as hub
    r.ROOT=OUT;r.DEV=DEV;r.CLIPS=CLIPS;m.validate_source=r.validate
    models=Path('tools/rgb_models/InstantMesh').resolve();revs=json.loads((models/'revisions.json').read_text())
    def local(repo,revision=None,**kw):
        assert revs[repo]==revision
        return str(models/('dino' if repo=='facebook/dino-vitb16' else 'zero123plus'))
    hub.snapshot_download=local;sys.argv=['mesh','--input',str(OUT/'inputs'),'--output',str(OUT/'meshes_completed'),'--mesh-variant','--limit','16','--steps','75'];m.main()

def plan():
    from perception import dev_stable_plan as p
    p.ROUND=OUT;p.OUT=ROOT/'stable_plan_v2';p.main()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','mesh','plan']);a=p.parse_args();globals()[a.stage]()
