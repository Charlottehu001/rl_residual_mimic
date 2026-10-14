"""HaWoR video hand module, official 16-frame inference on contiguous RGB tracks.
No SLAM/world recovery, no GT/camera files. Missing detections remain missing.
"""
from perception.mesh_benchmark import ROOT,sha  # compatibility setup, no target data read
import argparse,json,time,sys,subprocess
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageOps
import imageio.v2 as imageio
from perception.hand_benchmark import load_inputs

def main():
 from perception.render_cache import enable;enable()
 p=argparse.ArgumentParser();p.add_argument('--source',default='hot3d');p.add_argument('--input',type=Path);p.add_argument('--locator',type=Path);p.add_argument('--limit',type=int,default=150);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise ValueError('Output already exists')
 a.output.mkdir(parents=True);torch.set_num_threads(4)
 source=a.input or ROOT/f'artifacts/rgb_only/hand_bench/{a.source}_video_input_v1';manifest=load_inputs(source);rows=manifest['frames'][:a.limit]
 locpath=a.locator or ROOT/f'artifacts/rgb_only/hand_bench/mediapipe_{a.source}_video_v1/report.json';loc=json.loads(locpath.read_text());assert loc['gt_inputs_used'] is False and loc['method'] in ['mediapipe','wilor_detector']
 assert loc['manifest_sha256']==sha(source/'rgb_manifest.json')
 preds={r['image']:r for r in loc['frames']};tracks={s:{} for s in ['Left','Right']};sizes=[]
 for i,row in enumerate(rows):
  path=source/row['image'];assert sha(path)==preds[row['image']]['input_sha256']
  if 'input_sha256' in row:assert sha(path)==row['input_sha256']
  with Image.open(path) as im:sizes.append(im.size)
  for side in tracks:
   hands=[h for h in preds[row['image']]['hands'] if h['handedness']==side]
   if not hands:continue
   h=max(hands,key=lambda h:h['handedness_score'])
   if 'predicted_box' in h:
    box=np.asarray(h['predicted_box']);assert box.shape==(4,) and np.isfinite(box).all()
   else:
    xy=np.asarray(h['xy']);assert xy.shape==(21,2) and np.isfinite(xy).all();box=np.r_[xy.min(0),xy.max(0)]
   if np.min(box[2:]-box[:2])>=2:tracks[side][i]=box
 assert len(set(sizes))==1
 w,h=sizes[0];focal=float(np.sqrt(w*w+h*h));center=np.array([w/2,h/2])
 repo=ROOT/'tools/HaWoR';sys.path.insert(0,str(repo))
 from hawor.configs import get_config
 from lib.models.hawor import HAWOR
 cfg=get_config(str(repo/'weights/hawor/model_config.yaml'));cfg.defrost();cfg.MANO.MODEL_PATH=str(ROOT/'tools/mano');cfg.MANO.MEAN_PARAMS=str(repo/'_DATA/data/mano_mean_params.npz');cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS=None;cfg.freeze()
 model=HAWOR(cfg);ckpt=repo/'weights/hawor/checkpoints/hawor.ckpt';state=torch.load(ckpt,map_location='cpu',weights_only=False,mmap=True)['state_dict'];result=model.load_state_dict(state,strict=False)
 assert not set(dict(model.named_parameters())).intersection(result.missing_keys),result.missing_keys
 del state
 model=model.eval().cuda();cache={i:[] for i in range(len(rows))};segments=[]
 for side,track in tracks.items():
  runs=[]
  for idx in sorted(track):
   if not runs or idx!=runs[-1][-1]+1:runs.append([])
   runs[-1].append(idx)
  for ids in runs:
   paths=[str(source/rows[i]['image']) for i in ids];boxes=np.array([track[i] for i in ids])
   torch.cuda.synchronize();start=time.perf_counter()
   with torch.inference_mode():out=model.inference(paths,boxes,focal,center,do_flip=side=='Left')
   torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
   with torch.inference_mode():surf=model.mano.query({'pred_rotmat':out['pred_rotmat'].cuda(),'pred_shape':out['pred_shape'].cuda()}).vertices.cpu().numpy()
   for j,i in enumerate(ids):
    v=surf[j];v[:,0]*=1 if side=='Right' else -1
    cache[i].append({'v':v,'t':out['pred_trans'][j,0].numpy(),'right':int(side=='Right'),'box':track[i]})
   segments.append({'side':side,'start':ids[0],'end':ids[-1],'frames':len(ids),'padded_to_multiple_of_16':int(np.ceil(len(ids)/16)*16),'rgb_load_crop_and_inference_ms':elapsed})
   print('segment',segments[-1],flush=True)
 faces=model.mano.faces.copy();del model;torch.cuda.empty_cache()
 from hamer.utils.renderer import Renderer
 render_cfg=cfg.clone();render_cfg.defrost();render_cfg.EXTRA.FOCAL_LENGTH=5000;render_cfg.freeze();renderer=Renderer(render_cfg,faces=faces)
 report={'method':'hawor','source':a.source,'variant':'official video hand module on predicted contiguous left/right tracks; no full world pipeline', 'gt_inputs_used':False,'network_finetuned':False,'target_optimization':False,'pretraining_overlap':'Author model config explicitly lists HOT3D training; exact clip overlap unknown; not an unseen-data claim', 'camera':f'assumed focal sqrt(width^2+height^2)={focal}; image center; no camera JSON', 'scale':'unverified predicted MANO scale; no world trajectory or contact','hand_locator':loc['method']+' RGB predictions; highest score per side; tracks split at every gap','manifest_sha256':sha(source/'rgb_manifest.json'),'locator_metadata':loc.get('metadata',{}),'locator_sha256':sha(locpath),'model':{'checkpoint_sha256':sha(ckpt),'code_commit':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),'missing_keys':result.missing_keys,'unexpected_keys':result.unexpected_keys},'temporal_policy':'official nonoverlapping 16-frame blocks with final-frame repetition at each run end; no gap filling or cross-gap stitching','segments':segments,'frames':[]}
 white=(torch.ones((3,256,256))-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
 with imageio.get_writer(a.output/'continuous.mp4',fps=manifest['playback_fps'],codec='libx264',macro_block_size=1) as video:
  for i,row in enumerate(rows):
   path=source/row['image'];im=Image.open(path).convert('RGB');hands=cache[i];overlay=im.copy();panels=[]
   if hands:
    vs=[x['v'] for x in hands];ts=[x['t'] for x in hands];rights=[x['right'] for x in hands]
    rgba=renderer.render_rgba_multiple(vs,cam_t=ts,render_res=im.size,is_right=rights,focal_length=focal,mesh_base_color=(.55,.8,1.),scene_bg_color=(1,1,1))
    overlay=Image.fromarray((np.clip(np.asarray(im)/255*(1-rgba[:,:,3:])+rgba[:,:,:3]*rgba[:,:,3:],0,1)*255).astype('uint8'))
    np.savez_compressed(a.output/(path.stem+'_predicted_mesh.npz'),vertices=vs,camera_translation=ts,right=rights,faces=faces,focal_length=focal)
    for x in hands[:2]:
     b=x['box'];c=(b[:2]+b[2:])/2;size=max(b[2:]-b[:2])*2;roi=tuple(np.r_[c-size/2,c+size/2].astype(int))
     orig=im.crop(roi).resize((256,256));ov=overlay.crop(roi).resize((256,256));v=x['v'].copy();v[:,0]*=2*x['right']-1;v-=v.mean(0)
     dist=float(np.ptp(v,axis=0).max()*5000/256*1.8);sv=renderer(v,np.array([0.,0.,dist]),white,side_view=True,mesh_base_color=(.55,.8,1.),scene_bg_color=(1,1,1))
     tile=Image.new('RGB',(768,256));tile.paste(orig,(0,0));tile.paste(ov,(256,0));tile.paste(Image.fromarray((np.clip(sv,0,1)*255).astype('uint8')),(512,0));panels.append(tile)
   canvas=Image.new('RGB',(1400,950),'#15202d');d=ImageDraw.Draw(canvas)
   d.text((15,10),f'HAWOR VIDEO HAND MODULE | {a.source} | frame {path.stem} | predicted hands {len(hands)} | NO GT',fill='white')
   d.text((15,35),'TOP: original / surface | BELOW: original crop / surface / centered side | no world trajectory',fill='white')
   for j,pic in enumerate([im,overlay]):
    thumb=ImageOps.contain(pic,(680,480));canvas.paste(thumb,(j*700+(700-thumb.width)//2,65))
   for j,pic in enumerate(panels):canvas.paste(ImageOps.contain(pic,(680,300)),(j*700+10,590))
   if not hands:d.text((720,80),'NO HAND LOCATION: failure retained',fill='#ff6666')
   d.text((15,910),'Video context uses 16-frame blocks; runs split at missing detections. Physical scale unverified.',fill='white')
   canvas.save(a.output/(path.stem+'_viz.png'),compress_level=1);video.append_data(np.asarray(canvas))
   report['frames'].append({'image':row['image'],'input_sha256':sha(path),'hand_count':len(hands),'predicted_boxes':[x['box'].tolist() for x in hands],'mesh_forward_ms':[]})
 with imageio.get_reader(a.output/'continuous.mp4') as reader:assert reader.count_frames()==len(rows)
 report['summary']={'frames':len(rows),'frames_with_mesh':sum(bool(cache[i]) for i in cache),'mesh_hands':sum(len(cache[i]) for i in cache),'accuracy':'not measured','video_frames_verified':len(rows),'time_note':'See segment timings: includes RGB reads/crops and padded frames, not comparable to per-hand forward times.'}
 (a.output/'report.json').write_text(json.dumps(report,indent=2));print(report['summary'],flush=True)
if __name__=='__main__':main()
