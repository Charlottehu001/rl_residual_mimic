"""RGB-only author WiLoR detector, explicit boxes and optional bounded image tracking."""
import os
os.environ.setdefault('YOLO_AUTOINSTALL','false')
import argparse,json,time,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw,ImageOps
import imageio.v2 as imageio
from perception.hand_benchmark import load_inputs

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def longest(flags):
 best=n=0
 for f in flags:n=n+1 if f else 0;best=max(best,n)
 return best

def make_detector():
 from ultralytics import YOLO
 original=torch.load
 def compat(*args,**kwargs):
  kwargs.setdefault('weights_only',False);return original(*args,**kwargs)
 torch.load=compat
 try:model=YOLO('tools/WiLoR/pretrained_models/detector.pt')
 finally:torch.load=original
 return model

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--baseline',type=Path);a=p.parse_args()
 manifest=load_inputs(a.input);a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
 model=make_detector();print('classes',model.names,flush=True)
 old=json.loads(a.baseline.read_text()) if a.baseline else None
 if old:assert old['manifest_sha256']==sha(a.input/'rgb_manifest.json')
 out={'method':'wilor_detector','gt_inputs_used':False,'network_finetuned':False,'manifest_sha256':sha(a.input/'rgb_manifest.json'),'metadata':{'weights_sha256':sha('tools/WiLoR/pretrained_models/detector.pt'),'source':'https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt','classes':model.names,'confidence':.3,'iou':.5,'agnostic_nms':True,'image_size':640,'temporal_fill':False,'pretraining_overlap':'unknown; not claimed unseen'},'frames':[]}
 tiles=[];indexes={0,18,59,75,119,125,len(manifest['frames'])-1}
 with imageio.get_writer(a.output/'detection_comparison.mp4',fps=manifest['playback_fps'],codec='libx264',macro_block_size=1) as video:
  for i,row in enumerate(manifest['frames']):
   path=a.input/row['image'];assert sha(path)==row['input_sha256'];im=Image.open(path).convert('RGB');bgr=np.asarray(im)[:,:,::-1].copy();t=time.perf_counter()
   pred=model(bgr,conf=.3,iou=.5,agnostic_nms=True,imgsz=640,verbose=False,device=0)[0]
   hands=[]
   for x1,y1,x2,y2,score,cls in pred.boxes.data.cpu().tolist():
    if min(x2-x1,y2-y1)<4:continue
    hands.append({'predicted_box':[x1,y1,x2,y2],'handedness':'Right' if int(cls)==1 else 'Left','handedness_score':score,'detection_score':score,'origin':'current_rgb_detection'})
   out['frames'].append({'image':row['image'],'input_sha256':row['input_sha256'],'hands':hands,'latency_ms':(time.perf_counter()-t)*1000})
   pair=Image.new('RGB',(1440,800),'#14202e');d=ImageDraw.Draw(pair)
   for c in range(2):
    canvas=im.copy();dr=ImageDraw.Draw(canvas)
    hs=old['frames'][i]['hands'] if c==0 and old else ([] if c==0 else hands)
    for h in hs:
     b=h.get('predicted_box')
     if b is None:xy=np.asarray(h['xy']);b=np.r_[xy.min(0),xy.max(0)].tolist()
     dr.rectangle(b,outline='#44eeaa' if c else '#ffaa44',width=4);dr.text((b[0],max(0,b[1]-14)),h.get('handedness','?'),fill='white')
    small=ImageOps.contain(canvas,(710,710));pair.paste(small,(c*720+(720-small.width)//2,65))
    d.text((c*720+12,15),('OLD MediaPipe' if c==0 and old else 'RGB INPUT' if c==0 else 'NEW WiLoR detector')+f' | frame {i} | {len(hs)} hands',fill='white')
   d.text((12,775),'Boxes are predictions, NOT ground truth. Current RGB detection only; no repeated frames / no interpolation.',fill='white')
   video.append_data(np.asarray(pair))
   if i in indexes:pair.save(a.output/f'{i:06d}_comparison.png');tiles.append(pair.resize((720,400)))
   if i%30==0:print(i,len(hands),flush=True)
 counts=[len(r['hands']) for r in out['frames']]
 out['summary']={'frames':len(counts),'frames_with_predictions':sum(x>0 for x in counts),'hands':sum(counts),'longest_all_empty':longest(x==0 for x in counts),'frames_at_least_two_hands':sum(x>=2 for x in counts),'accuracy':None}
 if old:out['baseline_summary']={'frames_with_predictions':sum(bool(r['hands']) for r in old['frames']),'longest_all_empty':longest(not r['hands'] for r in old['frames'])}
 (a.output/'report.json').write_text(json.dumps(out,indent=2));board=Image.new('RGB',(1440,400*((len(tiles)+1)//2)),'#14202e')
 for j,tile in enumerate(tiles):board.paste(tile,(j%2*720,j//2*400))
 board.save(a.output/'overview.png')
 with imageio.get_reader(a.output/'detection_comparison.mp4') as v:assert v.count_frames()==len(counts)
 print(out['summary'],flush=True)
if __name__=='__main__':main()
