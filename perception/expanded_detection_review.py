"""Paired old/new detector evidence, rendered from cached RGB-only predictions."""
import json,csv
from pathlib import Path
import numpy as np,imageio.v2 as imageio
from PIL import Image,ImageOps,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('artifacts/rgb_only/hand_bench/expanded_v1')
from perception.expanded_summary import names as curated_names
def gap(xs):
 n=b=0
 for x in xs:n=n+1 if x==0 else 0;b=max(b,n)
 return b
def main():
 rows=[]
 for p in [ROOT/'inputs'/n/'rgb_manifest.json' for n in curated_names()]:
  name=p.parent.name;out=ROOT/'detection_reviews'/name;out.mkdir(parents=True,exist_ok=True)
  old=json.loads((ROOT/'baseline'/name/'report.json').read_text());new=json.loads((ROOT/'locators'/name/'report.json').read_text());manifest=json.loads(p.read_text());oc=[len(f['hands']) for f in old['frames']];nc=[len(f['hands']) for f in new['frames']]
  rows.append({'example':name,'old_output':sum(x>0 for x in oc),'new_output':sum(x>0 for x in nc),'old_gap':gap(oc),'new_gap':gap(nc),'old_hands':sum(oc),'new_hands':sum(nc),'accuracy':None})
  if (out/'complete.json').exists():continue
  tiles=[]
  with imageio.get_writer(out/'old_new.mp4',fps=manifest['playback_fps'],codec='libx264',macro_block_size=1) as writer:
   for i,fr in enumerate(manifest['frames']):
    im=Image.open(p.parent/fr['image']).convert('RGB');canvas=Image.new('RGB',(1440,820),'#14202e');d=ImageDraw.Draw(canvas)
    for j,r in enumerate([old,new]):
     pic=im.copy();dr=ImageDraw.Draw(pic);hs=r['frames'][i]['hands']
     for h in hs:
      if 'predicted_box' in h:b=h['predicted_box']
      else:xy=np.array(h['xy']);b=np.r_[xy.min(0),xy.max(0)].tolist()
      dr.rectangle(b,outline='#ffaa44' if j==0 else '#44eeaa',width=4)
     tile=ImageOps.contain(pic,(710,720));canvas.paste(tile,(j*720+(720-tile.width)//2,60+(720-tile.height)//2));d.text((j*720+12,12),f'{name} | frame {i} | '+('OLD MediaPipe' if j==0 else 'NEW hand detector')+f' | {len(hs)} hands',fill='white')
    d.text((12,790),'Prediction count is NOT accuracy. Empty output may mean hands are outside the image. NO GT / no gap filling.',fill='white')
    writer.append_data(np.asarray(canvas))
    if i in [0,29,59,89,119,149]:canvas.save(out/f'{i:06d}.png',compress_level=1);tiles.append(canvas.resize((720,410)))
  with imageio.get_reader(out/'old_new.mp4') as v:assert v.count_frames()==150
  board=Image.new('RGB',(1440,1230),'#14202e')
  for j,t in enumerate(tiles):board.paste(t,(j%2*720,j//2*410))
  board.save(out/'overview.png',compress_level=1);(out/'complete.json').write_text(json.dumps({'frames_verified':150,'predictions_unchanged':True}));print('DETECT_REVIEW',name,flush=True)
 fig,axes=plt.subplots(1,2,figsize=(16,10));y=np.arange(len(rows));labels=[r['example'] for r in rows]
 for ax,ks,title in zip(axes,[('old_output','new_output'),('old_gap','new_gap')],['Frames with at least one prediction / 150 (NOT accuracy)','Longest all-empty run (may be true absence)']):
  for off,key,color,label in [(-.18,ks[0],'#e5a44c','Old MediaPipe'),(.18,ks[1],'#29b6a4','New hand detector')]:
   ax.barh(y+off,[r[key] for r in rows],height=.35,color=color,label=label)
   for j,r in enumerate(rows):ax.text(r[key]+1,j+off,str(r[key]),va='center',fontsize=8)
  ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,165);ax.set_title(title);ax.legend(loc='lower right')
 fig.tight_layout();fig.savefig(ROOT/'detector_metrics.png',dpi=150);plt.close(fig)
 (ROOT/'detector_metrics.json').write_text(json.dumps(rows,indent=2))
 print('PAIRED_READY',len(rows),flush=True)
if __name__=='__main__':main()
