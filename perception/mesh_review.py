"""Reframe predicted side views without changing predicted geometry."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from pathlib import Path
import argparse,json
import numpy as np
import torch
from PIL import Image
from yacs.config import CfgNode
from hamer.utils.renderer import Renderer
import imageio.v2 as imageio
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--frame',default=None);a=p.parse_args()
cfg=CfgNode({'EXTRA':{'FOCAL_LENGTH':5000},'MODEL':{'IMAGE_SIZE':256,'IMAGE_MEAN':[.485,.456,.406],'IMAGE_STD':[.229,.224,.225]}})
report=json.loads((a.source/'report.json').read_text())
out=a.source/'review_centered';out.mkdir(exist_ok=True)
records=report['frames'] if a.frame is None else [r for r in report['frames'] if Path(r['image']).stem==a.frame]
writer=imageio.get_writer(out/'continuous.mp4',fps=30 if report['source']=='hot3d' else 29.97002997002997,codec='libx264',macro_block_size=1) if a.frame is None else None
white=(torch.ones((3,256,256))-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
for r in records:
 stem=Path(r['image']).stem;im=Image.open(a.source/(stem+'_viz.png')).convert('RGB');mp=a.source/(stem+'_predicted_mesh.npz')
 if mp.exists():
  with np.load(mp) as m:
   renderer=Renderer(cfg,faces=m['faces'])
   for j,(v,right) in enumerate(zip(m['vertices'][:2],m['right'][:2])):
    v=v.copy();v[:,0]*=2*int(right)-1;v-=v.mean(0)
    distance=float(np.ptp(v,axis=0).max()*5000/256*1.8)
    side=renderer(v,np.array([0.,0.,distance]),white,side_view=True,mesh_base_color=(.55,.8,1.),scene_bg_color=(1,1,1))
    tile=Image.fromarray((np.clip(side,0,1)*255).astype('uint8')).resize((227,227))
    im.paste(tile,(j*700+463,590))
 im.save(out/(stem+'_viz.png'))
 if writer:writer.append_data(np.asarray(im))
if writer:
 writer.close()
 with imageio.get_reader(out/'continuous.mp4') as v:assert v.count_frames()==len(records)
(out/'render_note.json').write_text(json.dumps({'geometry_modified':False,'change':'Side-view translation removed and viewing distance chosen to fit predicted mesh; main overlay unchanged.','frames':len(records)},indent=2))
print(out)
