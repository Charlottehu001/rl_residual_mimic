"""Visualize licensed MANO templates; explicitly NOT image inference."""
import inspect
import numpy as np
if not hasattr(inspect, 'getargspec'):
    inspect.getargspec = inspect.getfullargspec
for name, value in {'bool': bool, 'int': int, 'float': float, 'complex': complex, 'object': object, 'str': str, 'unicode': str}.items():
    if name not in np.__dict__:
        setattr(np, name, value)
from pathlib import Path
import hashlib,json
import smplx,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

out=Path('artifacts/rgb_only/hand_bench/mano_install_v1');out.mkdir(parents=True,exist_ok=True)
fig=plt.figure(figsize=(12,5));records=[]
for i,right in enumerate([False,True]):
    name='MANO_RIGHT.pkl' if right else 'MANO_LEFT.pkl'
    model=smplx.MANO('tools/mano',is_rhand=right,use_pca=False,flat_hand_mean=True)
    with torch.no_grad():v=model().vertices[0].numpy()
    ax=fig.add_subplot(1,2,i+1,projection='3d')
    ax.add_collection3d(Poly3DCollection(v[model.faces],facecolor='#91c9e8',edgecolor='#426477',linewidth=.15))
    center=(v.max(0)+v.min(0))/2;r=np.ptp(v,axis=0).max()*.55
    ax.set_xlim(center[0]-r,center[0]+r);ax.set_ylim(center[1]-r,center[1]+r);ax.set_zlim(center[2]-r,center[2]+r)
    ax.set_box_aspect((1,1,1));ax.view_init(elev=75,azim=-90);ax.set_axis_off();ax.set_title(('LEFT' if not right else 'RIGHT')+' | template only')
    records.append({'name':name,'sha256':hashlib.sha256((Path('tools/mano')/name).read_bytes()).hexdigest(),'vertices':len(v),'triangles':len(model.faces),'finite':bool(np.isfinite(v).all())})
fig.suptitle('MANO installation check - NOT an RGB prediction\nGeneric template coordinates; not measured hand size',fontsize=13)
fig.savefig(out/'templates.png',dpi=150,bbox_inches='tight');plt.close(fig)
(out/'report.json').write_text(json.dumps({'source':'user-provided rl/mano_v1_2.zip','image_inference':False,'templates':records},indent=2))
print(json.dumps(records),flush=True)
