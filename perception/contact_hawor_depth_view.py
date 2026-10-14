"""Readable orthographic side evidence from already saved geometry assumptions."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image,ImageDraw,ImageFont
from perception.contact_hawor_bridge import OUT
from perception.cup_body_proxy import FONT,camera_geometry
import trimesh

def main():
    dest=OUT/'depth_audit';r=json.loads((dest/'report.json').read_text());z=np.load(OUT/'hand_camera.npz')
    h=z['vertices'][49];radius=r['hand_radius'];center=h.mean(0);params=r['best_shape_fit']['parameters'][:2]+r['frame_projection_fit']
    cases=[];allpoints=[(h-center)/radius]
    for case in r['hypotheses']:
        v,f,_,_,_=camera_geometry(params,float(np.median(h[:,2]))*case['object_depth_factor'],z['K'])
        near,dist,_=trimesh.proximity.closest_point_naive(trimesh.Trimesh(v,f,process=False),h[[745,317,444,556,673]])
        np.testing.assert_allclose(dist/radius,case['tip_gap_hand_radii'])
        cases.append(((v-center)/radius,f,(near-center)/radius));allpoints.append((v-center)/radius)
    pts=np.concatenate(allpoints);lo=pts.min(0)-.4;hi=pts.max(0)+.4
    fig,axs=plt.subplots(1,3,figsize=(15,5),dpi=100)
    hh=(h-center)/radius;tip=hh[[745,317,444,556,673]]
    for ax,(v,f,near) in zip(axs,cases):
        ax.add_collection(PolyCollection(hh[z['faces']][:,:,[2,1]],facecolor='#dca06b',alpha=.07,linewidths=0))
        ax.add_collection(PolyCollection(v[f][:,:,[2,1]],facecolor='#58bbe6',alpha=.15,linewidths=0))
        ax.scatter(tip[:,2],tip[:,1],c='#cf352b',s=25,zorder=4)
        for a,b in zip(tip,near):ax.plot([a[2],b[2]],[a[1],b[1]],c='#cf352b',lw=2)
        ax.set_xlim(lo[2],hi[2]);ax.set_ylim(hi[1],lo[1]);ax.set_aspect('equal');ax.set_xlabel('Camera depth / predicted hand radius');ax.set_ylabel('Camera vertical / predicted hand radius');ax.grid(alpha=.2)
    fig.tight_layout();fig.canvas.draw();arr=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy();plt.close(fig)
    board=Image.new('RGB',(1500,720),'#14202e');board.paste(Image.fromarray(arr),(0,145));d=ImageDraw.Draw(board);font=ImageFont.truetype(FONT,23)
    d.text((15,12),'侧面看深度歧义：同样的二维轮廓，不同的三维距离',font=font,fill='white')
    d.text((15,53),'橙：固定预测手；蓝：杯身近似；红线：最近表面距离。不是相机实拍侧视图。',font=font,fill='white')
    for j,case in enumerate(r['hypotheses']):d.text((j*500+15,103),f"深度×{case['object_depth_factor']} | 最近距离 {case['minimum_tip_gap_hand_radii']:.3f}手半径",font=font,fill='#ffe099')
    d.text((15,665),'中间的接近依赖深度假设；无法据此确认人手接触。缺杯把、手投影偏差也仍存在。',font=font,fill='#ffe099')
    board.save(dest/'depth_side_view.jpg',quality=95)

if __name__=='__main__':main()
