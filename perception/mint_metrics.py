"""No-GT diagnostics for the fixed MINT study, including gripper-relevant relative pinch gap."""
import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from smplx.vertex_ids import vertex_ids
from perception.expanded_summary import names,longest
ROOT=Path('artifacts/rgb_only/hand_bench');BASE=ROOT/'expanded_v1';MINT=ROOT/'mint_v1';TMP=ROOT/'temporal_v1'
def values(folder,method):
 result=np.full((150,2),np.nan);counts=[];ambiguous=0
 if method=='mint':
  z=np.load(folder/'decoded_camera_meshes.npz');mesh=z['vertices'];presence=z['present']
 for i in range(150):
  if method=='mint':v=mesh[i,presence[i]];side=np.flatnonzero(presence[i])
  else:
   p=folder/f'{i:06d}_predicted_mesh.npz'
   if not p.exists():counts.append(0);continue
   with np.load(p) as z:v=z['vertices'];side=z['right']
  counts.append(len(v))
  assert np.isfinite(v).all()
  for s in [0,1]:
   ids=np.flatnonzero(side==s)
   if len(ids)!=1:ambiguous+=len(ids)>1;continue
   x=v[ids[0]];radius=np.sqrt(np.mean(np.sum((x-x.mean(0))**2,axis=1)));gap=np.linalg.norm(x[vertex_ids['mano']['thumb']]-x[vertex_ids['mano']['index']]);result[i,s]=gap/radius
 return result,counts,ambiguous

def main():
 rows=[];html='<!doctype html><meta charset="utf-8"><style>body{background:#14202e;color:white;font:18px sans-serif;max-width:1500px;margin:25px auto}a{color:#6df}td,th{padding:9px;border:1px solid #567}img{max-width:100%}</style><h1>新模型MINT与现有方法：15段固定视频</h1><p>输入仅彩色图像，无目标训练、无GT评估。MINT是从视频直接预测双手及相机的模型；同一段视频的预测轮廓统一绘制。下面是诊断指标，不是准确率。</p><p>baseline=之前已完成的预测；label review=离线左右手标签复查。对照视频的标签明确区分两者；定量表分别列出。MINT预训练包含EPIC-KITCHENS，具体片段交集未知。<a href="report.md">中文结论</a> · <a href="metrics.csv">全部指标</a></p><table><tr><th>片段</th><th>连续视频与局部图</th><th>旧/MINT有输出帧</th><th>旧/MINT最长空帧</th></tr>'
 completed=[]
 for name in names():
  out=MINT/(name+'_w32')
  if not (out/'review/complete.json').exists():continue
  r=json.loads((out/'report.json').read_text());manifest=json.loads((BASE/'inputs'/name/'rgb_manifest.json').read_text());assert len(r['frames'])==150
  candidates=[('wilor_baseline',BASE/'meshes'/name/'wilor'),('hawor_baseline',BASE/'meshes'/name/'hawor')]
  for m in ['wilor','hawor']:
   f=TMP/'meshes'/name/m
   if (f/'report.json').exists() and 'summary' in json.loads((f/'report.json').read_text()):candidates.append((m+'_label_review',f))
  candidates.append(('mint',out));curves={};local=[]
  for method,folder in candidates:
   curve,counts,ambiguity=values(folder,method);curves[method]=curve;diff=np.abs(np.diff(curve,axis=0));validdiff=diff[np.isfinite(diff)]
   row={'example':name,'dataset':name.split('_')[0],'method':method,'frames':150,'output_frames':sum(c>0 for c in counts),'output_percent':100*sum(c>0 for c in counts)/150,'hands':sum(counts),'frames_two_plus':sum(c>=2 for c in counts),'longest_empty_frames':longest(c==0 for c in counts),'longest_empty_seconds':longest(c==0 for c in counts)/manifest['playback_fps'],'ambiguous_side_frames':int(ambiguity),'relative_pinch_step_p50':float(np.median(validdiff)) if len(validdiff) else None,'relative_pinch_step_p95':float(np.percentile(validdiff,95)) if len(validdiff) else None,'pinch_valid_adjacent_pairs':int(len(validdiff)),'accuracy':None};rows.append(row);local.append(row)
  fig,axes=plt.subplots(2,1,figsize=(14,7),sharex=True)
  for side,ax in enumerate(axes):
   for method,curve in curves.items():ax.plot(np.arange(150)/manifest['playback_fps'],curve[:,side],label=method,alpha=.8,linewidth=1.4)
   ax.set_ylabel(('LEFT' if side==0 else 'RIGHT')+' gap / hand radius');ax.grid(alpha=.25);ax.legend(ncol=3,fontsize=8)
  axes[0].set_title(name+' | predicted thumb-index gap; NOT metric accuracy or pure jitter');axes[1].set_xlabel('Video time (s); missing/ambiguous predictions stay blank');fig.tight_layout();fig.savefig(out/'review/pinch_gap.png',dpi=140);plt.close(fig)
  old=local[0];new=local[-1];rel=name+'_w32/review/';html+=f'<tr><td>{name}</td><td><a href="{rel}comparison.mp4">同步视频</a> · <a href="{rel}hand_closeups_frame99.png">指尖放大</a> · <a href="{rel}pinch_gap.png">两指间距曲线</a></td><td>{old["output_frames"]}/{new["output_frames"]}</td><td>{old["longest_empty_frames"]}/{new["longest_empty_frames"]}</td></tr>';completed.append(name)
 html+='</table><p>两指间距除以手的均方根半径，只表示相对张合，不是毫米；差分包含真实动作及误差，不作为精度排名。左右手跟踪使用未来帧，非实时。视频侧视与世界轨迹未验证。</p>'
 (MINT/'index.html').write_text(html)
 with (MINT/'metrics.csv').open('w') as f:
  if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 result={'completed_examples':completed,'gt_evaluation':False,'accuracy_evaluated':False,'metrics':rows,'pinch_definition':'Euclidean distance between MANO thumb and index tip vertices, divided by RMS centered vertex radius. Vertex IDs from installed smplx.vertex_ids: '+str(vertex_ids['mano'])+'; no physical units. Adjacent differences exclude gaps and ambiguous sides, but still include real motion.'}
 (MINT/'metrics.json').write_text(json.dumps(result,indent=2))
 if completed:
  fig,axes=plt.subplots(1,2,figsize=(15,10));y=np.arange(len(completed))
  for ax,key,title in zip(axes,['output_frames','longest_empty_frames'],['Frames with output / 150 (NOT accuracy)','Longest empty run (may be true absence)']):
   for off,method,color,label in [(-.18,'wilor_baseline','#dc9946','WiLoR baseline'),(.18,'mint','#9467bd','MINT')]:
    vals=[next(v[key] for v in rows if v['example']==n and v['method']==method) for n in completed];ax.barh(y+off,vals,height=.34,color=color,label=label)
    for j,v in enumerate(vals):ax.text(v+1,j+off,str(v),fontsize=8,va='center')
   ax.set_yticks(y,completed);ax.invert_yaxis();ax.set_xlim(0,165);ax.set_title(title);ax.legend(loc='lower right')
  fig.tight_layout();fig.savefig(MINT/'output_metrics.png',dpi=140);plt.close(fig)
 print('METRICS_READY',len(completed))
if __name__=='__main__':main()
