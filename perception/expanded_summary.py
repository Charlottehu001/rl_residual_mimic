"""Auditable final curated metrics. GT is never loaded; stability is not accuracy."""
import json,csv,hashlib
from pathlib import Path
import numpy as np
ROOT=Path('artifacts/rgb_only/hand_bench/expanded_v1')
METHODS=['hamer','wilor','hamba','mobrecon','hawor']
def names():
 p=json.loads((ROOT/'curated_plan.json').read_text())
 return ['hot3d_'+x for x in p['hot3d']]+[f'oakink2_{i:02d}' for i in range(1,6)]+['epic_'+x for x in p['epic_kitchens']]
def longest(xs):
 n=b=0
 for x in xs:n=n+1 if x else 0;b=max(b,n)
 return b
def pct(xs,q):return float(np.percentile(xs,q)) if len(xs) else None
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def temporal(meshdir,report):
 previous={};changes=[];pairs=0
 for i,frame in enumerate(report['frames']):
  current={};n=frame['hand_count']
  if n:
   with np.load(meshdir/f'{i:06d}_predicted_mesh.npz') as z:
    v=z['vertices'];assert v.shape==(n,778,3) and np.isfinite(v).all()
    assert np.isfinite(z['camera_translation']).all()
    for side in [0,1]:
     ix=np.flatnonzero(z['right']==side)
     if len(ix)!=1:continue
     a=v[ix[0]].astype(float);a-=a.mean(0);radius=np.sqrt(np.mean(np.sum(a*a,axis=1)))
     if radius<=1e-12:raise ValueError('Degenerate mesh')
     a/=radius;current[side]=a
     if side in previous:changes.append(float(np.sqrt(np.mean(np.sum((a-previous[side])**2,axis=1)))*100));pairs+=1
  previous=current
 return {'temporal_pairs':pairs,'pose_shape_change_p50_percent_radius':pct(changes,50),'pose_shape_change_p95_percent_radius':pct(changes,95)}
def main():
 rows=[];detection=[];missing=[];framehashes=[]
 for name in names():
  src=ROOT/'inputs'/name;mp=src/'rgb_manifest.json'
  if not mp.exists():missing.append(name+':input');continue
  manifest=json.loads(mp.read_text());assert manifest['annotation_payloads_read'] is False and len(manifest['frames'])==150
  for f in manifest['frames']:
   assert sha(src/f['image'])==f['input_sha256'];framehashes.append(f['input_sha256'])
  dr=[]
  for folder in ['baseline','locators']:
   p=ROOT/folder/name/'report.json'
   if not p.exists():missing.append(name+':'+folder);break
   r=json.loads(p.read_text());assert r['gt_inputs_used'] is False and r['manifest_sha256']==sha(mp);dr.append(r)
  if len(dr)==2:
   counts=[[len(f['hands']) for f in r['frames']] for r in dr]
   detection.append({'example':name,'old_output':sum(x>0 for x in counts[0]),'new_output':sum(x>0 for x in counts[1]),'old_gap':longest(x==0 for x in counts[0]),'new_gap':longest(x==0 for x in counts[1]),'old_hands':sum(counts[0]),'new_hands':sum(counts[1])})
  for method in METHODS:
   md=ROOT/'meshes'/name/method;p=md/'report.json'
   if not p.exists():missing.append(name+':'+method);continue
   r=json.loads(p.read_text())
   if 'summary' not in r:missing.append(name+':'+method);continue
   assert r['gt_inputs_used'] is False and r['network_finetuned'] is False and r['manifest_sha256']==sha(mp)
   assert len(r['frames'])==150 and r['summary']['video_frames_verified']==150
   assert r['locator_sha256']==sha(ROOT/'locators'/name/'report.json')
   for f,source in zip(r['frames'],manifest['frames']):assert f['input_sha256']==source['input_sha256']
   # Correct disclosure for existing runs; predictions remain byte-for-byte unchanged.
   if method=='mobrecon':
    r['target_optimization']=True;r['optimization_note']='Geometric camera translation fitted to this network\'s predicted 2D joints; no target network training or dataset labels.'
   if method=='hawor':r['pretraining_overlap']='Official training configuration includes HOT3D and DexYCB; exact clip overlap unknown. Not an unseen-data claim.'
   for f in r['frames']:f.pop('first_frame_includes_warmup',None)
   r['timing_note']='First scalar model call omitted from timing statistics. Concurrent execution; diagnostic only. HaWoR segment timings include RGB IO/crops/padding and are incomparable.'
   p.write_text(json.dumps(r,indent=2))
   counts=[f['hand_count'] for f in r['frames']];times=[t for f in r['frames'] for t in f['mesh_forward_ms']][1:]
   row={'example':name,'dataset':name.split('_')[0],'method':method,'frames':150,'output_frames':sum(x>0 for x in counts),'output_percent':100*sum(x>0 for x in counts)/150,'mesh_hands':sum(counts),'longest_empty_frames':longest(x==0 for x in counts),'longest_empty_seconds':longest(x==0 for x in counts)/manifest['playback_fps'],'frames_2plus':sum(x>=2 for x in counts),'forward_p50_ms':pct(times,50),'forward_p95_ms':pct(times,95),'mesh_integrity_pass':True,'accuracy':None}
   row.update(temporal(md,r));rows.append(row)
 aggregate=[]
 for ds in ['hot3d','oakink2','epic']:
  a=[r for r in detection if r['example'].startswith(ds+'_')]
  aggregate.append({'dataset':ds,'examples':len(a),'frames':150*len(a),'old_output':sum(r['old_output'] for r in a),'new_output':sum(r['new_output'] for r in a),'old_max_empty':max((r['old_gap'] for r in a),default=0),'new_max_empty':max((r['new_gap'] for r in a),default=0)})
 result={'requested_runs':75,'completed_runs':len(rows),'missing':missing,'gt_evaluation':False,'accuracy_evaluated':False,'input_frames':len(framehashes),'unique_rgb_hashes':len(set(framehashes)),'selection':'Exploratory RGB content selection, not held-out independent benchmark','detection':detection,'dataset_detection_summary':aggregate,'mesh_metrics':rows,'temporal_definition':'For exactly one predicted mesh per side in two adjacent frames, subtract vertex centroid, divide by RMS vertex radius, then RMS vertex displacement *100. Gaps and ambiguous duplicate side predictions excluded. Includes real pose/camera rotation and errors: not pure jitter or accuracy; lower is NOT necessarily better.'}
 (ROOT/'final_metrics.json').write_text(json.dumps(result,indent=2))
 for filename,data in [('mesh_metrics.csv',rows),('detector_curated.csv',detection)]:
  with (ROOT/filename).open('w') as f:
   if data:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 print(json.dumps({k:result[k] for k in ['completed_runs','missing','input_frames','unique_rgb_hashes','dataset_detection_summary']},indent=2))
if __name__=='__main__':main()
