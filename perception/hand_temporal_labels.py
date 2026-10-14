"""Offline RGB-predicted box association and conservative side voting; no gap filling."""
import argparse,copy,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

def overlap(a,b):
 lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);inter=np.prod(np.maximum(0,hi-lo));return inter/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter+1e-9)
def associate(frames,max_gap=2,min_votes=5,min_majority=.75):
 tracks=[];active={}
 for i,frame in enumerate(frames):
  hands=frame['hands'];ids=[t for t,last in active.items() if i-last<=max_gap];cost=np.full((len(ids),len(hands)),1e6)
  for j,t in enumerate(ids):
   prev=tracks[t][-1];a=np.array(prev[2]['predicted_box'],float);ca=(a[:2]+a[2:])/2;scale=np.linalg.norm(a[2:]-a[:2])
   for k,h in enumerate(hands):
    b=np.array(h['predicted_box'],float);dist=np.linalg.norm((b[:2]+b[2:])/2-ca)/max(scale,1);iou=overlap(a,b)
    if iou>=.1 and dist<=.65:cost[j,k]=1-iou+.25*dist
  assignment={}
  if cost.size:
   rr,cc=linear_sum_assignment(cost)
   for j,k in zip(rr,cc):
    if cost[j,k]<1e5:assignment[k]=ids[j]
  for k,h in enumerate(hands):
   t=assignment.get(k)
   if t is None:t=len(tracks);tracks.append([])
   tracks[t].append((i,k,h));active[t]=i
 result=copy.deepcopy(frames);summary=[];changed=0
 for tid,track in enumerate(tracks):
  votes={s:sum(float(h.get('detection_score',h['handedness_score'])) for _,_,h in track if h['handedness']==s) for s in ['Left','Right']}
  side=max(votes,key=votes.get);fraction=votes[side]/max(sum(votes.values()),1e-9);stable=len(track)>=min_votes and fraction>=min_majority
  for i,k,h in track:
   x=result[i]['hands'][k];x['raw_handedness']=h['handedness'];x['track_id']=tid;x['side_vote_fraction']=fraction;x['side_resolution']='whole_track_weighted_vote' if stable else 'unresolved_keep_raw'
   if stable:x['handedness']=side
   changed+=x['handedness']!=h['handedness']
  summary.append({'track_id':tid,'start':track[0][0],'end':track[-1][0],'observations':len(track),'vote_fraction':fraction,'resolved':stable,'side':side if stable else None,'raw_label_switches':sum(a[2]['handedness']!=b[2]['handedness'] for a,b in zip(track,track[1:]))})
 return result,summary,changed

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();d=json.loads(a.input.read_text());assert d['method']=='wilor_detector' and not d['gt_inputs_used'] and not d['network_finetuned']
 frames,tracks,changed=associate(d['frames']);out=copy.deepcopy(d);out['frames']=frames;out['metadata']['temporal_side_review']={'source_report_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),'offline_uses_future_frames':True,'association':'one-to-one Hungarian box IoU and normalized center distance; no side in matching cost','max_frame_distance':2,'min_iou':.1,'max_normalized_distance':.65,'minimum_observations':5,'minimum_weighted_majority':.75,'no_boxes_added_removed_or_moved':True,'no_gap_filling':True,'no_assumption_one_left_one_right':True,'accuracy':None};out['side_review']={'changed_labels':changed,'tracks':tracks,'same_side_multi_frames_before':sum(len(f['hands'])>len(set(h['handedness'] for h in f['hands'])) for f in d['frames']),'same_side_multi_frames_after':sum(len(f['hands'])>len(set(h['handedness'] for h in f['hands'])) for f in frames)}
 for old,new in zip(d['frames'],frames):
  assert len(old['hands'])==len(new['hands'])
  for x,y in zip(old['hands'],new['hands']):assert x['predicted_box']==y['predicted_box']
 a.output.parent.mkdir(parents=True,exist_ok=True)
 if a.output.exists():raise FileExistsError(a.output)
 a.output.write_text(json.dumps(out,indent=2));print({k:v for k,v in out['side_review'].items() if k!='tracks'})
if __name__=='__main__':main()
