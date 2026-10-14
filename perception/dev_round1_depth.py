"""RGB-only MoGe-2 point maps and background Sim(3) camera-motion hypotheses."""
import argparse,json,sys,subprocess,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from perception.dev_round1 import ROOT,DEV,CLIPS
from perception.dev_identity_pipeline import sha,dump

MODEL=Path('tools/rgb_models/MoGe2')
FRAMES=list(range(0,150,5))+[149]

def download():
    from huggingface_hub import HfApi,hf_hub_download
    MODEL.mkdir(exist_ok=True)
    lock=MODEL/'revision.json'
    repo='Ruicheng/moge-2-vitl-normal'
    if lock.exists():revision=json.loads(lock.read_text())['revision']
    else:
        revision=HfApi(token=False).model_info(repo).sha
        dump(lock,dict(repo=repo,revision=revision,license='MIT according to official model card',source='https://huggingface.co/'+repo))
    path=hf_hub_download(repo,filename='model.pt',revision=revision,local_dir=MODEL,token=False)
    d=json.loads(lock.read_text());d['checkpoint_sha256']=sha(path);dump(lock,d)
    print('DEPTH_DOWNLOADED',d,flush=True)

def infer():
    sys.path[:0]=['tools/MoGe','tools/utils3d-moge']
    import torch
    from moge.model.v2 import MoGeModel
    torch.set_num_threads(4);torch.manual_seed(0)
    out=ROOT/'depth';out.mkdir(exist_ok=True)
    protocol=dict(model=json.loads((MODEL/'revision.json').read_text()),source_commit=subprocess.check_output(['git','-C','tools/MoGe','rev-parse','HEAD'],text=True).strip(),utils_commit=subprocess.check_output(['git','-C','tools/utils3d-moge','rev-parse','HEAD'],text=True).strip(),implementation_sha256=sha(__file__),frames=FRAMES,input_size=512,resolution_level=9,fov_input=None,gt_used=False,network_training=False,metric_scale='learned prediction, not verified physical scale',camera_model='predicted pinhole; source fisheye distortion not corrected')
    pp=out/'protocol.json'
    if pp.exists():assert json.loads(pp.read_text())==protocol
    else:dump(pp,protocol)
    model=MoGeModel.from_pretrained(MODEL/'model.pt').cuda().eval().requires_grad_(False)
    for clip in CLIPS:
        dest=out/clip;dest.mkdir(exist_ok=True);manifest=json.loads((DEV/clip/'input/rgb_manifest.json').read_text())
        for f in FRAMES:
            target=dest/f'{f:06d}.npz';src=DEV/clip/'input'/f'{f:06d}.png'
            assert sha(src)==manifest['frames'][f]['input_sha256']
            if target.exists():
                stamp=json.loads(target.with_suffix('.json').read_text());assert stamp['protocol_sha256']==sha(pp) and stamp['npz_sha256']==sha(target)
                continue
            image=np.asarray(Image.open(src).convert('RGB').resize((512,512)))
            tensor=torch.from_numpy(image.copy()).float().cuda().permute(2,0,1)/255
            with torch.inference_mode():pred=model.infer(tensor,resolution_level=9,use_fp16=True)
            values={k:v.detach().float().cpu().numpy() for k,v in pred.items() if k in ('points','depth','intrinsics','mask','normal')}
            values['mask']=values['mask']>0
            np.savez_compressed(target,**values)
            dump(target.with_suffix('.json'),dict(rgb_sha256=sha(src),npz_sha256=sha(target),protocol_sha256=sha(pp)))
            print('DEPTH',clip,f,flush=True)
    dump(out/'report.json',dict(clips=CLIPS,frames_per_clip=len(FRAMES),completed_maps=len(CLIPS)*len(FRAMES),gt_used=False,physical_scale_verified=False))

def similarity(a,b):
    """Fit b = scale * a @ R.T + t, rejecting degenerate correspondences."""
    ac=a-a.mean(0);bc=b-b.mean(0)
    if len(a)<3 or np.linalg.matrix_rank(ac,tol=1e-7)<2:raise ValueError('degenerate')
    u,s,vt=np.linalg.svd(bc.T@ac/len(a));sign=np.ones(3)
    if np.linalg.det(u@vt)<0:sign[-1]=-1
    R=(u*sign)@vt;scale=float((s*sign).sum()/np.mean(np.sum(ac*ac,axis=1)))
    T=np.eye(4);T[:3,:3]=scale*R;T[:3,3]=b.mean(0)-scale*R@a.mean(0)
    return T

def apply(T,p):return p@T[:3,:3].T+T[:3,3]

def robust_similarity(a,b):
    if len(a)<30:return None,dict(matches=len(a),reason='insufficient_background_matches')
    rng=np.random.default_rng(0);threshold=max(.015,.03*float(np.median(np.linalg.norm(b,axis=1))));best=np.zeros(len(a),bool)
    for _ in range(256):
        ids=rng.choice(len(a),3,replace=False)
        try:T=similarity(a[ids],b[ids])
        except ValueError:continue
        scale=float(np.cbrt(np.linalg.det(T[:3,:3])))
        if not .77<scale<1.30:continue
        good=np.linalg.norm(apply(T,a)-b,axis=1)<threshold
        if good.sum()>best.sum():best=good
    if best.sum()<30 or best.mean()<.3:return None,dict(matches=len(a),inliers=int(best.sum()),reason='background_ransac_rejected')
    T=similarity(a[best],b[best]);err=np.linalg.norm(apply(T,a[best])-b[best],axis=1)
    return T,dict(matches=len(a),inliers=int(best.sum()),inlier_fraction=float(best.mean()),median_error_m=float(np.median(err)),threshold_m=threshold,scale=float(np.cbrt(np.linalg.det(T[:3,:3]))))

def motion():
    out=ROOT/'motion';out.mkdir(exist_ok=True);sift=cv2.SIFT_create(nfeatures=5000);bf=cv2.BFMatcher()
    for clip in CLIPS:
        case=DEV/clip;ir=json.loads((case/'identity_tracks/report.json').read_text());loc=json.loads((case/'locator/report.json').read_text());masks=[np.load(case/'identity_tracks'/f'track_{g[0]:02d}.npz')['masks'] for g in ir['temporal_hypothesis_groups']]
        prev=None;Tworld=np.eye(4);segment=0;rows=[]
        for f in FRAMES:
            rgb=np.asarray(Image.open(case/'input'/f'{f:06d}.png').convert('RGB').resize((512,512)))
            z=np.load(ROOT/'depth'/clip/f'{f:06d}.npz');points=z['points'];valid=z['mask']&np.isfinite(points).all(-1)
            bg=valid.copy();scaled=[]
            for m in masks:
                mm=cv2.resize(m[f].astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST)>0;scaled.append(mm);bg&=~cv2.dilate(mm.astype(np.uint8),np.ones((15,15),np.uint8)).astype(bool)
            for hand in loc['frames'][f]['hands']:
                b=np.array(hand['predicted_box'])*512/960;lo=np.maximum(np.floor(b[:2]-20).astype(int),0);hi=np.minimum(np.ceil(b[2:]+20).astype(int),512);bg[lo[1]:hi[1],lo[0]:hi[0]]=False
            kp,desc=sift.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(bg*255).astype(np.uint8));edge=dict(reference=True)
            if prev is not None:
                pk,pd,pp=prev;a=[];b=[]
                if pd is not None and desc is not None:
                    for pair in bf.knnMatch(desc,pd,k=2):
                        if len(pair)!=2:continue
                        m,n=pair
                        if m.distance>=.7*n.distance:continue
                        x,y=np.clip(np.round(kp[m.queryIdx].pt).astype(int),0,511);px,py=np.clip(np.round(pk[m.trainIdx].pt).astype(int),0,511)
                        if np.isfinite(points[y,x]).all() and np.isfinite(pp[py,px]).all():a.append(points[y,x]);b.append(pp[py,px])
                T,edge=robust_similarity(np.asarray(a),np.asarray(b))
                if T is None:segment+=1;Tworld=np.eye(4)
                else:Tworld=Tworld@T
            tracks=[]
            for gi,mask in enumerate(scaled):
                eroded=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0;pts=points[eroded&valid]
                if len(pts)<20:tracks.append(dict(group=gi,valid=False,reason='insufficient_surface_points'));continue
                median=np.median(pts,axis=0);world=apply(Tworld,pts)
                tracks.append(dict(group=gi,valid=True,visible_surface_center_camera=median.tolist(),visible_surface_center_reference=np.median(world,axis=0).tolist(),camera_spans_p05_p95=(np.quantile(pts,.95,axis=0)-np.quantile(pts,.05,axis=0)).tolist(),points=int(len(pts))))
            rows.append(dict(frame=f,segment=segment,camera_to_segment_reference=Tworld.tolist(),edge=edge,objects=tracks))
            prev=(kp,desc,points)
        dump(out/(clip+'.json'),dict(clip=clip,frames=rows,segments=segment+1,gt_used=False,method='SIFT + predicted point maps + background Sim3 RANSAC; dynamic masks and predicted hand boxes excluded',limitation='Visible surface center is not rigid-object origin. Scale drift and fisheye distortion remain. Disconnected segments never silently joined.',full_6d_object_pose_recovered=False,physical_execution_approved=False))
        print('MOTION',clip,'segments',segment+1,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['download','infer','motion']);a=p.parse_args()
    globals()[a.stage]()

if __name__=='__main__':main()
