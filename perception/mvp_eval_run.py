"""Five-model inference reads only locked canonical RGB crops, never source GT."""
from perception.mesh_benchmark import load_model, ROOT as REPO
from perception.mvp_eval_prepare import ROOT, METHODS, sha
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
import cv2
from PIL import Image,ImageDraw
import imageio.v2 as imageio

def load_hawor():
    repo=REPO/'tools/HaWoR';sys.path.insert(0,str(repo))
    from hawor.configs import get_config
    from lib.models.hawor import HAWOR
    cfg=get_config(str(repo/'weights/hawor/model_config.yaml'));cfg.defrost()
    cfg.MANO.MODEL_PATH=str(REPO/'tools/mano');cfg.MANO.MEAN_PARAMS=str(repo/'_DATA/data/mano_mean_params.npz')
    cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS=None;cfg.freeze()
    model=HAWOR(cfg);ckpt=repo/'weights/hawor/checkpoints/hawor.ckpt'
    state=torch.load(ckpt,map_location='cpu',weights_only=False,mmap=True)['state_dict']
    result=model.load_state_dict(state,strict=False)
    assert not set(dict(model.named_parameters())).intersection(result.missing_keys)
    return model.eval().cuda(),cfg,dict(checkpoint_sha256=sha(ckpt),pretraining='HOT3D in training config; exact overlap unknown')

def tensor(r,cfg):
    p=ROOT/r['crop'];assert sha(p)==r['crop_sha256']
    im=np.array(Image.open(p).convert('RGB'))
    size=cfg.MODEL.IMAGE_SIZE
    if size!=256:im=cv2.resize(im,(size,size),interpolation=cv2.INTER_LINEAR)
    x=im.astype(np.float32)/255
    x=(x-np.array(cfg.MODEL.IMAGE_MEAN,dtype=np.float32))/np.array(cfg.MODEL.IMAGE_STD,dtype=np.float32)
    return torch.from_numpy(x.transpose(2,0,1).copy())

def visual(rows,vs,js,cs,faces,focal,size,out,clip):
    # Projection is model-assumed crop camera, not calibrated geometry.
    byframe={}
    for i,r in enumerate(rows):byframe.setdefault(r['frame'],[]).append(i)
    with imageio.get_writer(out/f'{clip}.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        for fi in range(150):
            canvas=Image.new('RGB',(1024,300),'#14202e');d=ImageDraw.Draw(canvas)
            d.text((8,5),f'{out.name} | {clip} frame {fi} | shared crops / predicted mesh | NOT GT',fill='white')
            for k,ii in enumerate(byframe.get(fi,[])):
                r=rows[ii];im=np.array(Image.open(ROOT/r['crop']).convert('RGB'));overlay=im.copy()
                pts=vs[ii]+cs[ii];uv=pts[:,:2]/np.maximum(pts[:,2:],1e-6)*focal+size/2
                uv=uv*256/size
                polys=np.clip(uv[faces],-2048,2048).astype(np.int32)
                cv2.polylines(overlay,list(polys),True,(60,210,245),1,cv2.LINE_AA)
                canvas.paste(Image.fromarray(im),(k*512,35));canvas.paste(Image.fromarray(overlay),(k*512+256,35))
            writer.append_data(np.array(canvas))
            if fi==75:canvas.save(out/f'{clip}_preview.jpg',quality=94)

def main():
    global ROOT
    p=argparse.ArgumentParser();p.add_argument('--method',choices=METHODS,required=True);p.add_argument('--root',type=Path);a=p.parse_args()
    if a.root is not None:ROOT=a.root
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    lock=json.loads((ROOT/'input_lock.json').read_text())
    for name,digest in lock.items():assert sha(ROOT/name)==digest
    data=json.loads((ROOT/'inputs.json').read_text());protocol=json.loads((ROOT/'protocol.json').read_text())
    out=ROOT/'predictions'/a.method;out.mkdir(parents=True,exist_ok=False)
    model,cfg,meta=load_hawor() if a.method=='hawor' else load_model(a.method)
    meta.update(method=a.method,input_lock_sha256=sha(ROOT/'input_lock.json'),gt_read=False,network_finetuned=False,
                source_code_sha256=sha(Path(__file__)),joint_order='wrist,thumb,index,middle,ring,little; 4 joints per finger',clips=[])
    faces=np.asarray(model.mano.faces)
    if a.method=='mobrecon':
        reg=np.load(REPO/'tools/HandMesh/template/j_reg.npy')
        from cmr.datasets.FreiHAND.kinematics import mano_to_mpii
    for clip in protocol['clips']:
        rows=[r for r in data['instances'] if r['clip']==clip];n=len(rows)
        vertices=np.zeros((n,778,3),np.float32);joints=np.zeros((n,21,3),np.float32);cams=np.zeros((n,3),np.float32)
        started=time.monotonic()
        if a.method=='hawor':
            groups=[]
            for side in ['Left','Right']:
                ids=[i for i,r in enumerate(rows) if r['side']==side];runs=[]
                for i in ids:
                    if not runs or rows[i]['frame']!=rows[runs[-1][-1]]['frame']+1:runs.append([])
                    runs[-1].append(i)
                for run in runs:
                    for start in range(0,len(run),16):groups.append(run[start:start+16])
        else:groups=[list(range(i,min(i+8,n))) for i in range(0,n,8)]
        for ids in groups:
            real=len(ids);padded=ids+[ids[-1]]*(16-real) if a.method=='hawor' else ids
            batch={'img':torch.stack([tensor(rows[i],cfg) for i in padded]).cuda()}
            with torch.inference_mode():
                if a.method=='hawor':
                    batch['img']=batch['img'].unsqueeze(0)
                    rr=[rows[i] for i in padded]
                    centers=np.array([r['center'] for r in rr],np.float32)
                    for k,r in enumerate(rr):
                        if r['side']=='Left':centers[k,0]=r['width']-1-centers[k,0]
                    batch.update(center=torch.tensor(centers,device='cuda')[None],
                        scale=torch.tensor([r['box_size']/200 for r in rr],device='cuda')[None],
                        img_focal=torch.tensor([np.hypot(r['width'],r['height']) for r in rr],dtype=torch.float32,device='cuda')[None],
                        img_center=torch.tensor([[r['width']/2,r['height']/2] for r in rr],device='cuda')[None])
                    output=model(batch);o=output['out'];surf=model.mano.query(o)
                    v=surf.vertices[:real].cpu().numpy();j=surf.joints[:real,:21].cpu().numpy()
                    pc=o['pred_cam'][:real].cpu().numpy();focal=5000.;size=256
                    c=np.column_stack([pc[:,1],pc[:,2],2*focal/(size*pc[:,0]+1e-9)])
                else:
                    o=model(batch);v=o['pred_vertices'].cpu().numpy();c=o['pred_cam_t'].cpu().numpy()
                    j=np.stack([mano_to_mpii(reg@x) for x in v]) if a.method=='mobrecon' else o['pred_keypoints_3d'][:,:21].cpu().numpy()
                    focal=float(cfg.EXTRA.FOCAL_LENGTH);size=int(cfg.MODEL.IMAGE_SIZE)
            assert v.shape==(real,778,3) and j.shape==(real,21,3) and np.isfinite(v).all() and np.isfinite(j).all()
            vertices[ids]=v;joints[ids]=j;cams[ids]=c
        visual(rows,vertices,joints,cams,faces,focal,size,out,clip)
        # Restore handedness in camera-oriented coordinates after rendering canonical crops.
        signs=np.array([1 if r['side']=='Right' else -1 for r in rows])
        vertices[:,:,0]*=signs[:,None];joints[:,:,0]*=signs[:,None]
        np.savez_compressed(out/f'{clip}.npz',ids=np.array([r['id'] for r in rows]),vertices=vertices,joints=joints,faces=faces,
                            crop_camera_translation=cams,crop_focal=focal,crop_size=size)
        meta['clips'].append(dict(clip=clip,instances=n,seconds=time.monotonic()-started,prediction_sha256=sha(out/f'{clip}.npz')))
        (out/'report.json').write_text(json.dumps(meta,indent=2));print('CLIP_COMPLETE',a.method,clip,n,flush=True)
    meta['complete']=True;(out/'report.json').write_text(json.dumps(meta,indent=2));print('MODEL_COMPLETE',a.method,flush=True)

if __name__=='__main__':main()
