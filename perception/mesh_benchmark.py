"""Frozen RGB + cached RGB-predicted hand locations -> pretrained hand surfaces.
No dataset labels, camera files or target network training. MobRecon fits geometric camera translation to predicted joints.
"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import inspect
import numpy as np
if not hasattr(inspect,'getargspec'): inspect.getargspec=inspect.getfullargspec
for k,v in {'bool':bool,'int':int,'float':float,'complex':complex,'object':object,'str':str,'unicode':str}.items():
    if k not in np.__dict__: setattr(np,k,v)
import argparse,json,hashlib,time,sys,subprocess
from pathlib import Path
import torch,cv2
from PIL import Image,ImageDraw,ImageOps
from perception.hand_benchmark import load_inputs
ROOT=Path(__file__).resolve().parents[1]

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def load_model(method):
    if method=='mobrecon':
        from perception.mesh_adapters import load_mobrecon
        model,cfg,ckpt=load_mobrecon(ROOT)
        repo=ROOT/'tools/HandMesh'
        return model,cfg,{'checkpoint_sha256':sha(ckpt),'checkpoint':str(ckpt.relative_to(ROOT)), 'code_commit':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),'missing_keys':[],'unexpected_keys':[],'adaptation':'Official SpiralConv MobRecon; predicted UV-based camera translation optimization, no silhouette, assumed crop focal 500px at 128px; official output scale factor 0.2 is not metric ground truth','template_sha256':sha(repo/'template/transform.pkl')}
    if method=='hamer':
        from hamer.models import HAMER as Model
        from hamer.configs import get_config
        repo=ROOT/'tools/hamer'; ckpt=repo/'_DATA/hamer_ckpts/checkpoints/hamer.ckpt'
        config=repo/'_DATA/hamer_ckpts/model_config.yaml';mean=repo/'_DATA/data/mano_mean_params.npz'
    elif method=='wilor':
        repo=ROOT/'tools/WiLoR';sys.path.insert(0,str(repo))
        from wilor.models import WiLoR as Model
        from wilor.configs import get_config
        ckpt=repo/'pretrained_models/wilor_final.ckpt';config=repo/'pretrained_models/model_config.yaml';mean=repo/'mano_data/mano_mean_params.npz'
    elif method=='hamba':
        repo=ROOT/'tools/Hamba';sys.path.insert(0,str(repo))
        from hamba.models import HAMBA as Model
        from hamba.configs import get_config
        from perception.mesh_adapters import install_hamba_reference_scan
        scan_error=install_hamba_reference_scan(ROOT)
        ckpt=repo/'ckpts/hamba/checkpoints/hamba.ckpt';config=repo/'ckpts/hamba/model_config.yaml'
        mean=ROOT/'tools/hamer/_DATA/data/mano_mean_params.npz'
    else: raise ValueError(method)
    cfg=get_config(str(config));cfg.defrost()
    cfg.MANO.MODEL_PATH=str(ROOT/'tools/mano');cfg.MANO.DATA_DIR=str(ROOT/'tools/mano');cfg.MANO.MEAN_PARAMS=str(mean)
    cfg.MODEL.BBOX_SHAPE=[192,256]
    cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS',None);cfg.MODEL.pop('PRETRAINED_WEIGHTS_INIT_REGRESSION',None);cfg.freeze()
    model=Model(cfg,init_renderer=False)
    state=torch.load(ckpt,map_location='cpu',weights_only=False,mmap=True)['state_dict']
    result=model.load_state_dict(state,strict=False)
    # Ignore no missing learned parameters: a partially random network is not a result.
    learned=set(dict(model.named_parameters()))
    if learned.intersection(result.missing_keys): raise RuntimeError('Missing learned weights: '+str(result.missing_keys))
    del state
    model=model.eval().cuda()
    meta={'checkpoint':str(ckpt.relative_to(ROOT)),'checkpoint_sha256':sha(ckpt),'config_sha256':sha(config),
          'code_commit':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
          'missing_keys':result.missing_keys,'unexpected_keys':result.unexpected_keys}
    if method=='hamba': meta.update({'scan_backend':'official mamba selective_scan_ref; not compiled CUDA kernel','scan_scalar_check_max_error':scan_error,'scan_source_sha256':sha(ROOT/'tools/mamba_reference/selective_scan_interface.py')})
    return model,cfg,meta

def main():
    from perception.render_cache import enable;enable()
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['hamer','wilor','hamba','mobrecon'],required=True)
    p.add_argument('--source',default='hot3d');p.add_argument('--input',type=Path);p.add_argument('--locator',type=Path);p.add_argument('--limit',type=int,default=1);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(4)
    source=args.input or ROOT/f'artifacts/rgb_only/hand_bench/{args.source}_video_input_v1'
    manifest=load_inputs(source)
    locpath=args.locator or ROOT/f'artifacts/rgb_only/hand_bench/mediapipe_{args.source}_video_v1/report.json'
    loc=json.loads(locpath.read_text())
    assert loc['method'] in ['mediapipe','wilor_detector'] and loc['gt_inputs_used'] is False and loc['network_finetuned'] is False
    assert loc['manifest_sha256']==sha(source/'rgb_manifest.json')
    if args.output.exists(): raise ValueError('Refusing to overwrite result directory')
    args.output.mkdir(parents=True)
    report={'method':args.method,'source':args.source,'gt_inputs_used':False,'network_finetuned':False,'target_optimization':args.method=='mobrecon',
      'pretraining_overlap':'unknown','hand_locator':loc['method']+' cached RGB predictions; shared across mesh methods',
      'locator_metadata':loc.get('metadata',{}),'locator_sha256':sha(locpath),'manifest_sha256':sha(source/'rgb_manifest.json'),
      'camera':'official assumed focal length scaled to image; no camera JSON; no metric accuracy claim',
      'scale':'MANO predicted scale is unverified; no object alignment/contact',
      'crop_factor':2.0,'left_crop_mirrored':True,'temporal_smoothing':False,'frames':[]}
    (args.output/'protocol.json').write_text(json.dumps(report,indent=2))
    model,cfg,meta=load_model(args.method);report['model']=meta
    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.utils.renderer import Renderer,cam_crop_to_full
    from hamer.utils import recursive_to
    renderer=Renderer(cfg,faces=model.mano.faces)
    records=manifest['frames'][:args.limit];preds={r['image']:r for r in loc['frames']}
    video=None
    if len(records)>1:
        import imageio.v2 as imageio
        video=imageio.get_writer(args.output/'continuous.mp4',fps=manifest['playback_fps'],codec='libx264',macro_block_size=1)
    for row in records:
        path=source/row['image'];cached=preds[row['image']]
        assert sha(path)==cached['input_sha256']
        if 'input_sha256' in row: assert sha(path)==row['input_sha256']
        im=Image.open(path).convert('RGB');bgr=np.array(im)[:,:,::-1].copy()
        boxes=[];rights=[]
        for h in cached['hands']:
            if 'predicted_box' in h:
                box=np.asarray(h['predicted_box']);assert box.shape==(4,) and np.isfinite(box).all()
            else:
                xy=np.asarray(h['xy']);assert xy.shape==(21,2) and np.isfinite(xy).all()
                box=np.r_[xy.min(0),xy.max(0)]
            if np.min(box[2:]-box[:2])<2:continue
            assert h['handedness'] in ['Left','Right']
            boxes.append(box);rights.append(int(h['handedness']=='Right'))
        panels=[];verts=[];cams=[];side=[];latency=[]
        if boxes:
            ds=ViTDetDataset(cfg,bgr,np.asarray(boxes),np.asarray(rights),rescale_factor=2.0)
            for batch in torch.utils.data.DataLoader(ds,batch_size=1,num_workers=0):
                batch=recursive_to(batch,'cuda');torch.cuda.synchronize();start=time.perf_counter()
                with torch.inference_mode():out=model(batch)
                torch.cuda.synchronize();latency.append((time.perf_counter()-start)*1000)
                v=out['pred_vertices'][0].cpu().numpy();assert v.shape==(778,3) and np.isfinite(v).all()
                cam=out['pred_cam_t'][0].cpu().numpy()
                rgb=(batch['img'][0].cpu().numpy()*np.asarray(cfg.MODEL.IMAGE_STD)[:,None,None]+np.asarray(cfg.MODEL.IMAGE_MEAN)[:,None,None]).transpose(1,2,0)
                front=renderer(v,cam,batch['img'][0],mesh_base_color=(.55,.8,1.),scene_bg_color=(1,1,1))
                white=(torch.ones_like(batch['img'][0]).cpu()-torch.tensor(cfg.MODEL.IMAGE_MEAN)[:,None,None])/torch.tensor(cfg.MODEL.IMAGE_STD)[:,None,None]
                side_v=v-v.mean(0);side_cam=np.array([0.,0.,float(np.ptp(side_v,axis=0).max()*cfg.EXTRA.FOCAL_LENGTH/cfg.MODEL.IMAGE_SIZE*1.8)])
                sv=renderer(side_v,side_cam,white,side_view=True,mesh_base_color=(.55,.8,1.),scene_bg_color=(1,1,1))
                panels.append(Image.fromarray((np.clip(np.concatenate([rgb,front,sv],axis=1),0,1)*255).astype('uint8')))
                right=int(batch['right'][0]);vv=v.copy();vv[:,0]*=2*right-1
                pc=out['pred_cam'].clone();pc[:,1]*=2*right-1
                focal=float(cfg.EXTRA.FOCAL_LENGTH/cfg.MODEL.IMAGE_SIZE*max(im.size))
                fullcam=cam_crop_to_full(pc,batch['box_center'].float(),batch['box_size'].float(),batch['img_size'].float(),focal)[0].cpu().numpy()
                verts.append(vv);cams.append(fullcam);side.append(right)
        overlay=im.copy()
        if verts:
            rgba=renderer.render_rgba_multiple(verts,cam_t=cams,render_res=im.size,is_right=side,focal_length=focal,mesh_base_color=(.55,.8,1.),scene_bg_color=(1,1,1))
            arr=np.asarray(im)/255.;overlay=Image.fromarray((np.clip(arr*(1-rgba[:,:,3:])+rgba[:,:,:3]*rgba[:,:,3:],0,1)*255).astype('uint8'))
            np.savez_compressed(args.output/(path.stem+'_predicted_mesh.npz'),vertices=np.array(verts),camera_translation=np.array(cams),right=np.array(side),faces=model.mano.faces,focal_length=focal)
        canvas=Image.new('RGB',(1400,950),'#15202d');draw=ImageDraw.Draw(canvas)
        draw.text((15,10),f'{args.method.upper()} | {args.source} | frame {path.stem} | predicted hands {len(verts)} | NO GT',fill='white')
        draw.text((15,35),'TOP: original / predicted surface | BELOW: crop / surface overlay / side view (left crops mirrored)',fill='white')
        for i,pic in enumerate([im,overlay]):
            thumb=ImageOps.contain(pic,(680,480));canvas.paste(thumb,(i*700+(700-thumb.width)//2,65))
        for i,pic in enumerate(panels[:2]):
            thumb=ImageOps.contain(pic,(680,300));canvas.paste(thumb,(i*700+10,590))
        if not verts:draw.text((720,80),'NO HAND LOCATION: failure retained; no fabricated surface',fill='#ff6666')
        draw.text((15,910),'Surface is a prediction. Side view is not observed truth. No verified physical scale or contact.',fill='white')
        canvas.save(args.output/(path.stem+'_viz.png'),compress_level=1)
        if video is not None:video.append_data(np.asarray(canvas))
        record={'image':row['image'],'input_sha256':sha(path),'predicted_boxes':np.asarray(boxes).tolist(),'hand_count':len(verts),'mesh_forward_ms':latency,'first_frame_includes_warmup':len(report['frames'])==0}
        if hasattr(model,'alignment_success'): record['alignment_solver_success']=model.alignment_success[-len(verts):] if verts else []
        report['frames'].append(record)
        (args.output/'report.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(record),flush=True)
    if video is not None:
        video.close()
        with imageio.get_reader(args.output/'continuous.mp4') as r:assert r.count_frames()==len(records)
    report['summary']={'frames':len(records),'frames_with_mesh':sum(r['hand_count']>0 for r in report['frames']),'mesh_hands':sum(r['hand_count'] for r in report['frames']),'accuracy':'not measured','video_frames_verified':len(records) if video is not None else 0}
    (args.output/'report.json').write_text(json.dumps(report,indent=2));print(report['summary'],flush=True)

if __name__=='__main__':main()
