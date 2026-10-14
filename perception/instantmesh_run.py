"""Pinned RGB-only InstantMesh NeRF variant; no target training."""
from pathlib import Path
import argparse, gc, hashlib, json, sys, time
import re
ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'tools/InstantMesh'
BASE = ROOT / 'artifacts/rgb_only/contact_cylinder_v1'
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def validate_source(source):
    source=Path(source)
    allowed=[BASE/'appearance_proposals_v1',BASE/'automatic_refined_inputs_v1']
    batch=ROOT/'artifacts/rgb_only/MULTIOBJECT-FROZEN-v1'
    if (batch/'protocol.json').exists():
        from perception.multiobject_frozen import check
        frozen=check()
        allowed += [batch/clip/'automatic_refined_inputs_v1' for clip in frozen['clips']]
    if source.is_symlink() or source.resolve() not in [x.resolve() for x in allowed]:
        raise ValueError('Only explicitly approved RGB-prediction input directories are allowed')
    manifest=json.loads((source/'manifest.json').read_text())
    if manifest.get('gt_used') is not False:
        raise ValueError('Input manifest must explicitly exclude GT')
    entries=manifest.get('entries',manifest.get('inputs',[]))
    if not entries:raise ValueError('No input entries')
    for entry in entries:
        if not re.fullmatch(r'[0-9]{6}_candidate_[0-9]{3}\.png',entry['image']):
            raise ValueError('Forbidden image path')
        path=source/entry['image']
        if path.is_symlink() or sha(path)!=entry['sha256']:
            raise ValueError('Input changed or symbolic link')
    return entries
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=BASE / 'instantmesh_automatic_v1')
    p.add_argument('--download-only', action='store_true')
    p.add_argument('--limit', type=int, default=4)
    p.add_argument('--steps', type=int, default=75)
    p.add_argument('--input', type=Path, default=BASE/'appearance_proposals_v1')
    p.add_argument('--mesh-variant',action='store_true')
    p.add_argument('--reuse-views',type=Path)
    args = p.parse_args()
    if args.limit<1:raise ValueError('Positive input limit required')
    items=validate_source(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import HfApi, snapshot_download, hf_hub_download
    models = ROOT / 'tools/rgb_models/InstantMesh'
    models.mkdir(parents=True, exist_ok=True)
    lock = models / 'revisions.json'
    if lock.exists():
        revisions = json.loads(lock.read_text())
    else:
        revisions = {r:HfApi().model_info(r).sha for r in ['TencentARC/InstantMesh','sudo-ai/zero123plus-v1.2','facebook/dino-vitb16']}
        lock.write_text(json.dumps(revisions,indent=2))
    print('Revisions',revisions,flush=True)
    zero = snapshot_download('sudo-ai/zero123plus-v1.2',revision=revisions['sudo-ai/zero123plus-v1.2'],local_dir=models/'zero123plus',ignore_patterns=['*.onnx','*.msgpack','*.h5'])
    variant='instant_mesh_large' if args.mesh_variant else 'instant_nerf_large'
    paths = {n:hf_hub_download('TencentARC/InstantMesh',filename=n,revision=revisions['TencentARC/InstantMesh'],local_dir=models/'weights') for n in ['diffusion_pytorch_model.bin',variant+'.ckpt']}
    dino = snapshot_download('facebook/dino-vitb16',revision=revisions['facebook/dino-vitb16'],local_dir=models/'dino',allow_patterns=['config.json','preprocessor_config.json','pytorch_model.bin'])
    if args.download_only:
        print('Download complete',flush=True)
        return
    sys.path.insert(0,str(CODE))
    import numpy as np
    import torch, trimesh
    from PIL import Image
    from diffusers import DiffusionPipeline,EulerAncestralDiscreteScheduler
    from omegaconf import OmegaConf
    if args.mesh_variant:
        from src.models.lrm_mesh import InstantMesh as Model
        from src.models.geometry.rep_3d.flexicubes_geometry import FlexiCubesGeometry
    else:
        from src.models.lrm import InstantNeRF as Model
    from src.utils.camera_util import get_zero123plus_input_cameras
    from perception.triposg_run import validate_rgba
    torch.manual_seed(42)
    np.random.seed(42)
    source = args.input
    items = items[:args.limit]
    pipeline=None
    if args.reuse_views is None:
        pipeline = DiffusionPipeline.from_pretrained(zero,custom_pipeline=str(CODE/'zero123plus'),torch_dtype=torch.float16)
        pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(pipeline.scheduler.config,timestep_spacing='trailing')
        state = torch.load(paths['diffusion_pytorch_model.bin'],map_location='cpu',weights_only=True)
        pipeline.unet.load_state_dict(state,strict=True)
        del state
        pipeline.to('cuda')
    outputs=[]
    for entry in items:
        path=source/entry['image']
        validate_rgba(path)
        if sha(path)!=entry['sha256']:
            raise ValueError('Source hash changed')
        image=Image.open(path).convert('RGBA')
        fg=image.crop(image.getchannel('A').getbbox())
        edge=int(max(fg.size)/.85)
        prepared=Image.new('RGBA',(edge,edge),(0,0,0,0))
        prepared.paste(fg,((edge-fg.width)//2,(edge-fg.height)//2))
        folder=args.output/path.stem
        folder.mkdir(exist_ok=True)
        prepared.save(folder/'input_rgba.png')
        torch.manual_seed(42)
        start=time.time()
        if args.reuse_views:
            old=args.reuse_views/path.stem
            assert sha(old/'input_rgba.png')==sha(folder/'input_rgba.png')
            generated=Image.open(old/'predicted_views.png').convert('RGB')
        else:
            generated=pipeline(prepared,num_inference_steps=args.steps).images[0]
        generated.save(folder/'predicted_views.png')
        print('Generated views',folder,time.time()-start,flush=True)
        outputs.append((entry,folder,generated,time.time()-start))
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()
    cfg=OmegaConf.load(CODE/'configs'/(variant.replace('_','-')+'.yaml'))
    params=dict(cfg.model_config.params)
    params['encoder_model_name']=dino
    model=Model(**params)
    state=torch.load(paths[variant+'.ckpt'],map_location='cpu',weights_only=False)['state_dict']
    model.load_state_dict({k[14:]:v for k,v in state.items() if k.startswith('lrm_generator.')},strict=True)
    del state
    model.eval().cuda()
    if args.mesh_variant:
        model.geometry=FlexiCubesGeometry(grid_res=model.grid_res,scale=model.grid_scale,renderer=None,device='cuda')
    cameras=get_zero123plus_input_cameras(batch_size=1,radius=4.0).cuda()
    reports=[]
    for entry,folder,generated,seconds in outputs:
        arr=np.asarray(generated).astype(np.float32)/255
        h,w=arr.shape[:2]
        views=arr.reshape(3,h//3,2,w//2,3).transpose(0,2,4,1,3).reshape(6,3,h//3,w//2)
        images=torch.from_numpy(views.copy())[None].cuda()
        with torch.no_grad():
            planes=model.forward_planes(images,cameras)
            vertices,faces,colors=model.extract_mesh(planes,mesh_resolution=256,mesh_threshold=10.0)
        mesh=trimesh.Trimesh(vertices=vertices,faces=faces,vertex_colors=colors,process=False)
        mesh.export(folder/'mesh.ply')
        mesh.export(folder/'mesh.glb')
        report={'source':entry,'input_sha256':sha(folder/'input_rgba.png'),'model_revisions':revisions,'method':'InstantMesh instant-nerf-large, feed-forward, no target training','generated_views_are_predictions':True,'gt_used':False,'network_training':False,'manual_class':False,'manual_geometry':False,'metric_scale_known':False,'diffusion_seed':42,'diffusion_steps':args.steps,'generation_seconds':seconds,'vertices':len(vertices),'faces':len(faces),'watertight':bool(mesh.is_watertight),'extents':mesh.extents.tolist(),'mesh_sha256':sha(folder/'mesh.ply'),'quality_approved':False,'pretraining_overlap':'unknown'}
        report['method']=variant+' official feed-forward reconstruction, no target training'
        report['reused_generated_views']=str(args.reuse_views) if args.reuse_views else None
        (folder/'report.json').write_text(json.dumps(report,indent=2))
        reports.append(report)
        print('Mesh',folder,len(vertices),len(faces),flush=True)
    (args.output/'report.json').write_text(json.dumps({'results':reports},indent=2))
if __name__=='__main__':
    main()
