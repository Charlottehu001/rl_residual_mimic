"""Official Pixal3D paper inference, CPU stage offload, fixed public weights."""
import argparse,gc,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'tools/Pixal3D-paper'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--author-control',action='store_true');a=p.parse_args()
    if a.author_control:
        if a.input.resolve().parent!=(CODE/'assets/test_image').resolve():raise ValueError('Author input boundary')
        entries=[dict(image=a.input.name,sha256=sha(a.input))];source=a.input.parent
    else:
        from perception.instantmesh_run import validate_source
        entries=validate_source(a.input)[:2];source=a.input
    a.output.mkdir(parents=True,exist_ok=False)
    os.environ['SPARSE_BACKEND']='torchsparse';os.environ['ATTN_BACKEND']='flash_attn'
    import torch,numpy as np
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    # Resolve only these two public official hub modules to pinned local sources.
    hubload=torch.hub.load
    def local_hub(repo,model,*args,**kwargs):
        if repo=='facebookresearch/dinov2':
            m=hubload(str(ROOT/'tools/dinov2'),model,source='local',pretrained=False)
            m.load_state_dict(torch.load(ROOT/'tools/rgb_models/dinov2_vitl14_reg4_pretrain.pth',map_location='cpu',weights_only=True),strict=True);return m
        if repo=='valeoai/NAF':return hubload(str(ROOT/'tools/NAF'),model,source='local',pretrained=True)
        raise ValueError('Unapproved hub source '+repo)
    torch.hub.load=local_hub
    sys.path.insert(0,str(CODE))
    from pixal3dpipeline import Pixal3DPipeline
    pipeline=Pixal3DPipeline.from_pretrained(ckpt_dir=str(ROOT/'tools/rgb_models/Pixal3D-D'))
    modules=[getattr(pipeline,n) for n in ['dense_visual_condition','dense_denoiser_model','dense_vae','sparse_512_visual_condition','sparse_512_denoiser_model','sparse_vae_512','sparse_1024_visual_condition','sparse_1024_denoiser_model','sparse_vae_1024']]
    for m in modules:m.requires_grad_(False)
    def active(*keep):
        for m in modules:
            if all(m is not k for k in keep):m.cpu()
        gc.collect();torch.cuda.empty_cache()
        for m in keep:m.cuda()
    dense=pipeline.infer_dense
    def dense_run(*args,**kwargs):
        active(pipeline.dense_visual_condition,pipeline.dense_denoiser_model)
        return dense(*args,**kwargs)
    pipeline.infer_dense=dense_run
    sparse=pipeline.infer_sparse
    def sparse_run(*args,**kwargs):
        active(args[8],args[9]);return sparse(*args,**kwargs)
    pipeline.infer_sparse=sparse_run
    # Encode image before moving the large denoiser to CUDA; same tensors/math.
    encode_dense=pipeline.encode_image_dense
    def encode_dense_run(*args,**kwargs):
        active(pipeline.dense_visual_condition)
        result=encode_dense(*args,**kwargs)
        active(pipeline.dense_denoiser_model)
        return result
    pipeline.encode_image_dense=encode_dense_run
    encode_sparse=pipeline.encode_image_sparse
    def encode_sparse_run(*args,**kwargs):
        visual=args[5]
        denoiser=pipeline.sparse_512_denoiser_model if visual is pipeline.sparse_512_visual_condition else pipeline.sparse_1024_denoiser_model
        active(visual)
        image,angle,distance,scale,coords,_=args
        if image.shape[0]!=1 or not (coords[:,0]==0).all():raise ValueError('Sparse projection adapter requires batch1')
        res=visual.grid_resolution
        linear=(coords[:,1].long()*res+coords[:,2].long())*res+coords[:,3].long()
        original_grid=visual.proj_grid.grid_points
        visual.proj_grid.grid_points=original_grid[linear]
        try:
            with torch.no_grad(),torch.autocast('cuda',dtype=pipeline.sparse_dtype):
                global_cond,sparse_cond=visual(image[:,:3],camera_angle_x=angle,distance=distance,mesh_scale=scale)
        finally:visual.proj_grid.grid_points=original_grid
        from pixal3d.modules.sparse import SparseTensor
        features=sparse_cond[0]
        result=((global_cond,SparseTensor(features,coords.int())),(torch.zeros_like(global_cond),SparseTensor(torch.zeros_like(features),coords.int())))
        active(denoiser)
        return result
    pipeline.encode_image_sparse=encode_sparse_run
    for m in [pipeline.dense_vae,pipeline.sparse_vae_512,pipeline.sparse_vae_1024]:
        orig=m.decode_mesh
        def decode(*args,_m=m,_fn=orig,**kwargs):active(_m);return _fn(*args,**kwargs)
        m.decode_mesh=decode
    reports=[]
    for e in entries:
        path=source/e['image']
        if sha(path)!=e['sha256']:raise ValueError('Input changed')
        out=a.output/path.stem;out.mkdir();start=time.time()
        from PIL import Image
        Image.open(path).convert('RGBA').save(out/'input_rgba.png')
        try:
            with torch.inference_mode():mesh=pipeline.infer_from_image(str(path))
            mesh.export(out/'mesh.ply');mesh.export(out/'mesh.glb')
            r=dict(input_sha256=sha(path),vertices=len(mesh.vertices),faces=len(mesh.faces),watertight=bool(mesh.is_watertight),mesh_sha256=sha(out/'mesh.ply'),elapsed_seconds=time.time()-start,source=e,completed=True)
        except Exception as ex:
            import traceback;traceback.print_exc();r=dict(source=e,completed=False,error=repr(ex),elapsed_seconds=time.time()-start)
        r.update(model='Pixal3D paper',revision='2317299ac1c39847c883584a2d479f4380f96258',gt_used=False,network_training=False,test_specific_parameters=False,author_control=a.author_control,metric_scale_known=False,geometry_quality_approved=False,official_defaults=True,stage_offload=True,pretraining_overlap='unknown')
        (out/'report.json').write_text(json.dumps(r,indent=2));reports.append(r);print('RESULT',r,flush=True)
    (a.output/'report.json').write_text(json.dumps(dict(results=reports),indent=2))
if __name__=='__main__':main()
