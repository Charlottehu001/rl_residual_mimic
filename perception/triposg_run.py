"""Pinned RGB/RGBA image-to-mesh run; no CAD, prompt text or metric scale."""
import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

REPO=Path('tools/TripoSG')
WEIGHTS=Path('tools/rgb_models/TripoSG')
REV='2c1c516d22d58db486a058d98d31bb6177344e06'
BASE=Path('artifacts/rgb_only/contact_cylinder_v1')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def validate_rgba(path):
    image=Image.open(path)
    if image.mode!='RGBA':raise ValueError('Requires explicit alpha; no silent background removal')
    a=np.asarray(image.getchannel('A'))
    if not ((a<16).mean()>=.01 and (a>240).mean()>=.01):
        raise ValueError('Invalid alpha foreground/background')
    return image

def main():
    raise RuntimeError('TripoSG execution suspended: third-party HunyuanDiT/FlashVDM regional license compatibility unresolved. Use TRELLIS alternative; no TripoSG meshes generated.')
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['author','queue'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--depth',type=int,default=7)
    p.add_argument('--limit',type=int,default=15)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    if args.mode=='author':
        image=REPO/'assets/example_data/hjswed.png'
        items=[dict(image=str(image),sha256=sha(image),id='author_hjswed')]
        manifest_sha=None
    else:
        source=BASE/'object_mesh_inputs_v1'
        mp=source/'manifest.json';manifest=json.loads(mp.read_text())
        assert manifest['gt_used'] is False and manifest['manual_class'] is False and manifest['manual_geometry'] is False
        items=[]
        for entry in manifest['entries'][:args.limit]:
            image=source/entry['image']
            assert image.resolve().parent==source.resolve() and not image.is_symlink()
            assert sha(image)==entry['sha256']
            items.append(dict(image=str(image),sha256=entry['sha256'],id=image.stem,quality_approved=entry['quality_approved']))
        manifest_sha=sha(mp)
    for entry in items:validate_rgba(Path(entry['image']))
    protocol=dict(model='VAST-AI/TripoSG',weights_revision=REV,mode=args.mode,
        code_commit='fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c',
        code_patch='Move optional diso import inside flash_extract_geometry; author hierarchical path used',
        implementation='official TripoSG pipeline, official RGBA preprocessing, hierarchical marching cubes',
        num_steps=50,guidance_scale=7.,seed=42,dense_depth=args.depth,hierarchical_depth=args.depth,
        flash_decoder=False,num_tokens=2048,gt_used=False,network_finetuned=False,
        category_text=False,geometric_template=False,metric_scale_known=False,
        pretrained_overlap='unknown',input_manifest_sha256=manifest_sha,inputs=items,
        warning='Exploratory unapproved regions may be hands or object parts. Mesh output is not accepted object identity or verified geometry.',
        weights={str(f.relative_to(WEIGHTS)):sha(f) for f in sorted(WEIGHTS.rglob('*.safetensors'))},
        adapter_sha256=sha(Path(__file__)))
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    sys.path.insert(0,str(REPO.resolve()))
    sys.path.insert(0,str((REPO/'scripts').resolve()))
    import torch
    import trimesh
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline
    from image_process import prepare_image
    torch.set_num_threads(4)
    pipe=TripoSGPipeline.from_pretrained(WEIGHTS,torch_dtype=torch.float16,local_files_only=True,use_safetensors=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    results=[]
    for entry in items:
        out=args.output/entry['id'];out.mkdir()
        t=time.monotonic()
        print('START',entry['id'],flush=True)
        try:
            img=prepare_image(entry['image'],bg_color=np.array([1.,1.,1.]),rmbg_net=None)
            img.save(out/'model_input.png')
            torch.cuda.reset_peak_memory_stats()
            result=pipe(image=img,generator=torch.Generator(device='cuda').manual_seed(42),
                num_inference_steps=50,guidance_scale=7.,use_flash_decoder=False,
                dense_octree_depth=args.depth,hierarchical_octree_depth=args.depth)
            vertices,faces=result.samples[0]
            if vertices is None or faces is None:raise ValueError('No extracted surface')
            mesh=trimesh.Trimesh(vertices,faces,process=False)
            if not np.isfinite(mesh.vertices).all() or len(mesh.faces)==0:raise ValueError('Invalid mesh')
            mesh.export(out/'raw.ply');mesh.export(out/'raw.glb')
            counts=np.bincount(mesh.edges_unique_inverse)
            record=dict(id=entry['id'],complete=True,vertices=len(mesh.vertices),faces=len(mesh.faces),
                watertight=bool(mesh.is_watertight),boundary_edges=int((counts==1).sum()),
                nonmanifold_edges=int((counts>2).sum()),extents=mesh.extents.tolist(),
                elapsed_s=time.monotonic()-t,peak_gpu_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
                mesh_sha256=sha(out/'raw.ply'),geometry_approved=False,metric_scale_known=False)
        except Exception as error:
            record=dict(id=entry['id'],complete=False,error=repr(error),elapsed_s=time.monotonic()-t)
        (out/'report.json').write_text(json.dumps(record,indent=2))
        results.append(record)
        (args.output/'report.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==len(items)),indent=2))
        print(json.dumps(record),flush=True)
        torch.cuda.empty_cache()
    (args.output/'versions.json').write_text(json.dumps({x:importlib.metadata.version(x) for x in ['torch','transformers','diffusers','numpy','trimesh','accelerate','peft']},indent=2))

if __name__=='__main__':main()
