"""Local pinned TRELLIS mesh-only inference on explicit predicted RGBA masks."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from PIL import Image
from perception.triposg_run import sha, validate_rgba

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'tools/rgb_models/TRELLIS-image-large'
SOURCE=ROOT/'artifacts/rgb_only/contact_cylinder_v1/object_mesh_inputs_v1'

def load_pipeline():
    os.environ['ATTN_BACKEND']='xformers'
    os.environ['SPARSE_ATTN_BACKEND']='xformers'
    sys.path.insert(0,str(ROOT/'tools/TRELLIS'))
    import torch
    from torchvision import transforms
    from trellis import models
    from trellis.pipelines import TrellisImageTo3DPipeline, samplers
    def local_encoder(self,name):
        assert name=='dinov2_vitl14_reg'
        model=torch.hub.load(str(ROOT/'tools/dinov2'),name,source='local',pretrained=False)
        model.load_state_dict(torch.load(ROOT/'tools/rgb_models/dinov2_vitl14_reg4_pretrain.pth',map_location='cpu',weights_only=True),strict=True)
        self.models['image_cond_model']=model.eval()
        self.image_cond_model_transform=transforms.Compose([transforms.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    TrellisImageTo3DPipeline._init_image_cond_model=local_encoder
    cfg=json.loads((WEIGHTS/'pipeline.json').read_text())['args']
    needed=['sparse_structure_decoder','sparse_structure_flow_model','slat_decoder_mesh','slat_flow_model']
    loaded={}
    for name in needed:
        print('LOAD',name,flush=True)
        loaded[name]=models.from_pretrained(str(WEIGHTS/cfg['models'][name]))
    pipe=TrellisImageTo3DPipeline(models=loaded,
        sparse_structure_sampler=getattr(samplers,cfg['sparse_structure_sampler']['name'])(**cfg['sparse_structure_sampler']['args']),
        slat_sampler=getattr(samplers,cfg['slat_sampler']['name'])(**cfg['slat_sampler']['args']),
        slat_normalization=cfg['slat_normalization'],image_cond_model=cfg['image_cond_model'])
    pipe.sparse_structure_sampler_params=cfg['sparse_structure_sampler']['params']
    pipe.slat_sampler_params=cfg['slat_sampler']['params']
    pipe.cuda()
    return pipe

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['author','queue'],required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--limit',type=int,default=15)
    ap.add_argument('--source',type=Path,default=SOURCE)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    if args.mode=='author':
        path=ROOT/'tools/TRELLIS/assets/example_image/T.png'
        entries=[dict(id='author_T',image=str(path),sha256=sha(path))]
    else:
        manifest=json.loads((args.source/'manifest.json').read_text())
        assert manifest['gt_used'] is False and manifest['manual_class'] is False and manifest['manual_geometry'] is False
        entries=[]
        for e in manifest['entries'][:args.limit]:
            path=args.source/e['image']
            assert path.resolve().parent==args.source.resolve() and not path.is_symlink()
            assert sha(path)==e['sha256']
            entries.append(dict(id=path.stem,image=str(path),sha256=e['sha256'],quality_approved=False))
    for e in entries:validate_rgba(Path(e['image']))
    protocol=dict(model='microsoft/TRELLIS-image-large',weights_revision='25e0d31ffbebe4b5a97464dd851910efc3002d96',
        code_commit='442aa1e1afb9014e80681d3bf604e8d728a86ee7',dinov2_commit='7764ea0f912e53c92e82eb78a2a1631e92725fc8',
        mode=args.mode,seed=42,steps=25,guidance_strength=5,backend='spconv+xformers',
        patches=['lazy optional text/rembg/render imports','shape-only check_tensor replacement; unchanged FlexiCubes math','local pinned DINO encoder; identical normalize','load only four mesh-required models'],
        gt_used=False,manual_class=False,manual_geometry=False,network_finetuned=False,metric_scale_known=False,
        pretrained_overlap='unknown',inputs=entries,input_manifest_sha256=sha(args.source/'manifest.json') if args.mode=='queue' else None,
        input_selection=manifest.get('selection','all motion-gated regions') if args.mode=='queue' else 'official author example',
        adapter_sha256=sha(Path(__file__)),weights={str(p.relative_to(WEIGHTS)):sha(p) for p in sorted(WEIGHTS.rglob('*.safetensors'))},
        dinov2_weights_sha256=sha(ROOT/'tools/rgb_models/dinov2_vitl14_reg4_pretrain.pth'),
        warning='Candidate regions are NOT accepted object identities. Generated geometry is not physical or contact ground truth.')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    import torch
    import trimesh
    torch.set_num_threads(4)
    pipe=load_pipeline()
    results=[]
    for e in entries:
        out=args.output/e['id'];out.mkdir()
        start=time.monotonic()
        print('START',e['id'],flush=True)
        try:
            prepared=pipe.preprocess_image(validate_rgba(Path(e['image'])))
            prepared.save(out/'model_input.png')
            torch.cuda.reset_peak_memory_stats()
            result=pipe.run(prepared,seed=42,formats=['mesh'],preprocess_image=False)['mesh'][0]
            mesh=trimesh.Trimesh(result.vertices.detach().cpu().numpy(),result.faces.detach().cpu().numpy(),process=False)
            assert len(mesh.faces)>0 and np.isfinite(mesh.vertices).all()
            if result.vertex_attrs is not None:
                color=result.vertex_attrs.detach().cpu().numpy()[:,:3]
                mesh.visual.vertex_colors=np.clip(color*255,0,255).astype(np.uint8)
            mesh.export(out/'raw.ply');mesh.export(out/'raw.glb')
            edge_counts=np.bincount(mesh.edges_unique_inverse)
            r=dict(id=e['id'],complete=True,vertices=len(mesh.vertices),faces=len(mesh.faces),watertight=bool(mesh.is_watertight),
                boundary_edges=int((edge_counts==1).sum()),nonmanifold_edges=int((edge_counts>2).sum()),
                extents=mesh.extents.tolist(),elapsed_s=time.monotonic()-start,peak_gpu_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
                mesh_sha256=sha(out/'raw.ply'),geometry_approved=False,metric_scale_known=False)
        except Exception as error:
            traceback.print_exc()
            r=dict(id=e['id'],complete=False,error=repr(error),elapsed_s=time.monotonic()-start)
        (out/'report.json').write_text(json.dumps(r,indent=2));results.append(r)
        (args.output/'report.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==len(entries)),indent=2))
        print(json.dumps(r),flush=True)
        torch.cuda.empty_cache()

if __name__=='__main__':main()
