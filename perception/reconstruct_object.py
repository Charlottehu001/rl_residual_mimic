"""TripoSR initial mesh from a predicted RGB cutout, with unknown physical scale."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import numpy as np
from PIL import Image
import torch
from huggingface_hub import HfApi, snapshot_download
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import imageio.v2 as imageio


def main():
    p=argparse.ArgumentParser();p.add_argument('--segmentation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--input-selection-note', default='first uniformly exported RGB frame',
        help='Disclose RGB-based reference selection, including any use of future frames.')
    p.add_argument('--frame',type=int,help='Use this source frame from the audited segmentation report.')
    p.add_argument('--preprocessing',choices=['official','legacy'],default='official')
    p.add_argument('--resolution',type=int,default=96)
    p.add_argument('--model-revision',help='Pin weights for controlled comparisons.')
    p.add_argument('--local-files-only',action='store_true',help='Use cached weights without network access.')
    args=p.parse_args();torch.set_num_threads(4)
    provenance=json.loads((args.segmentation/'report.json').read_text())
    if provenance.get('gt_inputs_used') is not False or provenance.get('network_finetuned') is not False:
        raise ValueError('Only zero-shot predicted segmentation is permitted')
    # The frame must already belong to the RGB-only segmentation report.
    rows=provenance['frames']
    if args.frame is not None:
        rows=[r for r in rows if r['image']==f'{args.frame:06d}.png']
        if len(rows)!=1:raise ValueError('Requested frame absent/duplicated in segmentation report')
    row=rows[0]
    if not re.fullmatch(r'[0-9]{6}\.png',row['image']):raise ValueError('Forbidden segmentation image name')
    path=args.segmentation/(Path(row['image']).stem+'_rgba.png')
    if path.is_symlink() or path.resolve().parent!=args.segmentation.resolve():raise ValueError('Invalid image path')
    rgba=Image.open(path).convert('RGBA')
    source=Path('tools/TripoSR').resolve();sys.path.insert(0,str(source))
    if args.preprocessing=='official':
        from tsr.utils import resize_foreground
        square=resize_foreground(rgba,.85)
    else:
        side=round(max(rgba.size)/.85)
        square=Image.new('RGBA',(side,side),(255,255,255,0))
        square.paste(rgba,((side-rgba.width)//2,(side-rgba.height)//2))
    arr=np.array(square).astype(np.float32)/255
    rgb=arr[:,:,:3]*arr[:,:,3:4]+.5*(1-arr[:,:,3:4])
    prepared=Image.fromarray((rgb*255).astype(np.uint8))
    if args.local_files_only and not args.model_revision:
        raise ValueError('Offline comparisons require an explicit model revision')
    model_id='stabilityai/TripoSR';revision=args.model_revision or HfApi(token=False).model_info(model_id).sha
    weights=snapshot_download(model_id,revision=revision,allow_patterns=['config.yaml','model.ckpt'],
        cache_dir='tools/rgb_models/huggingface',token=False,local_files_only=args.local_files_only)
    from tsr.system import TSR
    model=TSR.from_pretrained(weights,config_name='config.yaml',weight_name='model.ckpt')
    model=model.to(args.device).eval().requires_grad_(False);model.renderer.set_chunk_size(1024)
    args.output.mkdir(parents=True,exist_ok=False);prepared.save(args.output/'model_input.png')
    started=time.monotonic();print('[INFERENCE] frozen TripoSR, no GT, normalized units',flush=True)
    with torch.inference_mode():
        codes=model([prepared],device=args.device)
        mesh=model.extract_mesh(codes,has_vertex_color=True,resolution=args.resolution)[0]
    assert len(mesh.faces)>0 and np.isfinite(mesh.vertices).all()
    mesh.export(args.output/'predicted_mesh.glb');mesh.export(args.output/'predicted_mesh.ply')
    elapsed=time.monotonic()-started
    print('[MESH]',len(mesh.vertices),len(mesh.faces),'seconds',elapsed,flush=True)
    center=mesh.bounds.mean(axis=0);half=float(mesh.extents.max())*.6
    facecolors=np.array(mesh.visual.vertex_colors)[mesh.faces].mean(axis=1)/255
    fig=plt.figure(figsize=(5,5),dpi=110);ax=fig.add_subplot(projection='3d');previews=[]
    with imageio.get_writer(args.output/'mesh_turntable.mp4',fps=12,codec='libx264',macro_block_size=1) as writer:
        for i in range(36):
            ax.clear();ax.add_collection3d(Poly3DCollection(mesh.triangles,facecolors=facecolors,linewidths=0))
            ax.set_xlim(center[0]-half,center[0]+half);ax.set_ylim(center[1]-half,center[1]+half);ax.set_zlim(center[2]-half,center[2]+half)
            ax.set_box_aspect((1,1,1));ax.view_init(elev=25,azim=i*10);ax.set_axis_off()
            ax.set_title('RGB-predicted mesh | unobserved surfaces inferred\nArbitrary scale; NOT metric geometry',fontsize=10)
            fig.canvas.draw();im=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy();writer.append_data(im)
            if i in [0,6,12,18,24,30]:previews.append(im)
    plt.close(fig)
    imageio.imwrite(args.output/'mesh_views.png',np.concatenate([np.concatenate(previews[:3],axis=1),np.concatenate(previews[3:],axis=1)],axis=0))
    with imageio.get_reader(args.output/'mesh_turntable.mp4') as video:assert video.count_frames()==36
    report={'model':model_id,'model_revision':revision,
        'code_commit':subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),
        'input_rgba':str(path),'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'input_selection':args.input_selection_note,
        'segmentation_report_sha256':hashlib.sha256((args.segmentation/'report.json').read_bytes()).hexdigest(),
        'device':args.device,'resolution':args.resolution,'preprocessing':args.preprocessing,
        'preprocessing_note':'Author resize_foreground(alpha crop, square pad, ratio=.85)' if args.preprocessing=='official' else 'Legacy extra crop margin retained before ratio=.85 pad',
        'vertices':len(mesh.vertices),'faces':len(mesh.faces),'mesh_extents_normalized':mesh.extents.tolist(),
        'watertight':bool(mesh.is_watertight),'inference_seconds':elapsed,
        'gt_inputs_used':False,'network_finetuned':False,'metric_scale_known':False,
        'source_camera_pose_known':False,'pretraining_overlap':'unknown',
        'limitations':['Back surface is inferred from a learned prior, not observed.',
            'A mesh that looks plausible need not preserve contact surfaces.',
            'This object-only run does not estimate source-video object pose or contact; separate hand predictions are not aligned by this run.']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2));print('[RESULT]',json.dumps(report),flush=True)


if __name__=='__main__':main()
