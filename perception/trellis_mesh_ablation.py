"""Fixed implementation/control checks: author solid asset and automatic two views."""
import json
import argparse
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
import trimesh
from perception.trellis_mesh_run import load_pipeline, ROOT
from perception.triposg_run import sha,validate_rgba

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--demo-defaults',action='store_true');args=ap.parse_args()
    out=ROOT/'artifacts/rgb_only/contact_cylinder_v1'/('trellis_demo_defaults_v1' if args.demo_defaults else 'trellis_ablation_v1');out.mkdir(exist_ok=False)
    src=out.parent/'appearance_proposals_v1';queue=json.loads((src/'manifest.json').read_text())
    first=max(queue['entries'],key=lambda x:x['similarity'])
    report=json.loads((src/'report.json').read_text());features=np.load(src/'features.npy');candidates=report['candidates']
    start=next(i for i,c in enumerate(candidates) if c['frame']==first['source']['frame'] and c['candidate_id']==first['source']['candidate_id'])
    others=[e for e in queue['entries'] if e['source']['frame']!=first['source']['frame']]
    def sim(e):
        i=next(i for i,c in enumerate(candidates) if c['frame']==e['source']['frame'] and c['candidate_id']==e['source']['candidate_id'])
        return float(features[start]@features[i])
    second=max(others,key=sim)
    a,b=src/first['image'],src/second['image']
    assert sha(a)==first['sha256'] and sha(b)==second['sha256']
    author=ROOT/'tools/TRELLIS/assets/example_image/typical_misc_crate.png'
    entries=[dict(id='author_crate_control',image=str(author),sha256=sha(author),kind='author'),
             dict(id='auto_two_view',image=str(a),sha256=sha(a),second_image=str(b),second_sha256=sha(b),kind='multi'),
             dict(id='auto_white_background',image=str(a),sha256=sha(a),kind='white')]
    if args.demo_defaults:
        entries=[dict(id='auto_first_demo',image=str(a),sha256=sha(a),kind='official'),dict(id='auto_second_demo',image=str(b),sha256=sha(b),kind='official')]
    protocol=dict(model='microsoft/TRELLIS-image-large',mode='diagnostic',inputs=entries,seed=42,
        selection='Highest similarity proposal, then highest same-encoder similarity in another frame among saved proposals',
        pairing_similarity=sim(second),gt_used=False,manual_class=False,manual_geometry=False,metric_scale_known=False,
        network_finetuned=False,steps=25,multi_image_mode='multidiffusion',
        official_reference_protocol_sha256=sha(out.parent/'trellis_appearance_v1/protocol.json'),
        adapter_sha256=sha(Path(__file__)),warning='Predeclared 3 diagnostic cases; author asset not project data. White background is integration ablation, not official default. No object identity or shape accepted.')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(4);pipe=load_pipeline();results=[]
    if args.demo_defaults:
        pipe.sparse_structure_sampler_params.update(steps=12,cfg_strength=7.5)
        pipe.slat_sampler_params.update(steps=12,cfg_strength=3.)
        protocol.update(steps=12,ss_guidance_strength=7.5,slat_guidance_strength=3.,settings_source='Pinned official TRELLIS app.py defaults; follow-up after observing pipeline-default failures; not independent validation')
    original_decode=pipe.decode_slat
    def memory_bounded_decode(slat,formats):
        # Placement only: release unused inference networks during mesh decoding.
        for name,model in pipe.models.items():
            if name!='slat_decoder_mesh':model.cpu()
        torch.cuda.empty_cache()
        result=original_decode(slat,formats)
        for model in pipe.models.values():model.cuda()
        return result
    pipe.decode_slat=memory_bounded_decode
    protocol['decode_cpu_offload']=True
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for e in entries:
        folder=out/e['id'];folder.mkdir();begin=time.monotonic()
        image=validate_rgba(Path(e['image']))
        prepared=pipe.preprocess_image(image);prepared.save(folder/'model_input.png')
        print('START',e['id'],flush=True)
        if e['kind']=='multi':
            other=pipe.preprocess_image(validate_rgba(Path(e['second_image'])));other.save(folder/'second_model_input.png')
            result=pipe.run_multi_image([prepared,other],seed=42,formats=['mesh'],preprocess_image=False,mode='multidiffusion')['mesh'][0]
        elif e['kind']=='white':
            # Reuse official crop/resampling exactly; alpha channel processed via identical transform.
            alpha=np.asarray(image.getchannel('A'));ys,xs=np.where(alpha>204)
            cx,cy=(xs.min()+xs.max())/2,(ys.min()+ys.max())/2;size=int(max(xs.max()-xs.min(),ys.max()-ys.min())*1.2)
            im=image.crop((cx-size//2,cy-size//2,cx+size//2,cy+size//2)).resize((518,518),Image.Resampling.LANCZOS)
            ar=np.asarray(im).astype(np.float32)/255;white=ar[:,:,:3]*ar[:,:,3:4]+(1-ar[:,:,3:4])
            prepared=Image.fromarray(np.uint8(np.clip(white*255,0,255)));prepared.save(folder/'model_input.png')
            result=pipe.run(prepared,seed=42,formats=['mesh'],preprocess_image=False)['mesh'][0]
        else:result=pipe.run(prepared,seed=42,formats=['mesh'],preprocess_image=False)['mesh'][0]
        mesh=trimesh.Trimesh(result.vertices.cpu().numpy(),result.faces.cpu().numpy(),process=False)
        assert len(mesh.faces)>0 and np.isfinite(mesh.vertices).all()
        mesh.export(folder/'raw.ply');mesh.export(folder/'raw.glb');counts=np.bincount(mesh.edges_unique_inverse)
        r=dict(id=e['id'],complete=True,vertices=len(mesh.vertices),faces=len(mesh.faces),watertight=bool(mesh.is_watertight),boundary_edges=int((counts==1).sum()),nonmanifold_edges=int((counts>2).sum()),extents=mesh.extents.tolist(),elapsed_s=time.monotonic()-begin,geometry_approved=False,metric_scale_known=False,mesh_sha256=sha(folder/'raw.ply'))
        (folder/'report.json').write_text(json.dumps(r,indent=2));results.append(r)
        (out/'report.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==len(entries)),indent=2));print(r,flush=True)
        torch.cuda.empty_cache()

if __name__=='__main__':main()
