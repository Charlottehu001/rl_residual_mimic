"""Compare two locked mesh extraction resolutions; never repair geometry."""
import hashlib
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')

def main():
    out=ROOT/'resolution_review_v1';out.mkdir(exist_ok=False)
    dirs=[ROOT/'mesh_frame0',ROOT/'mesh_frame0_res192']
    reports=[json.loads((p/'report.json').read_text()) for p in dirs]
    keys=['model_revision','code_commit','input_sha256','segmentation_report_sha256','preprocessing','device']
    for key in keys:assert reports[0][key]==reports[1][key],key
    assert np.array_equal(np.array(Image.open(dirs[0]/'model_input.png')),np.array(Image.open(dirs[1]/'model_input.png')))
    rows=[]
    for p,r in zip(dirs,reports):
        mesh=trimesh.load(p/'predicted_mesh.ply',process=False)
        v=np.asarray(mesh.vertices);v=v-v.mean(0)
        _,_,basis=np.linalg.svd(v,full_matrices=False)
        spans=np.sort(np.ptp(v@basis.T,axis=0))[::-1]
        edges=np.sort(np.concatenate([mesh.faces[:,[0,1]],mesh.faces[:,[1,2]],mesh.faces[:,[2,0]]]),axis=1)
        _,counts=np.unique(edges,axis=0,return_counts=True)
        with imageio.get_reader(p/'mesh_turntable.mp4') as reader:
            decoded=sum(1 for frame in reader)
        assert decoded==36
        rows.append(dict(resolution=r['resolution'],vertices=len(v),faces=len(mesh.faces),watertight=bool(mesh.is_watertight),
                         boundary_edges=int((counts==1).sum()),principal_spans=spans.tolist(),
                         smallest_to_middle_span=float(spans[2]/spans[1]),decoded_video_frames=decoded,
                         mesh_sha256=hashlib.sha256((p/'predicted_mesh.ply').read_bytes()).hexdigest()))
    board=Image.new('RGB',(1650,1260),'#152331');d=ImageDraw.Draw(board)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',23)
    for i,(p,row) in enumerate(zip(dirs,rows)):
        y=i*610
        d.text((20,y+10),f"Resolution {row['resolution']}: {row['faces']} faces | closed: {row['watertight']} | thin/middle span: {row['smallest_to_middle_span']:.3f}",font=font,fill='white')
        panel=ImageOps.contain(Image.open(p/'mesh_views.png'),(1620,550))
        board.paste(panel,((1650-panel.width)//2,y+50))
    d.text((20,1220),'Same RGB, mask, weights and preprocessing. More triangles do not establish shape accuracy.',font=font,fill='#ffda8b')
    board.save(out/'comparison.jpg',quality=94)
    result=dict(gt_inputs_used=False,inputs_identical=True,matched_fields=keys,results=rows,
                contact_verified=False,metric_scale_known=False,
                limitation='Shape spans and boundary counts describe predictions, not ground-truth accuracy.')
    (out/'report.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
