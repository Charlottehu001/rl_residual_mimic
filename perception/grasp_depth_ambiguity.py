"""Explicit hypothetical deformations of a prediction; never new model outputs."""
import json
import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageOps
from perception.grasp_candidate_review import ROOT, SRC, sha, f
from perception.grasp_shape_projection import raster


def main():
    out=ROOT/'depth_ambiguity_v1';out.mkdir(exist_ok=False)
    source=ROOT/'connectivity_fix_v1/frame0/predicted_mesh.ply';before=sha(source)
    fitting=json.loads((ROOT/'shape_projection_v1/report.json').read_text())
    fit=next(r for r in fitting['fits'] if r['mesh_reference_frame']==0 and r['rgb_frame']==0)
    assert fit['mesh_sha256']==before and sha(SRC/'000000.png')==fit['rgb_sha256']
    mesh=trimesh.load(source,process=False);vertices=np.asarray(mesh.vertices)-mesh.bounds.mean(axis=0)
    p=np.asarray(fit['parameters']);camera=vertices@Rotation.from_euler('xyz',p[:3]).as_matrix().T
    factors=[.25,1.,2.];hypotheses=[]
    for factor in factors:
        v=camera.copy();v[:,2]*=factor;hypotheses.append(v)
    front=raster(camera[:,:2]*p[3]+p[4:6],128,mesh.faces)
    crop=fit['crop_xyxy'];size=crop[2]-crop[0]
    rgb=Image.open(SRC/'000000.png').convert('RGB')
    photo=np.array(rgb);uv=(camera[:,:2]*p[3]+p[4:6])*size/128+crop[:2]
    contour=cv2.convexHull(np.round(uv).astype(np.int32));cv2.polylines(photo,[contour],True,(255,175,30),1)
    photo=ImageOps.contain(Image.fromarray(photo).crop(crop),(450,420))
    board=Image.new('RGB',(1500,1040),'#14202e');draw=ImageDraw.Draw(board)
    draw.text((20,15),'几何反例：以下厚度由程序人为改变，不是三个模型预测',font=f(30),fill='#ffda92')
    draw.text((20,60),'同一平行投影下，前后厚度变了，照片里的投影却完全不变。',font=f(25),fill='white')
    all_side=np.concatenate([v[:,[0,2]] for v in hypotheses]);extent=np.ptp(all_side,axis=0).max()
    center=(all_side.max(axis=0)+all_side.min(axis=0))/2
    rows=[]
    for j,(factor,v) in enumerate(zip(factors,hypotheses)):
        x=j*500
        projection=raster(v[:,:2]*p[3]+p[4:6],128,mesh.faces)
        pixels=int(np.count_nonzero(front!=projection));assert pixels==0
        depth=float(np.ptp(v[:,2]));rows.append({'hypothetical_depth_factor':factor,
            'changed_front_projection_pixels':pixels,'depth_extent_arbitrary_units':depth})
        draw.text((x+20,110),f'人为厚度 ×{factor:g} | 正面差异 {pixels} 像素',font=f(23),fill='white')
        board.paste(photo,(x+20,150))
        sideuv=(v[:,[0,2]]-center)*340/extent+200
        sidemask=raster(sideuv,400,mesh.faces)
        side_image=np.full((400,400,3),[25,42,58],dtype=np.uint8);side_image[sidemask]=[110,190,230]
        board.paste(Image.fromarray(side_image),(x+40,605))
        draw.text((x+20,565),f'下图：从上方看前后厚度 {depth:.3f}',font=f(23),fill='#9bdff3')
    draw.text((20,1005),'下排统一比例，单位不是米；形变仅作解释，禁止作为抓取资产或真实形状证据。',font=f(23),fill='#ffda92')
    board.save(out/'depth_counterexample.jpg',quality=94)
    report={'source_mesh_sha256':before,'source_fit_report_sha256':sha(ROOT/'shape_projection_v1/report.json'),
            'type':'explicit hypothetical camera-depth deformation for explanation, NOT model inference',
            'camera':'orthographic assumption inherited from diagnostic fit','hypotheses':rows,
            'source_mesh_modified':False,'exported_hypothetical_mesh':False,'robot_commands_generated':False,
            'limitations':'Only demonstrates ambiguity under this projection model; does not prove equal RGB appearance or physical plausibility under calibrated perspective, shading, texture or multiple views.'}
    assert sha(source)==before
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
