"""Import two automatic RGB predictions into Isaac for display only, never physics."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')
OUT=ROOT/'isaac_automatic_mesh_preview_v1'
parser=argparse.ArgumentParser()
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser);args=parser.parse_args()
if not args.headless or not args.enable_cameras:raise ValueError('Only headless image export')
OUT.mkdir(exist_ok=False)
app=AppLauncher(args).app

import numpy as np
import trimesh
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from pxr import UsdGeom,UsdLux,UsdPhysics,Vt,Gf
import omni.usd
import omni.replicator.core as rep

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    tp=ROOT/'trellis_appearance_v1';protocol=json.loads((tp/'protocol.json').read_text());entry=protocol['inputs'][0]
    assert protocol['gt_used'] is False and protocol['manual_class'] is False
    sr=ROOT/'triposr_automatic_control_v1';tr=json.loads((sr/'report.json').read_text())
    assert tr['input_sha256']==entry['sha256'] and tr['gt_inputs_used'] is False
    files=[tp/entry['id']/'raw.ply',sr/'predicted_mesh.ply']
    stage=omni.usd.get_context().get_stage();UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim());UsdLux.DomeLight.Define(stage,'/World/Light').CreateIntensityAttr(400.)
    records=[]
    for j,(name,p) in enumerate(zip(['TRELLIS','TripoSR'],files)):
        mesh=trimesh.load(p,process=False);v=np.asarray(mesh.vertices);f=np.asarray(mesh.faces)
        assert np.isfinite(v).all() and len(f)>0
        scale=.14/mesh.extents.max();display=(v-mesh.bounds.mean(axis=0))*scale+np.array([-.1+.2*j,0,0])
        prim=UsdGeom.Mesh.Define(stage,f'/World/{name}');prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(display.astype(np.float32)))
        prim.CreateFaceVertexCountsAttr([3]*len(f));prim.CreateFaceVertexIndicesAttr(f.flatten().tolist());prim.CreateSubdivisionSchemeAttr('none');prim.CreateDoubleSidedAttr(True)
        prim.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([[.25,.65,.95] if j==0 else [.95,.63,.25]]))
        prim.GetPrim().SetCustomDataByKey('inspection_only',True);prim.GetPrim().SetCustomDataByKey('accepted_for_physics',False)
        assert not prim.GetPrim().HasAPI(UsdPhysics.CollisionAPI) and not prim.GetPrim().HasAPI(UsdPhysics.RigidBodyAPI)
        error=float(np.abs(np.asarray(prim.GetPointsAttr().Get())-display).max());assert error<1e-6
        records.append(dict(model=name,source=str(p),sha256=sha(p),vertices=len(v),faces=len(f),display_scale_factor=float(scale),usd_point_max_error=error,accepted_for_physics=False))
    stage.GetRootLayer().Export(str((OUT/'inspection_only.usda').resolve()))
    camera=UsdGeom.Camera.Define(stage,'/World/Camera');camera.CreateFocalLengthAttr(35.)
    camera.CreateHorizontalApertureAttr(36.);camera.CreateVerticalApertureAttr(24.)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.001,100.))
    camera_pose=camera.AddTransformOp()
    product=rep.create.render_product(str(camera.GetPath()),(1200,800));annotator=rep.AnnotatorRegistry.get_annotator('rgb');annotator.attach([product])
    for _ in range(12):app.update()
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',24);pictures=[]
    with imageio.get_writer(OUT/'inspection.mp4',fps=8,codec='libx264',macro_block_size=1) as writer:
        for i in range(24):
            theta=i*math.tau/24
            eye=Gf.Vec3d(.5*math.cos(theta),.5*math.sin(theta),.28)
            camera_pose.Set(Gf.Matrix4d().SetLookAt(eye,Gf.Vec3d(0,0,0),Gf.Vec3d(0,0,1)).GetInverse())
            for _ in range(10):app.update()
            data=np.asarray(annotator.get_data());assert data.shape[:2]==(800,1200),data.shape
            canvas=Image.new('RGB',(1200,900),'#14202e');canvas.paste(Image.fromarray(data[:,:,:3]),(0,65));d=ImageDraw.Draw(canvas)
            d.text((16,6),'Isaac真实显示：同一自动RGB抠图的两种网格预测',font=font,fill='white')
            d.text((16,35),'蓝：TRELLIS / 橙：TripoSR；分别归一化展示，不是米制恢复',font=font,fill='#ffda92')
            d.text((16,868),'仅文件接口验证；形状未通过，无碰撞、无重力、无机器人抓取',font=font,fill='white')
            writer.append_data(np.asarray(canvas))
            print('CAPTURE',i,flush=True)
            if i in [0,6,12,18]:canvas.save(OUT/f'view_{i:02d}.jpg',quality=94);pictures.append(canvas.resize((600,450)))
    board=Image.new('RGB',(1200,900))
    for i,pic in enumerate(pictures):board.paste(pic,(i%2*600,i//2*450))
    board.save(OUT/'views.jpg',quality=94)
    with imageio.get_reader(OUT/'inspection.mp4') as reader:count=sum(1 for _ in reader)
    assert count==24
    report=dict(records=records,gt_used=False,manual_class=False,manual_geometry=False,source_rgb_sha256=entry['sha256'],
        mesh_prediction_variants=2,independent_objects_demonstrated=None,accepted_geometry_count=0,physics_enabled=False,robot_commands=False,
        recovered_metric_scale=False,display_normalization='each longest bounding-box extent set to 0.14 stage units, solely for separate display',video_decoded_frames=count)
    (OUT/'report.json').write_text(json.dumps(report,indent=2));print('ISAAC_DISPLAY_IMPORT_COMPLETE',flush=True)

try:main()
finally:app.close(wait_for_replicator=False)
