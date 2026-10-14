"""Headless Isaac display-only import. Failed geometry is NOT a physics asset."""
import argparse
import hashlib
import json
from pathlib import Path
import math

ROOT=Path('artifacts/rgb_only/hot3d_long_v1/P0001_10a27bf7/raw_v1')
OUT=ROOT/'isaac_mesh_inspection_v1'
parser=argparse.ArgumentParser()
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
if not args.headless or not args.enable_cameras:raise ValueError('Headless camera export required')
if OUT.exists():raise ValueError('Do not overwrite inspection')
OUT.mkdir()
app=AppLauncher(args).app

import numpy as np
import trimesh
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from pxr import UsdGeom,UsdLux,UsdPhysics,Gf,Vt
import omni.usd
import omni.replicator.core as rep


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    stage=omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
    dome=UsdLux.DomeLight.Define(stage,'/World/Light');dome.CreateIntensityAttr(1800.)
    records=[]
    for j,frame in enumerate([0,30]):
        source=ROOT/f'object_mesh_frame{frame}/predicted_mesh.ply'
        report=json.loads((source.parent/'report.json').read_text())
        assert report['gt_inputs_used'] is False and report['network_finetuned'] is False
        m=trimesh.load(source,process=False)
        records.append({'name':f'Object_reference_{frame}','vertices':m.vertices.copy(),'faces':m.faces.copy(),
                        'colors':np.asarray(m.visual.vertex_colors)[:,:3]/255.,'source':str(source),'sha256':digest(source),
                        'visual_center':[j*.20-.20,0,0],'kind':'same mouse, alternative failed prediction','watertight':bool(m.is_watertight)})
    source=ROOT/'wilor/000119_predicted_mesh.npz'
    with np.load(source,allow_pickle=False) as z:
        ids=np.flatnonzero(z['right']==1)
        assert len(ids)==1
        v=z['vertices'][ids[0]];faces=z['faces']
    records.append({'name':'Predicted_right_hand','vertices':v,'faces':faces,'colors':np.tile([.3,.65,.9],(len(v),1)),
                    'source':str(source),'sha256':digest(source),'visual_center':[.20,0,0],'kind':'hand-local prediction; not aligned to either object'})
    audited=[]
    for r in records:
        v=np.asarray(r['vertices'],dtype=float);f=np.asarray(r['faces'],dtype=int)
        assert np.isfinite(v).all() and f.min()>=0 and f.max()<len(v)
        center=(v.min(0)+v.max(0))*.5;scale=.14/np.ptp(v,axis=0).max()
        display=(v-center)*scale+np.array(r['visual_center'])
        mesh=UsdGeom.Mesh.Define(stage,'/World/'+r['name'])
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(display.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr([3]*len(f));mesh.CreateFaceVertexIndicesAttr(f.flatten().tolist())
        mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
        colors=mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
        colors.Set(Vt.Vec3fArray.FromNumpy(np.asarray(r['colors'],dtype=np.float32)))
        mesh.GetPrim().SetCustomDataByKey('inspection_only',True)
        mesh.GetPrim().SetCustomDataByKey('accepted_for_physics',False)
        assert not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
        assert not mesh.GetPrim().HasAPI(UsdPhysics.RigidBodyAPI)
        restored=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
        err=float(np.abs(restored-display).max());assert err<1e-6
        audited.append({k:v for k,v in r.items() if k not in ('vertices','faces','colors')})
        audited[-1].update(vertices=len(v),faces=len(f),display_scale_factor=float(scale),usd_point_roundtrip_max_error=err)
    stage.GetRootLayer().Export(str((OUT/'inspection_only.usda').resolve()))
    camera=rep.create.camera(position=(.36,-.50,.32),look_at=(0,0,0),focal_length=35.)
    product=rep.create.render_product(camera,(1200,800));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    for _ in range(12):app.update()
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',25)
    pictures=[]
    with imageio.get_writer(OUT/'inspection.mp4',fps=8,codec='libx264',macro_block_size=1) as writer:
        for i in range(24):
            theta=2*math.pi*i/24
            with camera:rep.modify.pose(position=(.58*math.cos(theta),.58*math.sin(theta),.35),look_at=(0,0,0))
            rep.orchestrator.step(rt_subframes=4)
            data=rgb.get_data();assert data.shape[:2]==(800,1200)
            pic=Image.fromarray(np.asarray(data)[:,:,:3]).convert('RGB')
            canvas=Image.new('RGB',(1200,900),'#14202e');canvas.paste(pic,(0,70));d=ImageDraw.Draw(canvas)
            d.text((15,8),'Isaac真实渲染：两份同一鼠标预测 + 一帧预测右手',font=font,fill='white')
            d.text((15,40),'仅格式检查；各自缩放分开展示，不是手物对齐或碰撞资产',font=font,fill='#ffda92')
            d.text((15,868),'形状仍失败；无重力/碰撞/控制，不代表抓取成功',font=font,fill='white')
            writer.append_data(np.asarray(canvas))
            if i in [0,6,12,18]:canvas.save(OUT/f'view_{i:02d}.jpg',quality=93);pictures.append(canvas.resize((600,450)))
    board=Image.new('RGB',(1200,900))
    for j,pic in enumerate(pictures):board.paste(pic,(j%2*600,j//2*450))
    board.save(OUT/'isaac_views.jpg',quality=94)
    with imageio.get_reader(OUT/'inspection.mp4') as reader:assert sum(1 for _ in reader)==24
    result={'status':'display-only import verified, NOT physics-ready','records':audited,
            'object_instance_count':1,'object_prediction_variants':2,'object_shape_families':1,'hand_meshes':1,
            'accepted_object_meshes':0,'physics_grasp_verified':False,'collision_enabled':False,
            'hand_object_alignment_performed':False,'scale_note':'each mesh independently normalized to 0.14 stage units for display; not recovered metric dimensions',
            'gt_used':False,'video_frames_verified':24}
    (OUT/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('ISAAC_IMPORT_INSPECTION_COMPLETE',json.dumps(result,ensure_ascii=False),flush=True)


try:main()
finally:app.close(wait_for_replicator=False)
