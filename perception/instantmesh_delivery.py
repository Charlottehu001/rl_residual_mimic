"""Render raw network outputs and fit fixed geometry to RGB-predicted silhouettes."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import cv2, trimesh, pyrender
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.trellis_mesh_delivery import camera_pose
from perception.grasp_shape_projection import fit,project,raster,iou
BASE=Path('artifacts/rgb_only/contact_cylinder_v1')
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=BASE/'instantmesh_automatic_v1');p.add_argument('--projection',action='store_true');a=p.parse_args()
    source=a.source;report=json.loads((source/'report.json').read_text());font=ImageFont.truetype(FONT,21);small=ImageFont.truetype(FONT,17)
    renderer=pyrender.OffscreenRenderer(448,448);boards=[];sections=[];stats=[]
    for rec in report['results']:
        folder=source/Path(rec['source']['image']).stem
        mesh=trimesh.load(folder/'mesh.ply',process=False)
        assert sha(folder/'mesh.ply')==rec['mesh_sha256']
        scene=pyrender.Scene(bg_color=[.07,.1,.15,1],ambient_light=[.45]*3)
        material=pyrender.MetallicRoughnessMaterial(baseColorFactor=[.32,.7,.92,1],metallicFactor=0,roughnessFactor=.8,doubleSided=True)
        scene.add(pyrender.Mesh.from_trimesh(mesh,material=material,smooth=False))
        extent=float(mesh.extents.max());center=mesh.bounds.mean(0)
        cam=scene.add(pyrender.OrthographicCamera(xmag=extent*.67,ymag=extent*.67,znear=.001,zfar=20))
        light=scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=2.5))
        rgba=Image.open(folder/'input_rgba.png').convert('RGBA');bg=Image.new('RGBA',rgba.size,'#eeeeee');bg.alpha_composite(rgba);inp=ImageOps.contain(bg.convert('RGB'),(400,400))
        previews=[]
        with imageio.get_writer(folder/'turntable.mp4',fps=12,codec='libx264',macro_block_size=1) as writer:
            for n in range(36):
                pose=camera_pose(n*2*np.pi/36,center,extent*2);scene.set_pose(cam,pose);scene.set_pose(light,pose)
                rgb,depth=renderer.render(scene);assert (depth>0).any()
                frame=Image.new('RGB',(960,544),'#142331');d=ImageDraw.Draw(frame)
                d.text((15,8),'自动 RGB 区域 → 六视角预测 → InstantMesh 三维输出',font=font,fill='white')
                frame.paste(inp,((448-inp.width)//2,60+(400-inp.height)//2));frame.paste(Image.fromarray(rgb),(496,45))
                d.text((15,485),folder.name+'；模型生成形状，无人工类别或几何模板',font=small,fill='white')
                d.text((15,514),'任意尺度；背面为预测；生成完成不等于几何或抓取验证通过',font=small,fill='#ffd18a')
                writer.append_data(np.asarray(frame))
                if n in [0,6,12,18,24,30]:previews.append(Image.fromarray(rgb))
                if n==6:boards.append(frame.copy());frame.save(folder/'preview.jpg',quality=94)
        six=Image.new('RGB',(1344,896))
        for i,im in enumerate(previews):six.paste(im,(i%3*448,i//3*448))
        six.save(folder/'six_views.jpg',quality=94)
        counts=np.bincount(mesh.edges_unique_inverse);parts=mesh.split(only_watertight=False)
        row={'id':folder.name,'vertices':len(mesh.vertices),'faces':len(mesh.faces),'boundary_edges':int((counts==1).sum()),'nonmanifold_edges':int((counts>2).sum()),'components':len(parts),'watertight':bool(mesh.is_watertight),'volume':float(mesh.volume),'extents':mesh.extents.tolist(),'principal_spans':np.ptp((mesh.vertices-mesh.vertices.mean(0))@np.linalg.svd(mesh.vertices-mesh.vertices.mean(0),full_matrices=False)[2].T,axis=0).tolist()}
        stats.append(row)
        sections.append(f'<section><h2>{folder.name}</h2><video controls src="{folder.name}/turntable.mp4"></video><p><a href="{folder.name}/mesh.glb">原始 GLB</a> · <a href="{folder.name}/mesh.ply">原始 PLY</a> · <a href="{folder.name}/predicted_views.png">六个生成视角（非实拍）</a></p><pre>{json.dumps(row,ensure_ascii=False,indent=2)}</pre></section>')
        print('RENDERED',row,flush=True)
    renderer.delete()
    board=Image.new('RGB',(1920,544*((len(boards)+1)//2)),'#142331')
    for i,im in enumerate(boards):board.paste(im,(i%2*960,i//2*544))
    board.save(source/'overview.jpg',quality=92)
    (source/'geometry_stats.json').write_text(json.dumps(stats,indent=2))
    if a.projection:
        rec=report['results'][0];folder=source/Path(rec['source']['image']).stem
        mesh=trimesh.load(folder/'mesh.ply',process=False);center=mesh.bounds.mean(0);extent=mesh.extents.max();v=(mesh.vertices-center)/extent;hull=(mesh.convex_hull.vertices-center)/extent
        fits=[];board=Image.new('RGB',(1440,1620),'#142331');d=ImageDraw.Draw(board)
        manifest=json.loads((BASE/'input/rgb_manifest.json').read_text())
        for j,i in enumerate([0,11,23]):
            rgbpath=BASE/'input'/f'{i:06d}.png';assert sha(rgbpath)==manifest['frames'][i]['input_sha256']
            path=BASE/'sam2_automatic_v1/masks'/rgbpath.name;mask=np.array(Image.open(path))>0;im=Image.open(rgbpath).convert('RGB')
            if mask.shape!=np.array(im).shape[:2]:raise ValueError('Mask/RGB dimensions differ')
            ys,xs=np.where(mask);c=np.array([(xs.min()+xs.max())/2,(ys.min()+ys.max())/2]);size=int(np.ceil(max(np.ptp(xs)+1,np.ptp(ys)+1)*1.5));lo=np.floor(c-size/2).astype(int);crop=tuple(map(int,np.r_[lo,lo+size]));side=128
            target=np.array(Image.fromarray(mask).crop(crop).resize((side,side),Image.Resampling.NEAREST))>0
            params,st=fit(hull,target);uv=project(v,params);exact=raster(uv,side,mesh.faces)
            fulluv=uv*size/side+lo;full=np.zeros(mask.shape,np.uint8)
            for tri in np.round(fulluv).astype(np.int32)[mesh.faces]:cv2.fillConvexPoly(full,tri,1)
            st.update(frame=i,parameters=params.tolist(),crop=list(crop),native_iou=iou(full>0,mask),triangle_iou=iou(exact,target),rgb_sha256=sha(rgbpath),mask_sha256=sha(path))
            overlay=np.array(im)
            for m,color in [(mask,[0,255,100]),(full>0,[255,165,30])]:
                contours,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,contours,-1,color,2)
            for col,image in enumerate([im,Image.fromarray(overlay),Image.fromarray(full*255).convert('RGB')]):board.paste(ImageOps.contain(image.crop(crop),(465,450)),(col*480+8,j*510+55))
            d.text((15,j*510+15),f'原 RGB 帧 {i}   |   绿：预测分割，橙：固定网格投影   |   重合率 {st["native_iou"]:.3f}',font=font,fill='white')
            fits.append(st);print('FIT',st,flush=True)
        d.text((15,1570),'轮廓一致性不是三维准确率；独立正交投影拟合；没有改变网格、使用真值或训练网络。',font=font,fill='#ffd18a')
        board.save(source/'projection_normalized.jpg',quality=94)
        (source/'projection_normalized.json').write_text(json.dumps({'results':fits,'mesh_sha256':rec['mesh_sha256'],'gt_used':False,'geometry_changed':False,'canonical_normalization_extent':float(extent),'camera':'independent orthographic approximation; uniform unit normalization before fitting','metric_scale_known':False},indent=2))
    intro='<h1>自动 RGB → 多视角预测 → 物体网格</h1><p>固定 HaWoR 主模型不变。本页运行报告中记录的 InstantMesh 官方前馈版本；没有在目标视频训练网络。4个候选区域不等于4个独立物体。预训练交集未知。</p><p>没有类别文字、人工点击或几何模板；使用已有自动候选。视频窗口为此前人工选择的开发片段。生成视角不是实拍，归一化坐标不是米制真值。</p><p><a href="report.json">模型与输入记录</a> · <a href="geometry_stats.json">几何统计</a></p>'
    if a.projection:intro+='<h2>原视频轮廓检查</h2><img src="projection_normalized.jpg"><p>此处只检验预测轮廓拟合，不能证明背面、真实接触或机器人已完成任务。</p>'
    (source/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{max-width:1100px;margin:30px auto;background:#142331;color:white;font:18px sans-serif;line-height:1.7}video,img{max-width:100%}a{color:#9de4ff}section{margin:30px 0}</style>'+intro+''.join(sections))
    counts={}
    for path in sorted(source.glob('*/turntable.mp4')):
        with imageio.get_reader(path) as reader:counts[str(path.relative_to(source))]=sum(1 for _ in reader)
        assert counts[str(path.relative_to(source))]==36
    (source/'verification.json').write_text(json.dumps({'fully_decoded_videos':counts,'mesh_count':len(stats),'geometry_modified':False},indent=2))
if __name__=='__main__':main()
