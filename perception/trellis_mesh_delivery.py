"""Offscreen renders of unchanged generated geometry, with input and provenance."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import argparse
import html
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import imageio.v2 as imageio
import trimesh
import pyrender

FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'

def camera_pose(angle, center, distance):
    eye=center+distance*np.array([np.cos(angle)*.92,np.sin(angle)*.92,.4])
    z=(eye-center)/np.linalg.norm(eye-center)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    pose=np.eye(4);pose[:3,:3]=np.stack([x,y,z],axis=1);pose[:3,3]=eye
    return pose

def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);args=ap.parse_args()
    report=json.loads((args.source/'report.json').read_text());protocol=report['protocol']
    render=pyrender.OffscreenRenderer(448,448)
    font=ImageFont.truetype(FONT,20);small=ImageFont.truetype(FONT,16)
    boards=[];clips=[];sections=[]
    for entry,rec in zip(protocol['inputs'],report['results']):
        folder=args.source/rec['id']
        if not rec['complete']:continue
        mesh=trimesh.load(folder/'raw.ply',process=False)
        center=mesh.bounds.mean(axis=0);extent=float(mesh.extents.max())
        scene=pyrender.Scene(bg_color=[.07,.1,.15,1],ambient_light=[.45,.45,.45])
        material=pyrender.MetallicRoughnessMaterial(baseColorFactor=[.32,.7,.92,1],metallicFactor=0,roughnessFactor=.8,doubleSided=True)
        scene.add(pyrender.Mesh.from_trimesh(mesh,material=material,smooth=False))
        cam=scene.add(pyrender.OrthographicCamera(xmag=extent*.67,ymag=extent*.67,znear=.001,zfar=20))
        light=scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=2.5))
        rgba=Image.open(entry['image']).convert('RGBA')
        bg=Image.new('RGBA',rgba.size,'#e7e7e7');bg.alpha_composite(rgba)
        inp=ImageOps.contain(bg.convert('RGB'),(400,400))
        previews=[];video=folder/'turntable.mp4'
        with imageio.get_writer(video,fps=12,codec='libx264',macro_block_size=1) as writer:
            for n in range(36):
                pose=camera_pose(n*2*np.pi/36,center,extent*2)
                scene.set_pose(cam,pose);scene.set_pose(light,pose)
                rgb,depth=render.render(scene)
                if not (depth>0).any():raise ValueError('Empty mesh render')
                frame=Image.new('RGB',(960,544),'#121e2b');d=ImageDraw.Draw(frame)
                d.text((20,10),f'{rec["id"]}：RGB预测区域 → 模型生成网格',font=font,fill='white')
                frame.paste(inp,((448-inp.width)//2,65+(400-inp.height)//2));frame.paste(Image.fromarray(rgb),(496,45))
                d.text((20,485),'原始预测抠图；没有人工指定类别或形状',font=small,fill='white')
                d.text((20,514),'任意尺度；背面为模型推测；不是已验证物体或碰撞资产',font=small,fill='#ffc87a')
                writer.append_data(np.asarray(frame))
                if n in [0,6,12,18,24,30]:previews.append(Image.fromarray(rgb))
                if n==6:boards.append(frame.copy())
        six=Image.new('RGB',(1344,896))
        for i,im in enumerate(previews):six.paste(im,(i%3*448,i//3*448))
        six.save(folder/'six_views.jpg',quality=92)
        with imageio.get_reader(video) as reader:assert sum(1 for _ in reader)==36
        clips.append(video)
        sections.append(f'<section><h2>{html.escape(rec["id"])}</h2><p>{rec["vertices"]} 顶点 / {rec["faces"]} 三角面；边界边 {rec["boundary_edges"]}；封闭={rec["watertight"]}。拓扑封闭不证明物体正确。</p><video controls preload="metadata" src="{rec["id"]}/turntable.mp4"></video><details><summary>六面查看与原始文件</summary><img src="{rec["id"]}/six_views.jpg"><p><a href="{rec["id"]}/raw.glb">GLB</a> · <a href="{rec["id"]}/raw.ply">PLY</a> · <a href="{rec["id"]}/report.json">数值记录</a></p></details></section>')
        print('RENDERED',rec['id'],flush=True)
    render.delete()
    if boards:
        board=Image.new('RGB',(1920,544*((len(boards)+1)//2)),'#121e2b')
        for i,im in enumerate(boards):board.paste(im,(i%2*960,i//2*544))
        board.save(args.source/'overview.jpg',quality=90)
        boards[0].save(args.source/'preview.jpg',quality=92)
        with imageio.get_writer(args.source/'all_meshes.mp4',fps=12,codec='libx264',macro_block_size=1) as writer:
            for path in clips:
                with imageio.get_reader(path) as reader:
                    for frame in reader:writer.append_data(frame)
        with imageio.get_reader(args.source/'all_meshes.mp4') as reader:decoded=sum(1 for _ in reader)
        assert decoded==len(clips)*36
    else:decoded=0
    intro=f'<h1>TRELLIS：真实生成网格交付</h1><p>本页 {len(clips)} 个成功生成的区域网格，不是 {len(clips)} 个独立物体，不代表验证合格的形状。</p><p>输入是单段RGB视频的自动运动候选和预测分割；未用数据集CAD、姿态真值、类别文字、人工几何或真实尺寸。固定随机种子42，公开预训练权重，无微调。当前片段此前人工选定，预训练重叠未知。</p><p>目前未解决候选中手臂/背景/物体部件混入、跨帧身份、三维尺度和接触。不把这些原始网格直接用于机器人碰撞。</p><video controls src="all_meshes.mp4"></video><p><a href="overview.jpg">全部输入与形状总览</a> · <a href="protocol.json">模型/权重/输入哈希</a> · <a href="report.json">完整数值</a></p>'
    if protocol['mode']=='author':intro=intro.replace('输入是单段RGB视频的自动运动候选和预测分割','本页仅作者示例安装冒烟测试，不计项目结果。输入是作者提供的RGBA图片')
    if protocol['mode']=='diagnostic':
        intro='<h1>限定诊断对照：不能当作新增独立物体</h1><p>带author前缀的项目是作者示例，不属于HOT3D视频。其余是自动选中观察的设置变体：双图、背景或官方网页默认参数对照。没有通过物体身份、尺度或接触验证。</p><video controls src="all_meshes.mp4"></video><p><a href="protocol.json">每项实际输入和设置</a> · <a href="report.json">原始数值</a></p>'
    page='<!doctype html><meta charset="utf-8"><title>RGB → 物体网格</title><style>body{max-width:1100px;margin:30px auto;background:#111d29;color:#eee;font:18px sans-serif;line-height:1.7}a{color:#8bd5ff}video,img{max-width:100%}section{padding:20px;margin:20px 0;background:#1d2c3c}</style>'+intro+''.join(sections)
    (args.source/'index.html').write_text(page)
    (args.source/'delivery.json').write_text(json.dumps(dict(meshes_rendered=len(clips),videos_fully_decoded=len(clips)+bool(clips),combined_frames=decoded,raw_geometry_modified=False,render_style='uniform material, unchanged vertices and faces; orthographic orbit camera',unique_object_count=None,accepted_geometry_count=0),indent=2))

if __name__=='__main__':main()
