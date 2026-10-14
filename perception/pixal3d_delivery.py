"""Render raw Pixal3D predictions, including author control, without geometry editing."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import argparse,json
from pathlib import Path
import numpy as np,trimesh,pyrender,imageio.v2 as imageio
from PIL import Image,ImageOps,ImageDraw,ImageFont
from perception.trellis_mesh_delivery import camera_pose
from perception.multiobject_frozen import sha
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a=p.parse_args()
    report=json.loads((a.source/'report.json').read_text());renderer=pyrender.OffscreenRenderer(448,448);font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',20)
    for r in report['results']:
        if not r['completed']:continue
        folder=a.source/Path(r['source']['image']).stem;mesh=trimesh.load(folder/'mesh.ply',process=False);assert sha(folder/'mesh.ply')==r['mesh_sha256']
        scene=pyrender.Scene(bg_color=[.07,.1,.15,1],ambient_light=[.45]*3);mat=pyrender.MetallicRoughnessMaterial(baseColorFactor=[.9,.65,.3,1],metallicFactor=0,roughnessFactor=.8,doubleSided=True)
        scene.add(pyrender.Mesh.from_trimesh(mesh,material=mat,smooth=False));extent=float(mesh.extents.max());center=mesh.bounds.mean(0)
        cam=scene.add(pyrender.OrthographicCamera(xmag=extent*.67,ymag=extent*.67,znear=.001,zfar=20));light=scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=2.5))
        ip=folder/'input_rgba.png'
        if not ip.exists() and r['author_control']:ip=Path('tools/Pixal3D-paper/assets/test_image')/r['source']['image']
        inp=Image.open(ip).convert('RGBA');bg=Image.new('RGBA',inp.size,'#eeeeee');bg.alpha_composite(inp);inp=ImageOps.contain(bg.convert('RGB'),(400,400))
        with imageio.get_writer(folder/'turntable.mp4',fps=12,codec='libx264',macro_block_size=1) as writer:
            for i in range(36):
                pose=camera_pose(i*2*np.pi/36,center,extent*2);scene.set_pose(cam,pose);scene.set_pose(light,pose);rgb,depth=renderer.render(scene);assert (depth>0).any()
                frame=Image.new('RGB',(960,544),'#142231');d=ImageDraw.Draw(frame);d.text((12,8),'Pixal3D 论文版：单图 → 三维形状（固定作者参数）',font=font,fill='white');frame.paste(inp,((448-inp.width)//2,60+(400-inp.height)//2));frame.paste(Image.fromarray(rgb),(496,45));d.text((12,488),('作者控制图，不计测试' if r['author_control'] else '新视频自动候选；没有文字类别或几何模板'),font=font,fill='white');d.text((12,516),'背面是预测；无真实尺度；生成不代表几何准确或抓放成功',font=font,fill='#ffcf8a');writer.append_data(np.asarray(frame))
                if i==6:frame.save(folder/'preview.jpg',quality=93)
        with imageio.get_reader(folder/'turntable.mp4') as reader:assert sum(1 for _ in reader)==36
        print('RENDERED',folder,flush=True)
    renderer.delete()
if __name__=='__main__':main()
