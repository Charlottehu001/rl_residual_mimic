"""Evidence-linked comparison; geometry failures remain failures."""
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('artifacts/rgb_only/hot3d_long_v1/P0001_10a27bf7/raw_v1')


def main():
    out = ROOT / 'object_delivery_v1'
    out.mkdir(exist_ok=False)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 23)
    board = Image.new('RGB', (1200, 960), '#14202e')
    draw = ImageDraw.Draw(board)
    rows = []
    for j, (frame, note) in enumerate([(0, '桌面参考：背面鼓包'), (30, '第二张桌面参考：仍有鼓包'), (120, '较近持物参考：变成薄弯壳')]):
        folder = ROOT / f'object_mesh_frame{frame}'
        report = json.loads((folder / 'report.json').read_text())
        assert report['gt_inputs_used'] is False and report['network_finetuned'] is False
        assert hashlib.sha256(Path(report['input_rgba']).read_bytes()).hexdigest() == report['input_sha256']
        mesh = trimesh.load(folder / 'predicted_mesh.ply', process=False)
        assert len(mesh.vertices) == report['vertices'] and len(mesh.faces) == report['faces']
        assert np.isfinite(mesh.vertices).all()
        assert mesh.faces.min() >= 0 and mesh.faces.max() < len(mesh.vertices)
        with imageio.get_reader(folder / 'mesh_turntable.mp4') as reader:
            count = sum(1 for _ in reader)
        assert count == 36
        # Show first three fixed rendered angles; no geometry modification.
        im = Image.open(folder / 'mesh_views.png').convert('RGB')
        im = im.crop((0, 0, im.width, im.height // 2)).resize((1200, 400))
        # Remove only repetitive title/blank margins, retain all mesh silhouettes.
        board.paste(im.crop((0, 80, 1200, 350)), (0, j * 320 + 50))
        draw.text((12, j * 320 + 10), f'帧{frame} | {note} | 未通过', font=font, fill='white')
        rows.append(dict(frame=frame, vertices=len(mesh.vertices), faces=len(mesh.faces),
                         watertight=bool(mesh.is_watertight), video_frames_decoded=count,
                         visual_observation=note, accepted=False, mesh=str(folder / 'predicted_mesh.glb')))
    assert len({json.loads((ROOT / f'object_mesh_frame{i}/report.json').read_text())['model_revision'] for i in [0,30,120]}) == 1
    board.save(out / 'comparison.jpg', quality=94)
    summary = dict(scope='one HOT3D mouse instance, not whole dataset', object_instances=1,
                   attempted_shape_families=1, reconstruction_variants=3, accepted_meshes=0,
                   isaac_import_verified=False, physics_verified=False, rows=rows,
                   limitations=['RGB-only; prompt a computer mouse.; no target training; pretraining overlap unknown',
                                'frame120 chosen exploratorily after prior failures; not independent test',
                                'apparent size, angle and hand occlusion all changed: not isolated causal test',
                                'no metric scale, object pose, aligned hand-object contact or multiview fusion',
                                'image-derived observations, not GT 3D accuracy'])
    (out / 'audit.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>鼠标三次重建：证据与失败</title>
<style>body{max-width:1200px;margin:30px auto;padding:20px;background:#14202e;color:white;font:19px/1.7 sans-serif}img,video{max-width:100%}a{color:#8ee6ff}</style>
<h1>同一只鼠标：3份预测网格，合格0份</h1>
<p>目的：为人类示范到机器人抓放提供可信物体表面。只用RGB与文字提示 a computer mouse.；不读取数据集CAD/位姿，不训练网络。真实尺度、手物对齐和接触尚未恢复。</p>
<h2>1. 先看真实视频中的信息</h2><img src="../rgb_view_audit_v1/rgb_details.jpg">
<p>人工选取局部仅用于展示。45秒桌面图无遮挡但小；48秒可见底面；49秒顶面更清楚但手遮边缘。底面图仅作检查证据，未输入单图模型或进行多视角融合。</p>
<a href="../rgb_view_audit_v1/uniform_rgb.jpg">每半秒原图对照</a> · <a href="../mouse_input/input.mp4">原始RGB片段</a>
<h2>2. 分割后的可见区域</h2><img src="../object_segmentation_close_v1/segmentation.png">
<p>左：原图局部；中：预测区域；右：实际重建输入。可见像素3425→13892；更多像素不等于完整几何。手挡住的边缘没有被恢复。</p>
<h2>3. 同模型三次结果</h2><img src="comparison.jpg">
<p>前两次背面鼓包，第三次呈薄弯壳。展示角度是预测模型的旋转，不是额外实拍图。三次均非封闭网格；三维精度未测量。视角、遮挡和表观大小同时变化，不能把变化归因于分辨率一个因素。</p>'''
    for i in [0, 30, 120]:
        page += f'<h3>帧{i}的完整旋转视频</h3><video controls preload="metadata" src="../object_mesh_frame{i}/mesh_turntable.mp4"></video><p><a href="../object_mesh_frame{i}/predicted_mesh.glb">预测网格GLB</a> · <a href="../object_mesh_frame{i}/report.json">模型与输入记录</a></p>'
    page += '''<h2>当前结论与下一步</h2><p>本例1个物体、1个外形类别、3次预测，合格0份；未验证Isaac导入或物理抓取。已有Isaac检查脚本不算运行结果。停止无边界换帧；后续要验证如何利用不同真实视角约束形状，并单独处理手遮挡和坐标一致性，不能直接把多张图输入单图网络当成融合。</p><a href="audit.json">完整核验记录</a> · <a href="../review/index.html">此前手预测（历史阶段报告）</a></html>'''
    class Check(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for k, v in attrs:
                if k in ('src', 'href'):
                    assert (out / v).is_file(), v
    Check().feed(page)
    (out / 'index.html').write_text(page)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
