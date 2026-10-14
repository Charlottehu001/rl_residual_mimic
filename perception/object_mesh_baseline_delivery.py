"""Evidence-backed delivery of automatic RGB proposals, tracking and mesh failures."""
import json
import re
import subprocess
from pathlib import Path
import importlib.metadata
import numpy as np
import trimesh
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.triposg_run import sha

ROOT=Path('artifacts/rgb_only/contact_cylinder_v1')
OUT=ROOT/'mesh_baseline_2026-09-29'
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'

def main():
    OUT.mkdir(exist_ok=True)
    groups=['trellis_mesh_v1','trellis_appearance_v1','trellis_ablation_v1','trellis_demo_defaults_v1']
    records=[];videos={};reports={}
    for name in groups:
        p=ROOT/name;report=json.loads((p/'report.json').read_text());delivery=json.loads((p/'delivery.json').read_text())
        assert report['complete'] and delivery['raw_geometry_modified'] is False
        for r in report['results']:
            assert r['complete'] and sha(p/r['id']/'raw.ply')==r['mesh_sha256']
            records.append(dict(group=name,author_control=r['id'].startswith('author_'),**r))
            videos[str((p/r['id']/'turntable.mp4').relative_to(ROOT))]=36
        videos[str((p/'all_meshes.mp4').relative_to(ROOT))]=len(report['results'])*36
        reports[name]=dict(report_sha256=sha(p/'report.json'),delivery_sha256=sha(p/'delivery.json'))
    for name in ['sam2_automatic_v1','sam2_automatic_reverse_v1']:
        r=json.loads((ROOT/name/'report.json').read_text())
        assert r['manual_target_selection'] is False and r['gt_inputs_used'] is False
        for frame in r['frames']:assert sha(ROOT/name/'masks'/f'{frame["frame"]:06d}.png')==frame['mask_sha256']
        videos[f'{name}/tracking.mp4']=150
        reports[name]=dict(nonempty_frames=r['nonempty_frames'],report_sha256=sha(ROOT/name/'report.json'))
    bidirectional=json.loads((ROOT/'bidirectional_automatic_v1/report.json').read_text())
    assert bidirectional['manual_seed_frames']==[]
    videos['bidirectional_automatic_v1/comparison.mp4']=150
    control=ROOT/'triposr_automatic_control_v1'
    if not (control/'report.json').exists():raise RuntimeError('TripoSR control not finished')
    tr=json.loads((control/'report.json').read_text());mesh=trimesh.load(control/'predicted_mesh.ply',process=False)
    edges=np.bincount(mesh.edges_unique_inverse)
    control_metrics=dict(vertices=len(mesh.vertices),faces=len(mesh.faces),watertight=bool(mesh.is_watertight),boundary_edges=int((edges==1).sum()),extents=mesh.extents.tolist(),geometry_approved=False,metric_scale_known=False)
    videos['triposr_automatic_control_v1/mesh_turntable.mp4']=36
    isaac=ROOT/'isaac_automatic_mesh_preview_v1'
    ir=json.loads((isaac/'report.json').read_text())
    assert ir['physics_enabled'] is False and ir['robot_commands'] is False and ir['accepted_geometry_count']==0
    for rec in ir['records']:assert sha(Path(rec['source']))==rec['sha256']
    videos['isaac_automatic_mesh_preview_v1/inspection.mp4']=24
    decoded={}
    for name,expected in videos.items():
        with imageio.get_reader(ROOT/name) as reader:count=sum(1 for _ in reader)
        assert count==expected,(name,count,expected)
        decoded[name]=count
    # Actual saved mesh renders, not illustrations or replacement shapes.
    panels=[('自动抠图',ROOT/'appearance_proposals_v1/000000_candidate_049.png'),
            ('新模型：默认设置，仍是薄片',ROOT/'trellis_appearance_v1/000000_candidate_049/six_views.jpg'),
            ('同一自动抠图：原模型对照',control/'mesh_views.png'),
            ('自动双向跟踪：第60帧',ROOT/'bidirectional_automatic_v1/000060.jpg')]
    board=Image.new('RGB',(1600,1040),'#122131');font=ImageFont.truetype(FONT,24)
    for i,(title,path) in enumerate(panels):
        im=Image.open(path).convert('RGBA');bg=Image.new('RGBA',im.size,'#dddddd');bg.alpha_composite(im)
        tile=ImageOps.contain(bg.convert('RGB'),(780,460));x=i%2*800;y=i//2*520
        board.paste(tile,(x+(800-tile.width)//2,y+50+(460-tile.height)//2));ImageDraw.Draw(board).text((x+15,y+8),title,font=font,fill='white')
    board.save(OUT/'result_board.jpg',quality=93)
    project=[r for r in records if not r['author_control']]
    result=dict(project_trellis_mesh_outputs=len(project),triposr_control_mesh_outputs=1,
        author_trellis_controls_total=2,unique_object_count=None,accepted_geometry_count=0,
        tracking=reports,tracking_bidirectional_counts=bidirectional['status_counts'],control_metrics=control_metrics,
        videos_fully_decoded=decoded,gt_used=False,network_finetuned=False,manual_class_or_geometry_in_new_inference=False,
        source_clip_manually_selected=True,strict_unseen_status='unknown pretrained overlap',
        new_robot_commands_generated=False,new_isaac_physics_runs=0,new_isaac_display_runs=2,isaac_display_cases=1,rl_training_started=False,
        isaac_display_report_sha256=sha(isaac/'report.json'),
        model_findings='TRELLIS raw meshes generated but automatic clean views collapse to thin planes under pipeline defaults, two-view, white background and official demo defaults. No general accuracy ranking established.',
        new_value='Automatic motion-to-appearance proposals and initial/terminal tracking seeds replace manual category/seed choice; not verified 3D identity or contact.',
        failed_attempts=['SIFT bridge: no accepted matches among 15 sources','Concurrent author-crate decode and SAM2 exceeded GPU memory; incomplete directories retained with _oom suffix; rerun serialized and decode CPU offload for ablation','Isaac synchronous Replicator step stalled; stopped and preserved _render_wait; direct USD camera succeeded. First completed render overexposed; retained _bright, light reduced from 1800 to 400; geometry unchanged.'],
        mesh_records=records)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>RGB自动选物与网格：本轮交付</title>
<style>body{{max-width:1160px;margin:30px auto;padding:0 20px;background:#122131;color:#eee;font:18px/1.7 sans-serif}}video,img{{max-width:100%}}a{{color:#8fd5ff}}section{{background:#203145;margin:24px 0;padding:24px}}.warn{{background:#523726;padding:20px}}td,th{{padding:10px;border:1px solid #789}}table{{border-collapse:collapse}}</style>
<h1>本轮交付：自动选物、连续跟踪、真实模型网格</h1>
<p>最终目标仍是：单段第一人称RGB → 未知刚性物体的形状/运动与人手抓取约束 → Franka+Robotiq抓、搬、放。固定HaWoR主模型、WiLoR备用，没有新增手模型或开始RL训练。</p>
<div class="warn">本轮新增 {len(project)} 份TRELLIS项目网格 + 1份原模型同输入对照；不是 {len(project)+1} 种物体。可验证形状仍为0，尚未完成新物体的Isaac抓放。旧人工圆柱仿真不能代替这一结果。</div>
<img src="result_board.jpg">
<section><h2>1. 实质推进：不再人工指定罐子或点击跟踪起点</h2><p>固定视频的418个自动分割区域，经运动与任一手的接近筛查，得到15个区域。利用已有图像编码器DINO（把图片变成可比较的特征）进行外观匹配，找出4个清晰观察假设。最高分自动选中第0帧候选49；另一时刻最相似观察是149帧候选5。它们在画面里是罐身，但代码没有输入“罐子”、左右手选择或几何模板。盖子和背景误匹配仍保留。</p><img src="../appearance_proposals_v1/proposals.jpg"><p>相似度不是概率或准确率，候选不等于真实物体身份；当前视频窗口是以前人工选定的开发案例，不能称盲测。</p></section>
<section><h2>2. 自动起点的双向视频跟踪</h2><video controls src="../bidirectional_automatic_v1/comparison.mp4"></video><p>绿色：前后两个方向都预测为物体；青色/紫色：单方向预测。正向 {reports['sam2_automatic_v1']['nonempty_frames']}/150 帧非空。双向统计：{bidirectional['status_counts']}。一致仅是同一个模型的二维自洽，不是精度；两次跟踪都使用了由整段视频确定的起点，是离线方法。没有用补帧隐藏缺失。</p><p><a href="../sam2_automatic_v1/tracking.mp4">正向视频</a> · <a href="../sam2_automatic_reverse_v1/tracking.mp4">倒序视频</a> · <a href="../bidirectional_automatic_v1/report.json">逐帧记录</a></p></section>
<section><h2>3. 已安装并实际运行的图像到三维模型</h2><p>TRELLIS初代输入抠出的RGB物体，输出三角网格。作者示例能形成三维结构，但本项目自动候选多数输出薄片或错误结构。完整抠图、两张自动匹配观察联合生成、白背景对照、作者网页默认参数均已实际运行，未解决这一问题。不通过拉厚、圆柱替换或封洞把失败伪装成物体恢复。</p><video controls src="../trellis_appearance_v1/all_meshes.mp4"></video><p><a href="../trellis_mesh_v1/index.html">全部15个原始运动候选（含手/碎片）</a> · <a href="../trellis_appearance_v1/index.html">4个外观匹配候选</a> · <a href="../trellis_ablation_v1/index.html">作者实体示例、双图与背景对照</a> · <a href="../trellis_demo_defaults_v1/index.html">作者网页默认参数对照</a></p><p>TripoSG因第三方地域许可兼容性未确认而停用，未生成任何TripoSG网格。没有用“顶层MIT”概括所有依赖许可。</p></section>
<section><h2>4. 同一个自动抠图：原模型TripoSR对照</h2><video controls src="../triposr_automatic_control_v1/mesh_turntable.mp4"></video><p>{control_metrics['vertices']}顶点、{control_metrics['faces']}面、{control_metrics['boundary_edges']}条边界边，封闭={control_metrics['watertight']}。这次输入来自自动候选，不复用旧文字检测掩码。模型自身预处理不同，保持各自作者方法；不是三维准确率评测，也不因它比薄片更像物体就批准接触。</p><p><a href="../triposr_automatic_control_v1/predicted_mesh.glb">原始GLB</a> · <a href="../triposr_automatic_control_v1/report.json">来源与版本</a></p></section>
<section><h2>5. 验收边界与下一步</h2><p>新增成果是“无类别选物与跟踪起点 → 模型网格输出”的真实数据链，不是最终机器人baseline。尚缺可信三维表面、物体6D运动、米制尺度、手物共同坐标与接触。保持这些门槛，避免错误几何进一步污染夹爪目标和人手奖励。</p><p>下一步优先用更清晰、尺寸更大的RGB物体观察检验已固定的形状模型，并用视频轮廓约束检查，而不是继续扩大手模型或拿旧圆柱成功代替新形状。后续人手奖励仍针对预测手物关系和动作阶段，不直接拟合人类五指。</p><p><a href="summary.json">完整统计和真实完成状态</a></p></section></html>'''
    page=page.replace('<section><h2>5. 验收边界与下一步</h2>', '<section><h2>5. 已实际导入Isaac：仅显示验证</h2><video controls src="../isaac_automatic_mesh_preview_v1/inspection.mp4"></video><p>蓝色TRELLIS、橙色TripoSR，来自完全相同的自动抠图。原始顶点经过独立显示归一化写入USD，回读误差小于1e-6；没有碰撞、刚体或机器人命令，不是物理抓取。显示尺寸不是恢复的米制尺寸。</p><p><a href="../isaac_automatic_mesh_preview_v1/inspection_only.usda">显示用USD</a> · <a href="../isaac_automatic_mesh_preview_v1/report.json">导入核验</a></p></section><section><h2>6. 验收边界与下一步</h2>')
    implementation_paths=[Path('tools/TRELLIS/trellis/pipelines/__init__.py'),Path('tools/TRELLIS/trellis/pipelines/trellis_image_to_3d.py'),Path('tools/TRELLIS/trellis/representations/mesh/flexicubes/flexicubes.py'),Path('tools/TRELLIS/trellis/__init__.py')]
    provenance=dict(implementation_sha256={str(p):sha(p) for p in implementation_paths},
        software_versions=json.loads(subprocess.check_output(['tools/object_mesh_env/bin/python','-c','import importlib.metadata as m,json;print(json.dumps({p:m.version(p) for p in ["torch","torchvision","transformers","diffusers","numpy","spconv-cu120","xformers","trimesh"]}))'],text=True)))
    (OUT/'implementation.json').write_text(json.dumps(provenance,indent=2))
    (OUT/'index.html').write_text(page)
    missing=[]
    for link in re.findall(r'(?:src|href)="([^"]+)"',page):
        if not (OUT/link).exists():missing.append(link)
    assert not missing,missing
    (OUT/'verification.json').write_text(json.dumps(dict(link_check=True,missing_links=missing,decoded_videos=len(decoded),decoded_frames=sum(decoded.values()),adapter_sha256=sha(Path(__file__))),indent=2))
    print(json.dumps(dict(project_meshes=len(project)+1,approved=0,decoded_videos=len(decoded),output=str(OUT)),ensure_ascii=False))

if __name__=='__main__':main()
