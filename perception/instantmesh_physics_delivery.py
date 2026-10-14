"""Recompute and publish new generated-mesh physics evidence, without rerunning."""
from pathlib import Path
from html.parser import HTMLParser
import json,hashlib,subprocess
from collections import deque
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont,ImageOps
BASE=Path('artifacts/rgb_only/contact_cylinder_v1')
OUT=BASE/'generated_mesh_baseline_v1'
PHYSICS=BASE/'isaac_instantmesh_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    OUT.mkdir(exist_ok=True)
    report=read(PHYSICS/'report.json');protocol=read(PHYSICS/'protocol.json');case=read(BASE/'instantmesh_grasp_case_v2/case.json')
    assert report['case_sha256']==sha(BASE/'instantmesh_grasp_case_v2/case.json')==protocol['case_sha256']
    assert case['geometry']['model_generated'] and report['gt_dataset_inputs_used'] is False
    assert report['object_forced_follow'] is False and report['attachment_used'] is False
    counts={};records=[]
    for phase in report['phases']:
        with imageio.get_reader(PHYSICS/(phase+'.mp4')) as reader:n=sum(1 for _ in reader)
        rows=read(PHYSICS/(phase+'_physics.json'));counts[phase]=dict(frames=n,physics_steps=len(rows));records.extend(rows)
        assert len(read(PHYSICS/(phase+'.json')))==n
    with imageio.get_reader(PHYSICS/'continuous.mp4') as reader:n=sum(1 for _ in reader)
    assert n==sum(x['frames'] for x in counts.values())==580
    assert len(records)==report['physics_steps']==5800
    hold=[r for r in records if r['phase']=='hold'];rel=np.array([r['object_in_hand_m'] for r in hold])
    drift=float(np.linalg.norm(rel-rel[0],axis=1).max());bottom=min(r['object_bottom_m'] for r in hold)
    assert abs(drift-report['hold_relative_drift_m'])<1e-10 and abs(bottom-report['hold_min_bottom_m'])<1e-10
    settled=[r for r in records if r['phase']=='settle'][-1];goal=np.array(settled['object_pose_world'][:2])+[0,.10]
    final_error=float(np.linalg.norm(np.array(records[-1]['object_pose_world'][:2])-goal))
    mesh_counts={}
    for dirname in ['instantmesh_automatic_v1','instantmesh_refined_v1','instantmesh_direct_v2']:
        for path in sorted((BASE/dirname).glob('*/turntable.mp4')):
            with imageio.get_reader(path) as reader:frames=sum(1 for _ in reader)
            assert frames==36;mesh_counts[str(path.relative_to(BASE))]=frames
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
    stages=[('settle','模型网格进入物理场景'),('close','夹爪闭合'),('lift','抬升'),('transport','搬运'),('after_release','放置并松开'),('observe_clear','机器人撤离后观察')]
    board=Image.new('RGB',(1800,1080),'#142331');d=ImageDraw.Draw(board)
    for i,(phase,label) in enumerate(stages):
        x=i%3*600;y=i//3*520;pic=ImageOps.contain(Image.open(PHYSICS/(phase+'.png')),(590,460))
        board.paste(pic,(x+5,y+45));d.text((x+10,y+8),label,font=font,fill='white')
    d.text((15,1042),'真实模型几何与物理仿真；单案例工程验证，非完整未知物体 RGB 示范复现',font=font,fill='#ffd18a')
    board.save(OUT/'physics_stages.jpg',quality=94)
    with imageio.get_writer(OUT/'brief.mp4',fps=20,codec='libx264',macro_block_size=1) as writer:
        for phase,_ in stages:
            with imageio.get_reader(PHYSICS/(phase+'.mp4')) as reader:frames=deque((frame for frame in reader),maxlen=20)
            for frame in frames:writer.append_data(frame)
    with imageio.get_reader(OUT/'brief.mp4') as reader:assert sum(1 for _ in reader)==120
    summary=dict(single_trial_pass=report['single_trial_pass'],checks=report['checks'],physics_steps=len(records),continuous_frames=n,hold_min_bottom_mm=bottom*1000,hold_max_relative_drift_mm=drift*1000,final_after_withdrawal_xy_error_mm=final_error*1000,object_model='InstantMesh instant-mesh-large',hand_model='HaWoR author crop, prior fixed development frame75 right hand',model_mesh_variants=12,distinct_objects_validated_for_final_goal=0,engineering_object_cases=1,gt_used=False,manual_geometry_template=False,assumed_scale=True,privileged_simulator_placement=True,scripted_transport=True,true_contact_verified=False,rl_training=False,final_goal_complete=False)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'verification.json').write_text(json.dumps(dict(physics_phases=counts,continuous_frames=n,mesh_videos=mesh_counts,brief_frames=120,checks_recomputed=['hold_relative_drift','hold_min_bottom','post_withdrawal_xy_error'],case_sha256=report['case_sha256']),indent=2))
    implementation={}
    for name in ['InstantMesh','Pixal3D','TRELLIS.2']:
        implementation[name]=subprocess.check_output(['git','-C','tools/'+name,'rev-parse','HEAD'],text=True).strip()
    for path in [Path('perception/instantmesh_run.py'),Path('tools/InstantMesh/src/models/lrm_mesh.py'),Path('tools/InstantMesh/src/models/renderer/synthesizer_mesh.py'),Path('perception/isaac_rgb_grasp.py')]:implementation[str(path)]=sha(path)
    implementation['weight_revisions']=read(Path('tools/rgb_models/InstantMesh/revisions.json'))
    (OUT/'implementation.json').write_text(json.dumps(implementation,indent=2))
    checks='、'.join(k for k,v in report['checks'].items() if v)
    page='<!doctype html><meta charset="utf-8"><title>模型网格 → Franka + Robotiq</title><style>body{max-width:1200px;margin:30px auto;padding:0 20px;background:#142331;color:white;font:19px/1.7 sans-serif}img,video{max-width:100%}a{color:#99dcff}section{padding:20px;background:#203345;margin:20px 0}</style>'
    page+='<h1>模型生成物体网格，进入真实物理抓放测试</h1><p>主线进展：RGB自动候选 → 局部预测分割 → 6个生成视角 → InstantMesh三维网格 → HaWoR手部方向 → 夹爪任务级目标 → Isaac实际物理执行。没有数据集CAD、物体姿态真值或人工圆柱模板。</p>'
    page+=f'<p>本次单案例预设检查全部通过：{report["single_trial_pass"]}。不能解读为多物体成功率或完整最终目标达成。</p><video controls src="../isaac_instantmesh_v1/continuous.mp4"></video><p>完整29秒、580帧、5800物理步；不是剪辑伪造的物体运动。</p><img src="physics_stages.jpg">'
    page+=f'<section><h2>可复算结果</h2><p>保持阶段物体底部最低 {bottom*1000:.2f} mm；相对夹爪最大移动 {drift*1000:.3f} mm；撤离后距虚拟放置目标 {final_error*1000:.2f} mm。这些都是仿真内部指标，不是RGB毫米精度。</p><p>通过项：{checks}</p><p><a href="summary.json">结果摘要</a> · <a href="verification.json">视频与物理记录核验</a> · <a href="../isaac_instantmesh_v1/report.json">原始物理报告</a></p></section>'
    page+='<section><h2>形状从哪里来</h2><img src="../automatic_refined_inputs_v1/inputs.jpg"><p>自动分割框在原RGB局部重新分割，四个候选全部保留，没有人工选罐身或改成圆柱。</p><video controls src="../instantmesh_direct_v2/000000_candidate_049/turntable.mp4"></video><p>自动排名第一的模型网格：54050顶点、108048面；保留最大连通主体，保留约99.885%的表面积，无补洞、无网格平滑，最终使用未简化主体。归一化不是米制恢复。</p><img src="../instantmesh_direct_v2/projection_normalized.jpg"><p>三帧实际三角面投影重合率0.869、0.863、0.907，是对预测区域的拟合；非三维真值准确率。四个候选和三组设置共12份网格，不是12种物体。</p><p><a href="../instantmesh_direct_v2/index.html">模型输出详情</a> · <a href="../instantmesh_grasp_case_v2/predicted_body_normalized.ply">仿真使用的模型主体</a></p></section>'
    page+='<section><h2>手如何影响夹爪</h2><img src="../instantmesh_grasp_case_v2/mapping.jpg"><p>沿用此前固定第75帧右手主模型预测；拇指到食指的方向用于夹持朝向，目标点取模型网格截面。绿色是适配后的机器人目标，不是真实人手接触标签。没有RL训练。</p></section>'
    page+='<section><h2>距最终要求还有哪些差别</h2><p>本次仍假设物体高8厘米、质量0.1kg和摩擦，使用仿真落稳位置反馈；搬运路径为虚拟任务规则，碰撞体采用预测网格的凸包。尚未从示范恢复可信世界坐标6D运动、真实接触、机器人注册和物理尺度，未验证训练未见物体。案例文件中遗留“decimation”文字及原物理报告通用“body-proxy”描述不代表实际用了圆柱或简化网格：本次保留未简化模型主体，文件与哈希可核验。</p><p>下一主线是去掉虚拟位姿与固定搬运路径，以RGB预测的手物关系和相对运动产生目标，再考虑人手奖励的残差RL。</p></section>'
    page+='<p><a href="brief.mp4">六秒阶段摘要</a> · <a href="implementation.json">代码与权重版本</a></p>'
    (OUT/'index.html').write_text(page)
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ['href','src']:assert (OUT/v).exists(),v
    Links().feed(page)
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
