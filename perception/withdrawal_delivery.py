"""Verify saved physical evidence without rerunning or changing the experiment."""
import json
from pathlib import Path
from html.parser import HTMLParser
import numpy as np, trimesh, imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.withdrawal_metrics import evaluate_withdrawal
from perception.rgb_grasp_case import validate_case
from perception.cup_body_proxy import FONT
BASE=Path('artifacts/rgb_only/contact_cylinder_v1');OUT=BASE/'isaac_withdraw_v1';OLD=BASE/'isaac_baseline_v2'
def read(p):return json.loads(p.read_text())
def main():
    case=validate_case(BASE/'baseline_case_v1/case.json');report=read(OUT/'report.json');old=read(OLD/'report.json')
    assert report['case_sha256']==old['case_sha256']
    a=read(OUT/'protocol.json');b=read(OLD/'protocol.json')
    for k in ['physics_dt','gripper_drive_stiffness','gripper_drive_damping','object_collision']:assert a[k]==b[k]
    counts=[];diffs=[]
    for phase in report['phases']:
        with imageio.get_reader(OUT/f'{phase}.mp4') as video:n=sum(1 for _ in video)
        fine=read(OUT/f'{phase}_physics.json');assert len(read(OUT/f'{phase}.json'))==n
        counts.append(dict(phase=phase,frames=n,physics_steps=len(fine)))
        if phase in old['phases']:
            previous=read(OLD/f'{phase}_physics.json');assert len(fine)==len(previous)
            difference=max(float(np.linalg.norm(np.array(x['object_pose_world'][:3])-y['object_pose_world'][:3])) for x,y in zip(fine,previous))
            diffs.append(dict(phase=phase,max_object_position_difference_m=difference))
    with imageio.get_reader(OUT/'continuous.mp4') as video:total=sum(1 for _ in video)
    assert total==sum(x['frames'] for x in counts)==580
    assert sum(x['physics_steps'] for x in counts)==report['physics_steps']==5800
    reference=read(OUT/'after_release_physics.json')[-1]
    rows=read(OUT/'withdraw_physics.json')+read(OUT/'observe_clear_physics.json')
    mesh=trimesh.load(case['geometry']['path'],process=False);mesh.vertices*=case['simulation']['assumed_object_height_m']
    measured=evaluate_withdrawal(reference,rows,mesh.vertices);assert measured==report['withdrawal']
    settled=read(OUT/'settle_physics.json')[-1];goal=np.array(settled['object_pose_world'][:2])+[0,.10]
    error=float(np.linalg.norm(np.array(rows[-1]['object_pose_world'][:2])-goal))
    audit=dict(videos=counts,full_video_frames=total,physics_steps=5800,original_phase_comparison=diffs,
               final_after_withdrawal_xy_error_m=error,recomputed_withdrawal=measured,case_and_physics_unchanged=True,
               single_scenario_not_robustness=True,full_collision_validation=False)
    board=Image.new('RGB',(1500,570),'#142331');d=ImageDraw.Draw(board);font=ImageFont.truetype(FONT,22)
    for i,(phase,label) in enumerate([('after_release','松开后：夹爪仍在旁边'),('withdraw','打开夹爪并撤离'),('observe_clear','再观察两秒：物体留在桌面')]):
        tile=ImageOps.contain(Image.open(OUT/f'{phase}.png'),(490,430));board.paste(tile,(i*500+5,60));d.text((i*500+8,15),label,font=font,fill='white')
    d.text((15,490),f'全过程最大移动 {measured["max_center_motion_m"]*1000:.3f}mm；轴向变化 {measured["max_axis_change_deg"]:.3f}°',font=font,fill='#ffe099')
    d.text((15,530),'真实仿真结果；不是RGB毫米精度，不证明闭合接触与碰撞已全部正确',font=font,fill='#ffe099')
    board.save(OUT/'withdrawal_summary.jpg',quality=94)
    with imageio.get_writer(OUT/'withdrawal_only.mp4',fps=20,codec='libx264',macro_block_size=1) as writer:
        for phase in ['after_release','withdraw','observe_clear']:
            with imageio.get_reader(OUT/f'{phase}.mp4') as video:
                for frame in video:writer.append_data(frame)
    with imageio.get_reader(OUT/'withdrawal_only.mp4') as video:assert sum(1 for _ in video)==140
    audit['short_video_frames']=140;(OUT/'delivery.json').write_text(json.dumps(audit,indent=2))
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Baseline撤离验收</title><style>body{max-width:1200px;margin:30px auto;padding:0 20px;background:#142331;color:white;font:20px/1.7 sans-serif}img,video{max-width:100%}a{color:#8adeff}</style>
<h1>放下之后，机器人能否离开？</h1><p>原baseline终点夹爪仍在物体旁。本次不换模型、数据、形状或抓取参数，重跑原十阶段，只追加打开夹爪上撤15厘米与两秒观察。没有直接把物体摆到成功状态。</p>
<p>数据仍为HOT3D RGB示范；HaWoR提供预测手，SAM2提供预测物体区域，圆柱比例从图像拟合。圆形截面与实体封闭、人为指定任务、高10厘米及质量/摩擦都是假设。控制使用仿真落稳位置反馈；不是恢复真实米制世界姿态或人手接触。</p>
<h2>关键七秒：松开 → 撤离 → 观察</h2><img src="withdrawal_summary.jpg"><video controls src="withdrawal_only.mp4"></video>'''
    page+=f'<p>1000个物理步：最大移动{measured["max_center_motion_m"]*1000:.3f}mm，轴向变化{measured["max_axis_change_deg"]:.3f}°；最终夹指参考点高于物体顶面{measured["final_pad_reference_clearance_m"]*1000:.1f}mm。撤离后距仿真目标{error*1000:.3f}mm，不是RGB感知精度。</p>'
    page+='''<p>四项预设撤离检查通过：移动小于5mm、轴向变化小于5°、底部距桌面小于5mm、参考点离开顶面30mm以上。结果不是完全零移动；这是同案例复核，不是多场景成功率。</p>
<h2>完整29秒</h2><video controls src="continuous.mp4"></video><p>12阶段、5800物理步、580视频帧完整核验。原六项抓放检查与新增四项均通过。闭合参考间距41.7mm小于直径57.9mm的异常仍未解决；最终参考点分离不替代全表面穿透和接触力检查。尚未进入residual学习。</p>
<p><a href="delivery.json">核验与原阶段逐步比较</a> · <a href="withdrawal.json">撤离指标</a> · <a href="../isaac_baseline_v2/explained.html">原baseline逐阶段教学</a></p></html>'''
    (OUT/'explained.html').write_text(page)
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ['src','href']:assert (OUT/v).exists(),v
    Links().feed(page)
    print(json.dumps(dict(final_xy_error_mm=error*1000,max_original_position_difference_m=max(x['max_object_position_difference_m'] for x in diffs),withdrawal=measured,video_frames=total)),flush=True)
if __name__=='__main__':main()
