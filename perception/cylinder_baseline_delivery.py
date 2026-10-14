"""Verify and explain the first simplified cylinder pick-place execution."""
import json
from pathlib import Path
from html.parser import HTMLParser
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.rgb_grasp_case import validate_case
from perception.cup_body_proxy import FONT

BASE=Path('artifacts/rgb_only/contact_cylinder_v1');OUT=BASE/'isaac_baseline_v2'
def main():
    case=validate_case(BASE/'baseline_case_v1/case.json');report=json.loads((OUT/'report.json').read_text())
    explanations={
        'settle':('物体落稳','假设高10厘米、质量0.1千克的RGB拟合圆柱，在重力和碰撞下落稳；不是数据集CAD。'),
        'approach_above':('到达上方','方向线索来自预测手，接近方式为预设从上向下；实际开口先检查能否容纳物体。'),
        'descend':('下降接近','下降至任务级夹持区域，物体仍在桌面。控制跟踪误差不因画面相似而消失。'),
        'close':('闭合','命令开口为零不等于实际零开口。参考间距约41.7mm小于物体直径57.9mm，需进一步检查参考点/偏心/碰撞，未解释为准确接触。'),
        'lift':('抬升','物体实际离桌，没有附着、强制位置跟随；单独抬升不是完整成功。'),
        'hold':('保持','物体未掉落，但机器人仍有收敛运动。物体相对夹爪的小位移不是全系统绝对静止或感知精度。'),
        'transport':('横移搬运','虚拟桌面目标横移10厘米，为人工任务设定，不是恢复的人类世界轨迹。'),
        'lower_place':('下降放置','接近桌面后再松开，阶段末底部约4.9mm。'),
        'release':('松开','夹爪实际打开，物体回到桌面。'),
        'after_release':('放置后观察','再观察两秒，物体在桌面，最终距目标约2.54mm。尚未做夹爪撤离或扰动测试。')}
    verified=[];physics=[];cards=[]
    for name in report['phases']:
        with imageio.get_reader(OUT/f'{name}.mp4') as video:count=sum(1 for _ in video)
        sampled=json.loads((OUT/f'{name}.json').read_text());fine=json.loads((OUT/f'{name}_physics.json').read_text())
        assert count==len(sampled) and fine;physics.extend(fine);verified.append(dict(phase=name,video_frames=count,physics_steps=len(fine)))
        title,note=explanations[name]
        cards.append(f'<section><h2>{title}</h2><p>{note}</p><img src="{name}.png"><video controls preload="none" src="{name}.mp4"></video></section>')
    with imageio.get_reader(OUT/'continuous.mp4') as video:total=sum(1 for _ in video)
    assert total==sum(r['video_frames'] for r in verified)==480
    assert len(physics)==report['physics_steps']==4800
    held=[r for r in physics if r['phase']=='hold'];relative=np.array([r['object_in_hand_m'] for r in held]);drift=float(np.linalg.norm(relative-relative[0],axis=1).max())
    assert abs(drift-report['hold_relative_drift_m'])<1e-10
    settled=next(r for r in physics if r['phase']=='settle');settled=json.loads((OUT/'settle_physics.json').read_text())[-1]
    expected=np.array(settled['object_pose_world'][:2])+[0,.10];final=physics[-1]
    error=float(np.linalg.norm(np.array(final['object_pose_world'][:2])-expected))
    assert abs(error-report['placement']['final_xy_error_m'])<1e-9
    audit=dict(verified_videos=verified,full_video_frames=total,physics_steps=len(physics),case_validation=True,
               placement_error_recomputed_m=error,hold_drift_recomputed_m=drift,single_trial_only=True,
               true_contacts_verified=False,privileged_simulator_placement=True,withdrawal_not_tested=True,
               collision_reference_gap_anomaly_unresolved=True)
    (OUT/'delivery.json').write_text(json.dumps(audit,indent=2))
    board=Image.new('RGB',(1440,940),'#142331');d=ImageDraw.Draw(board);font=ImageFont.truetype(FONT,25)
    for i,name in enumerate(['settle','lift','transport','after_release']):
        im=Image.open(OUT/f'{name}.png');tile=ImageOps.contain(im,(700,415));x=i%2*720;y=i//2*460
        board.paste(tile,(x,y+40));d.text((x+10,y+5),explanations[name][0],font=font,fill='white')
    board.save(OUT/'summary.jpg',quality=93)
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>第一版简化RGB到Isaac抓放</title>
<style>body{max-width:1200px;margin:30px auto;padding:0 20px;font:19px/1.7 sans-serif;background:#142331;color:white}img,video{max-width:100%}a{color:#80dfff}section{margin:40px 0}.warn{background:#593d25;padding:18px}</style>
<h1>第一版简化 baseline：已跑完一次物理抓起、搬运、放置</h1>
<p>目标不是继续找模型，而是贯通RGB示范与机器人执行。HOT3D已有RGB预览提供人类右手抓黄盖罐的动作。HaWoR把RGB裁剪变成预测手表面；视频分割给预测物体区域；圆柱比例来自第0帧轮廓，圆形截面由人为假设。第75帧预测手方向和拟合物体姿态产生任务级夹持点，再交给Robotiq夹爪。</p>
<div class="warn">这是带人工任务提示、简化形状、假设尺寸和仿真位置反馈的单案例原型。没有验证真实接触、完整真实6D轨迹、自动米制尺度或鲁棒成功率。不使用数据集姿态/CAD真值，不宣称严格未见过预训练数据。</div>
<h2>从RGB到夹爪目标</h2><img src="../baseline_case_v1/mapping.jpg"><p>绿色点不是人手真实接触点。预测拇指—食指方向投影到物体横截面，中段高度和顶部接近采用机器人任务规则；物体深度锚定预测手，仍有歧义。第75帧可见区域取凸包拟合，可能受遮挡影响。</p>
<h2>完整录像：24秒，480帧</h2><video controls src="continuous.mp4"></video><img src="summary.jpg">
'''+f'<p>保持阶段最低离桌 {report["hold_min_bottom_m"]*1000:.2f}mm；物体相对夹爪最大位移 {drift*1000:.3f}mm；最终位置误差 {error*1000:.2f}mm（仿真目标，不是RGB精度）。六项预设检查通过。逐物理步200Hz记录，视频20Hz。</p>'+''.join(cards)+'''
<h2>指标该怎样理解</h2><p>旧字段release_drop_m约115mm表示保持末到最终落桌的总高度下降，包含主动下降放置，不是松开瞬间自由落体距离。小相对位移不说明机器人静止。没有撤离夹爪测试、接触力/穿透完整核验或重复扰动测试；闭合参考间距异常仍保留。</p>
<p>形状、质量、摩擦和虚拟放置位置都是实验设定。控制器使用落稳后的仿真物体位置安排目标，这是特权反馈，不是RGB恢复的世界位姿。</p>
<p><a href="report.json">原始运行报告</a> · <a href="delivery.json">交付核验</a> · <a href="../baseline_case_v1/case.json">输入与任务假设</a></p></html>'''
    (OUT/'explained.html').write_text(page)
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ['src','href']:assert (OUT/v).exists(),v
    Links().feed(page);print(json.dumps(audit),flush=True)

if __name__=='__main__':main()
