"""Publish audited RGB-derived grasp evidence with failures and explicit scope."""
import argparse
import json
import shutil
from html.parser import HTMLParser
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont

from perception.rgb_grasp_case import validate_case
from perception.pinch_diagnostics import ROOT, digest

BASE=ROOT/'artifacts/rgb_only/hand_bench/single_gripper_v1'
PHASES={'settle':'落稳','approach_above':'到达上方','descend':'下降接近',
        'close':'闭合','lift':'抬升','hold':'保持','release':'张开','after_release':'松开之后'}


def sampling_review(folder,font):
    fine=json.loads((folder/'hold_physics.json').read_text())
    coarse=json.loads((folder/'hold.json').read_text())
    a=np.array([r['object_in_hand_m'] for r in fine]);b=np.array([r['object_in_hand_m'] for r in coarse])
    stride=len(fine)//len(coarse);assert np.allclose(a[::stride],b)
    t=np.array([r['time_s'] for r in fine]);u=np.array([r['time_s'] for r in coarse])
    d=np.linalg.norm(a-a[0],axis=1)*1000;e=np.linalg.norm(b-a[0],axis=1)*1000
    fig,ax=plt.subplots(2,1,figsize=(11,7),layout='constrained')
    ax[0].plot(t,d,label='全部物理步');ax[0].plot(u,e,'o',ms=3,label='录像对应采样');ax[0].legend(prop=font)
    ax[0].set_ylabel('物体相对夹爪位移 / 毫米',fontproperties=font)
    q=t<t[0]+.2;r=u<t[0]+.2;ax[1].plot(t[q],d[q],'.-');ax[1].plot(u[r],e[r],'o',ms=8)
    ax[1].set_ylabel('开头0.2秒放大 / 毫米',fontproperties=font);ax[1].set_xlabel('仿真时间 / 秒',fontproperties=font)
    for axis in ax:axis.grid(alpha=.2)
    fig.suptitle(f'同一次保持：稀疏采样最大{e.max():.3f}毫米；全部计算步最大{d.max():.3f}毫米',fontproperties=font)
    fig.savefig(folder/'hold_sampling.png',dpi=130);plt.close(fig)
    (folder/'sampling_review.json').write_text(json.dumps({'fine_sample_count':len(fine),
        'video_sample_count':len(coarse),'fine_max_relative_drift_mm':float(d.max()),
        'video_sampled_max_relative_drift_mm':float(e.max()),'same_simulator_states':True,
        'real_rgb_accuracy_metric':False,'does_not_resolve_joint_velocity_position_consistency':True},indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--trial',default='isaac_rgb_v3');args=parser.parse_args()
    folder=BASE/args.trial
    case=validate_case(BASE/'grasp_case_v1/case.json')
    report=json.loads((folder/'report.json').read_text())
    protocol=json.loads((folder/'protocol.json').read_text())
    pose=json.loads((BASE/'pose_sequence_v1/report.json').read_text())
    assert report['gt_dataset_inputs_used'] is False
    assert report['case_sha256']==digest(BASE/'grasp_case_v1/case.json')
    assert report['phases']==list(PHASES)
    assert not report['attachment_used'] and not report['object_forced_follow']
    sample_hz=report.get('metric_sample_hz',20)
    metric_trace=[]
    for phase in PHASES:
        source=folder/(phase+'_physics.json') if sample_hz>20 else folder/(phase+'.json')
        metric_trace.extend(json.loads(source.read_text()))
    if sample_hz>20:
        elapsed=np.array([r['simulator_time_s'] for r in metric_trace])
        assert np.allclose(np.diff(elapsed),1/sample_hz,atol=1e-7)
    videos={}
    for phase in PHASES:
        with Image.open(folder/(phase+'.png')) as im:im.load()
        records=json.loads((folder/(phase+'.json')).read_text())
        videos[str((folder/(phase+'.mp4')).relative_to(BASE))]=len(records)
    videos[str((folder/'continuous.mp4').relative_to(BASE))]=len(report['trace'])
    videos['pose_sequence_v1/pose_video_slow.mp4']=50
    videos['body_proxy_v1/body_proxy_turntable.mp4']=36
    for relative,expected in videos.items():
        with imageio.get_reader(BASE/relative) as video:
            count=0
            for frame in video:
                assert frame.ndim==3 and frame.shape[2]==3
                count+=1
        assert count==expected,(relative,count,expected)
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if sample_hz>20:sampling_review(folder,font)
    fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True,layout='constrained')
    trace=metric_trace;t=np.array([r['time_s'] for r in trace])
    axes[0].plot(t,[r['object_bottom_m']*1000 for r in trace],color='#118ab2')
    axes[0].axhline(case['predeclared_acceptance']['hold_min_object_bottom_m']*1000,color='gray',ls='--')
    axes[0].set_ylabel('物体底部离桌面 / 毫米',fontproperties=font)
    axes[1].plot(t,[r['measured_pad_gap_m']*1000 for r in trace],label='实际夹指间距')
    axes[1].plot(t,[r['command_width_m']*1000 for r in trace],ls='--',label='命令值（不是实际开口）')
    axes[1].axhline(case['grasp']['body_width_at_grasp_m']*1000,color='gray',ls=':')
    axes[1].set_ylabel('夹指间距 / 毫米',fontproperties=font);axes[1].legend(prop=font)
    held=[r for r in trace if r['phase']=='hold'];reference=np.array(held[0]['object_in_hand_m'])
    axes[2].plot([r['time_s'] for r in held],[np.linalg.norm(np.array(r['object_in_hand_m'])-reference)*1000 for r in held])
    axes[2].axhline(case['predeclared_acceptance']['hold_max_relative_drift_m']*1000,color='gray',ls='--')
    axes[2].set_ylabel('保持期间相对位移 / 毫米',fontproperties=font);axes[2].set_xlabel(f'仿真时间 / 秒；状态每秒采样{sample_hz:g}次，录像20帧/秒',fontproperties=font)
    for i,(phase,label) in enumerate(PHASES.items()):
        x=[r['time_s'] for r in trace if r['phase']==phase]
        for ax in axes:
            ax.axvspan(x[0],x[-1]+.05,color='#c0cedb',alpha=.13 if i%2==0 else .3)
            ax.grid(alpha=.2)
        axes[0].text((x[0]+x[-1])/2,1.01,label,ha='center',transform=axes[0].get_xaxis_transform(),fontproperties=font)
    fig.suptitle('真实物理试验记录：只适用于设定尺度的杯身近似；不是RGB三维精度',fontproperties=font)
    fig.savefig(folder/'metrics.png',dpi=145);plt.close(fig)
    board=Image.new('RGB',(1440,1700),'#14202e')
    for i,phase in enumerate(PHASES):
        with Image.open(folder/(phase+'.png')) as im:
            board.paste(ImageOps.contain(im,(720,425)),((i%2)*720,(i//2)*425))
    board.save(folder/'stages.png')
    pair=Image.new('RGB',(1000,820),'#14202e');draw=ImageDraw.Draw(pair)
    label_font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',23)
    small_font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',19)
    for i,(phase,label) in enumerate([('hold','保持：物体已离桌面'),('after_release','释放后：物体已落回桌面')]):
        draw.text((15+i*500,12),label,font=label_font,fill='white')
        with Image.open(folder/(phase+'.png')) as im:pair.paste(im.crop((965,110,1440,780)),(15+i*500,57))
    draw.text((15,754),'真实Isaac录像局部；RGB拟合杯身近似，非完整杯子。',font=small_font,fill='#ffc16b')
    draw.text((15,784),'物体高10厘米、质量0.1公斤为仿真设定；未恢复真实尺寸。',font=small_font,fill='#ffc16b')
    pair.save(folder/'result_pair.png')
    target=json.loads((folder/'target.json').read_text())
    descend=json.loads((folder/'descend.json').read_text())[-1]
    error=np.array(descend['pad_center_world'])-target['target_world']
    old=json.loads((BASE/'isaac_rgb_v1/approach_above.json').read_text())[-1]
    new=json.loads((folder/'approach_above.json').read_text())[-1]
    result={'trial':args.trial,'single_trial_pass':report['single_trial_pass'],
        'mature_baseline':False,'residual_started':False,'dataset_gt_used':False,
        'rgb_inference_network_training':False,'target_geometry_optimization':True,
        'scope':report['scope'],'simulator_object_pose_used_for_goal_placement':True,
        'real_scale_verified':False,'full_6d_pose_observable':False,'true_human_contact_verified':False,
        'descending_pad_position_error_xyz_m':error.tolist(),
        'above_open_gap_before_m':old['measured_pad_gap_m'],'above_open_gap_after_m':new['measured_pad_gap_m'],
        'hold_min_bottom_m':report['hold_min_bottom_m'],'hold_relative_drift_m':report['hold_relative_drift_m'],
        'after_release_bottom_m':report['after_release_bottom_m'],'release_drop_m':report['release_drop_m'],
        'after_release_gap_m':report['after_release_gap_m'],'checks':report['checks'],
        'metric_sample_hz':sample_hz,'physics_step_s':protocol['physics_dt'],
        'substep_motion_not_observed':True,'joint_velocity_position_consistency_not_resolved':True,
        'videos_fully_decoded':videos}
    if not (BASE/'physics_delivery.json').exists():
        for old_name,new_name in [('index.html','initial_geometry_index.html'),('baseline_status.json','initial_geometry_status.json')]:
            if (BASE/old_name).is_file() and not (BASE/new_name).exists():shutil.copyfile(BASE/old_name,BASE/new_name)
    (BASE/'physics_delivery.json').write_text(json.dumps(result,indent=2))
    (BASE/'baseline_status.json').write_text(json.dumps(result,indent=2))
    outcome='通过本轮预设的单次检查' if report['single_trial_pass'] else '未通过本轮全部检查'
    html=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>从 RGB 预测到首次物理抓取</title>
<style>body{{font:19px sans-serif;background:#14202e;color:#edf3f8;max-width:1440px;margin:30px auto;line-height:1.7}}a{{color:#7ce5ff}}img,video{{max-width:100%}}.note{{padding:18px;background:#293746}}table{{border-collapse:collapse}}td,th{{padding:10px;border:1px solid #647383}}</style>
<h1>RGB 示范 → 近似杯身与人手线索 → 夹爪 → Isaac 物理试验</h1>
<p class="note">实际结果：{outcome}。这是一例有明确假设的工程原型，尚不是成熟的完整 RGB 抓取方案。仿真使用假定10厘米高度、0.1公斤质量及摩擦参数，并读取仿真物体落稳位置来放置抓取目标；没有从原视频恢复真实尺寸和机器人世界坐标。</p>
<p><a href="{args.trial}/continuous.mp4">完整18秒真实仿真录像</a> · <a href="physics_delivery.json">检查结果与边界</a> · <a href="../../../../docs/rgb_body_grasp_lesson_2026-09-21.md">中文逐步教学</a></p>
<h2>1. 原始输入与最初失败</h2>
<p>使用 HOT3D（第一视角手物操作视频数据来源）clip-001949 的前50帧左手取杯组件；不是完整抓放示范。助手从原图选任务，文字提示 a white mug with a handle.；后面空杯帧80/100/120/140作为未来参考，属于离线处理。没有读取数据集正确答案。</p>
<video controls preload="metadata" src="left_cup_first50_rgb.mp4"></video>
<p>TripoSR（把单张物体图片转成三维形状的预训练模型）原结果偏扁。按作者方法修正前景缩放后，侧面仍偏薄、网格仍不封闭，不能冒充准确杯子。</p>
<p><a href="geometry_fix_v1/input_preprocessing.png">缩放修复</a> · <a href="geometry_fix_v1/frame080_official/mesh_turntable.mp4">修正后第80帧网格旋转</a> · <a href="geometry_fix_v1/frame100_official/mesh_turntable.mp4">第100帧仍有缺陷的网格</a></p>
<h2>2. 为物理检查建立明确的几何近似</h2>
<p>用照片中预测的物体区域拟合上下略粗细不同的圆柱状杯身；这是优化几何参数，不是训练网络。杯把、内部空腔和内容物均未恢复。重合率约0.856只衡量与模型预测区域的一致程度，不是与正确答案的准确率。</p>
<img src="body_proxy_v1/body_fit.png" alt="照片、预测区域和杯身几何假设">
<p><a href="body_proxy_v1/body_proxy_turntable.mp4">几何近似旋转视频</a> · <a href="body_proxy_v1/report.json">几何与尺度假设</a></p>
<h2>3. 让手和物体处于同一空间假设下</h2>
<p>50帧逐帧拟合位置与朝向，形状不随帧变形；圆形杯身绕自身轴转了多少不可辨认。相机采用手模型的假设，未验证镜头畸变；物体深度/相对尺度用第49帧预测左手作假设。50帧中36帧有唯一左手输出，空缺没有补造。</p>
<video controls preload="metadata" src="pose_sequence_v1/pose_video_slow.mp4"></video>
<h2>4. 人手线索怎样变成夹爪目标</h2>
<p>拇指、食指方向给出闭合方向线索；机器人采用从上往下抓杯身两侧的规则。黄色是人手附近表面点，绿色是适配后的机器人抓点；两者不同。指尖到近似表面的距离仍有误差及深度歧义，因此没有声称恢复真实接触。</p>
<img src="grasp_case_v1/mapping.png" alt="人手到杯身夹持目标的任务级适配">
<p><a href="grasp_case_v1/case.json">输入来源、几何适配、仿真假设及运行前固定的验收条件</a></p>
<h2>5. 保留首次失败：发送打开命令，夹爪却没有充分打开</h2>
<p>第一轮在上方实际间距只有{old['measured_pad_gap_m']*1000:.1f}毫米，未达到杯身宽度外加5毫米余量，程序停止下降。第二轮只调整驱动刚度17→80、阻尼0.02→1，开口变为{new['measured_pad_gap_m']*1000:.1f}毫米；未修改RGB输入或杯身几何。这是仿真控制参数试验，不是手模型精度提升。</p>
<p><a href="isaac_rgb_v1/approach_above.png">首次失败放大图</a> · <a href="isaac_rgb_v1/continuous.mp4">首次失败完整录像</a> · <a href="isaac_rgb_v1/failure.json">停止原因</a></p>
<h2>6. 逐阶段检查真实物理运动</h2>
<p>下降末端实际夹指中心相对目标偏差：水平{np.linalg.norm(error[:2])*1000:.1f}毫米，高度{error[2]*1000:.1f}毫米；没有隐藏为精确对齐。每阶段的截图与视频如下。</p>'''
    explanations={'settle':'先检验物体能否落到桌面，避免穿透。','approach_above':'保持打开，检查实际开口是否足够。',
      'descend':'观察夹指是否到达杯身两侧，以及是否把物体推走。','close':'实际开口减小只是闭合证据，还不是抓取成功。',
      'lift':'检查物体是否离开桌面，而不是仅机器人在移动。','hold':'检查物体是否持续离桌面、相对夹爪是否滑动。',
      'release':'检查实际夹指有没有重新张开，以及物体是否真正分离。','after_release':'检查物体是否落回桌面；仍悬空不算完整抓放通过。'}
    for phase,label in PHASES.items():
        html+=f'<h3>{label}</h3><p>{explanations[phase]}</p><img src="{args.trial}/{phase}.png" alt="{label}真实结果"><p><a href="{args.trial}/{phase}.mp4">本阶段连续视频</a></p>'
    html+=f'''<h2>7. 数值应当怎样理解</h2><img src="{args.trial}/metrics.png" alt="实测物体高度、开口和保持相对位移曲线">
<p>保持阶段物体底部最低{report['hold_min_bottom_m']*1000:.1f}毫米；记录中的最大相对位移{report['hold_relative_drift_m']*1000:.2f}毫米；松开后底部{report['after_release_bottom_m']*1000:.2f}毫米，实际开口{report['after_release_gap_m']*1000:.1f}毫米。这些来自仿真状态，不能当RGB恢复的真实物理数值。</p>
<p>这些状态曲线每秒采样{sample_hz:g}次，录像20帧/秒。加密测量的空载检查显示间距波动约0.043毫米，但关节速度与位置记录的一致性仍待核实。只有同一案例的开发与复核，不能报告泛化成功率。完整杯子形状、真实接触、独立尺度/相机验证、可靠轨迹跟随与条件扰动测试仍未完成；尚未加入 residual（在基础控制之上学习小幅修正）。</p>
<p><a href="isaac_drive_audit_v1/sampling_audit.png">为何录像采样会漏掉快速变化</a> · <a href="isaac_rgb_v2/continuous.mp4">首轮完整抓取录像，保留对照</a></p>
<p><a href="isaac_rgb_v3/hold_sampling.png">同一次保持：20次/秒与200次/秒的指标差别</a> · <a href="isaac_rgb_v3/sampling_review.json">采样核对数值</a></p>
<p><a href="{args.trial}/report.json">逐采样记录</a> · <a href="{args.trial}/protocol.json">仿真反馈范围与参数</a> · <a href="../../../../docs/rgb_to_isaac_baseline.md">整个项目的验收表</a></p></html>'''
    (BASE/'index.html').write_text(html)
    class CheckLinks(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ['src','href']:assert (BASE/v).is_file(),v
    CheckLinks().feed(html)
    print('DELIVERY_AUDIT_PASS',json.dumps(result),flush=True)


if __name__=='__main__':main()
