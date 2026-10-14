"""Evidence-backed development baseline dashboard, never promote legacy-only passes."""
import argparse,json,os,html,csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
from perception.dev_identity_pipeline import sha,dump,FONT
from perception.dev_success_round import ROOT
from perception.dev_full_episodes import ROOT as FULL
from perception.dev_contact_audit import run as contact_audit

def rel(p):return os.path.relpath(p,ROOT)
def link(p,label):return '<a href="'+html.escape(rel(p),quote=True)+'">'+html.escape(label)+'</a>'
def video(p):return '<video controls preload="metadata" src="'+html.escape(rel(p),quote=True)+'"></video>'
def inventory():
    rows=[]
    for root in [ROOT,FULL]:
        for p in sorted(root.glob('physics*/*/report.json')):
            r=json.loads(p.read_text());audit_path=p.parent/'contact_audit.json';a=None
            first=p.parent/(r['phases'][0]+'_physics.json')
            if first.exists() and 'contact_force_matrix_w_N' in json.loads(first.read_text())[0]:a=contact_audit(p.parent)
            case=json.loads((p.parent/'protocol.json').read_text())['case'];qualified=bool(a and a['physical_contact_qualified_success']);rows.append(dict(root=str(root),trial=p.parent.parent.name,clip=case['case'],scenario=p.parent.name,perturbation=case.get('robustness_probe'),report=str(p),report_sha256=sha(p),legacy_pass=r['single_trial_pass'],contact_qualified=qualified,placement_mm=r.get('placement',{}).get('final_xy_error_m',float('nan'))*1000,hold_min_bottom_mm=r['hold_min_bottom_m']*1000,penetration_mm=a['max_grasp_phase_penetration_m']*1000 if a else None,bilateral_hold_fraction=a['phases']['hold']['bilateral_contact_fraction'] if a else None,physics_steps=r['physics_steps'],phases=r['phases']))
            rows[-1]['placement_measurement_phase']='after_release'
            withdrawal=r.get('withdrawal')
            if withdrawal and 'final_object_pose_world' in withdrawal:
                goal=np.array(case['simulation']['planned_rest_center_world_m'])[:2]+np.array(case['motion']['place_displacement_world_m'])[:2]
                rows[-1]['post_withdraw_xy_error_mm']=float(np.linalg.norm(np.array(withdrawal['final_object_pose_world'])[:2]-goal)*1000)
    return rows

def stage_board(trial):
    phases=['approach_above','close','lift','transport','release','observe_clear'];board=Image.new('RGB',(1440,660),'#142231');font=ImageFont.truetype(FONT,18)
    for i,phase in enumerate(phases):
        p=trial/(phase+'.png')
        if not p.exists():continue
        im=ImageOps.contain(Image.open(p).convert('RGB'),(480,295));board.paste(im,(i%3*480,i//3*330+30));ImageDraw.Draw(board).text((i%3*480+5,i//3*330+4),phase,font=font,fill='white')
    board.save(trial/'six_stages.jpg',quality=92)

def main():
    rows=inventory();qualified=[r for r in rows if r['contact_qualified']]
    nominal=[r for r in rows if r['root']==str(FULL) and r['trial']=='physics_robot_repaired_v2'];perturbed=[r for r in rows if r['root']==str(FULL) and r['trial']=='physics_perturb_v2'];stress=[r for r in rows if r['root']==str(FULL) and r['trial']=='physics_load_friction_v1']
    def attempts(folder):
        p=FULL/folder/'batch.json'
        return sum(r.get('executed',False) for r in json.loads(p.read_text())['cases']) if p.exists() else 0
    scores=dict(full_episode_nominal_completed=len(nominal),full_episode_nominal_passed=sum(r['contact_qualified'] for r in nominal),perturbations_planned=6,perturbations_attempts_finished=attempts('physics_perturb_v2'),perturbations_completed=len(perturbed),perturbations_passed=sum(r['contact_qualified'] for r in perturbed),load_friction_planned=3,load_friction_attempts_finished=attempts('physics_load_friction_v1'),load_friction_completed=len(stress),load_friction_passed=sum(r['contact_qualified'] for r in stress),not_statistical_generalization_rate=True)
    dump(ROOT/'delivery_summary.json',dict(complete_trials=rows,contact_qualified_trials=len(qualified),contact_qualified_clip_ids=sorted(set(r['clip'] for r in qualified)),current_baseline=scores,strict_zero_shot_certified_successes=0,training_updates=0,heldout_test_used=False,implementation_sha256=sha(__file__),scope='development engineering; virtual stable initial arrangement, learned scale and planarized RGB transfer; no object state feedback'))
    with open(ROOT/'physical_results.csv','w',newline='') as f:
        fields=['root','trial','clip','legacy_pass','contact_qualified','placement_mm','placement_measurement_phase','post_withdraw_xy_error_mm','hold_min_bottom_mm','penetration_mm','bilateral_hold_fraction','physics_steps','report'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    title=f'完整示范 baseline：{scores["full_episode_nominal_passed"]} / {scores["full_episode_nominal_completed"]} 通过；小扰动 {scores["perturbations_passed"]} / {scores["perturbations_attempts_finished"]} 通过'
    parts=['<!doctype html><meta charset="utf-8"><title>RGB → Mesh → Robot baseline</title><style>body{font:18px system-ui;background:#102030;color:#e8eef5;max-width:1450px;margin:auto;padding:26px;line-height:1.65}a{color:#7dd6ff}video,img{max-width:100%;border-radius:8px}video{width:700px}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:9px;border:1px solid #405363}.note{background:#293e50;padding:15px}.good{color:#85efa8}details{margin:16px 0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:15px}</style>', '<h1>RGB 示范到 Franka + Robotiq：实际运行结果</h1>',f'<h2>{title}</h2>', '<p class="note">成功必须同时通过：抬起、保持、搬运、放置误差≤30mm、张开、撤离落稳；另外夹指穿入≤2mm、保持阶段双指接触≥95%、物体不碰桌面、撤离后无夹指接触。旧版检查通过但接触未合格的试验不算成功。这里是开发工程 baseline，不是已认证的严格未见物体 zero-shot 结果。</p>', '<p>输入是 HOT3D 官方第一人称 RGB 预览。HaWoR 提取手；通用任务提示 GroundingDINO + SAM/SAM2 选择和跟踪目标；InstantMesh 生成形状；MoGe2 + 背景匹配估计尺度和表面运动；预测手方向约束几何抓点；Isaac 用真实碰撞执行。无对象 CAD、类别名称、对象真值、仿真对象位姿反馈、附着、网络训练或 RL 更新。</p>', '<p>尚有明确工程假设：开发窗口经 RGB 人工查看选择；公开预训练交集未知；单目尺度未实测；稳定初始姿态来自预测几何的虚拟布置；人类运动被映射到虚拟桌面平面，未恢复完整世界 6D；质量/摩擦为仿真设定。</p>']
    chosen={}
    if (ROOT/'baseline_three_parallel.mp4').exists():parts += ['<h2>30秒同屏：三个外形的真实物理抓放</h2>',video(ROOT/'baseline_three_parallel.mp4'),'<p>仿真时间相同，不加速、不跳帧；较早结束的案例仅保持末帧。下方完整汇报视频保留RGB与网格来源。</p>']
    if (ROOT/'baseline_successes.mp4').exists():parts += ['<h2>汇报视频：实际RGB → 生成网格 → 完整抓放</h2>',video(ROOT/'baseline_successes.mp4'),'<p>'+link(ROOT/'baseline_successes.mp4','直接播放 / 下载汇报视频')+'</p>']
    if (ROOT/'baseline_three_shapes.jpg').exists():parts += [f'<img src="{rel(ROOT/"baseline_three_shapes.jpg")}">','<p>'+link(ROOT/'baseline_isaac_assets.zip','下载三个已通过案例的Isaac对象USD、原始网格与完整录像')+'</p>']
    if (ROOT/'baseline_result_matrix.jpg').exists():parts += ['<h2>固定条件验证矩阵</h2>',f'<img src="{rel(ROOT/"baseline_result_matrix.jpg")}">','<p>'+link(ROOT/'baseline_result_matrix.json','每格的原始证据路径与哈希')+'</p>']
    if (ROOT/'release_checks.json').exists():parts += ['<p>'+link(ROOT/'release_checks.json','回归测试、冻结输入校验与三个运行环境记录')+'</p>']
    if (ROOT/'usd_asset_readback.json').exists():parts += ['<p>'+link(ROOT/'usd_asset_readback.json','Isaac USD资产独立回读：实际顶点、全部三角面、动态刚体与碰撞配置')+'</p>']
    if (ROOT/'BASELINE-ENGINEERING-v1.lock.json').exists():parts += ['<p>'+link(ROOT/'BASELINE-ENGINEERING-v1.lock.json','本轮工程baseline最终冻结清单（开发完成后冻结，不冒称盲测）')+'</p>']
    parts += [f'<p>固定小扰动：初位XY各±3mm、质量0.8/1.2倍；已结束 {scores["perturbations_attempts_finished"]}/6，完整接触验收通过 {scores["perturbations_passed"]}。额外统一物理属性检查：质量2倍、静/动摩擦各减半；已结束 {scores["load_friction_attempts_finished"]}/3，通过 {scores["load_friction_passed"]}。这些环境改变不进入控制目标，不是统计泛化成功率。</p>']
    parts += ['<p>图表中的“放置误差”沿用预设评分：松开后 after_release 末帧到虚拟目标的XY距离；随后撤离和观察另外验收。CSV同时提供撤离观察结束后的XY误差，不把仿真误差当成RGB重建精度。</p>']
    parts += ['<p>降摩擦检查仅将物体材质的静/动摩擦参数减半；接触处有效摩擦还受机器人、桌面材质及组合规则影响，不等于已测真实物体摩擦或所有接触有效摩擦严格减半。</p>']
    parts += ['<p>执行器仍使用标准抓放阶段脚本和固定阶段时长，必要时按机器人自身到位误差延长等待；人手提供方向先验、RGB目标提供搬运曲线，尚未自动复现人类动作阶段、五指接触或物体朝向变化。</p>']
    parts += ['<h2>本轮范围与保留结果</h2><table><tr><th>开发身份</th><th>原始RGB来源 / 秒</th><th>汇报用外观描述（不输入模型）</th></tr><tr><td>D01</td><td>P0001_10a27bf7 / 24–32</td><td>细柄双端物体</td></tr><tr><td>D02</td><td>P0003_c701bd11 / 14–19</td><td>薄方体；预测几何超出当前顶向下夹宽，保留拒绝，不缩小尺寸</td></tr><tr><td>D03</td><td>P0002_016222d1 / 68–76</td><td>瓶状物体</td></tr><tr><td>D04</td><td>P0001_10a27bf7 / 0–10</td><td>带把容器</td></tr></table><p>物体身份/真实刚性、训练中未见、背面形状准确性尚未独立认证。多份网格及重复试验不等于更多物体。虚拟稳定摆放可能不同于人类示范中的物体朝向。</p>']
    parts += ['<h2>机器人机构校验</h2><p>同一空载条件下，修正已知机器人机构相邻零件的自碰撞过滤；保留相对夹指之间、机器人与物体之间的碰撞。该修正依据机器人几何，不按物体抓取结果选参数。'+link(ROOT/'robot_mechanism_comparison.json','修正前后同条件记录')+'。方法依据：<a href="https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides/articulation_stability_guide.html#articulation-link-self-collision">NVIDIA 自碰撞稳定性指南</a>。</p>']
    for r in sorted(qualified,key=lambda r:r['root']!=str(FULL)):
        if not r['perturbation']:chosen.setdefault(r['clip'],r)
    for clip,r in chosen.items():
        p=Path(r['report']).parent;stage_board(p);parts += [f'<h2 class="good">{clip}：完整接触验收通过</h2>',f'<p>放置误差 {r["placement_mm"]:.2f} mm；保持最低离桌 {r["hold_min_bottom_mm"]:.1f} mm；最大接触穿入 {r["penetration_mm"]:.3f} mm；双指保持接触 {100*r["bilateral_hold_fraction"]:.1f}%。</p>',video(p/'continuous.mp4'),'<p>'+link(p/'contact_audit.json','接触独立验收')+' · '+link(p/'protocol.json','实际运行条件')+' · '+link(p/'rgb_body_proxy.usda','Isaac实际对象USD')+'</p>',f'<img src="{rel(p/"six_stages.jpg")}">']
        mapping=FULL/'visuals'/(clip+'_grasp_mapping.jpg')
        if mapping.exists() and r['root']==str(FULL):parts += [f'<img src="{rel(mapping)}">']
        curve=FULL/'curve_plan_v2'/clip/'trajectory.png'
        if curve.exists() and r['root']==str(FULL):parts += ['<details><summary>RGB预测物体运动如何映射为机器人搬运路径</summary><p>固定7点二阶平滑、11个路径点、虚拟桌面投影与18cm工作范围映射；保留预测端点方向。原始表面中位点受遮挡、尺度漂移和相机估计影响，不是真实物体6D运动。</p>',f'<img src="{rel(curve)}">','<p>'+link(curve.parent/'rgb_transport_curve.json','预测路径与映射参数')+'</p></details>']
        plot=p/'physics_metrics.png'
        if plot.exists():parts += ['<details><summary>逐物理步的离桌高度、接触力、穿入及放置误差</summary>',f'<img src="{rel(plot)}">','</details>']
    parts += ['<h2>完整 RGB 动作与预测目标</h2><p>240/240/300 帧的三段完整开发示范补充了原五秒窗口后的放置。绿色区域只是预测身份，不是物体/接触真值。</p>']
    for clip in ['D01','D03','D04']:
        p=FULL/'visuals'/(clip+'_hand_object.mp4')
        if p.exists():parts += [f'<h3>{clip}</h3>',video(p)]
        p=FULL/'visuals'/(clip+'_rgb_depth_motion_v2.mp4')
        if p.exists():parts += [video(p)]
    parts += ['<h2>生成形状（不是数据集 CAD）</h2>']
    for root in [ROOT,FULL]:
        p=root/'reference_mesh_v1/meshes_completed/overview.jpg'
        if p.exists():parts += ['<p>'+html.escape(root.name)+'</p>',f'<img src="{rel(p)}">']
        for p in sorted((root/'reference_mesh_v1/meshes_completed').glob('*/turntable.mp4')):parts += [video(p)]
    parts += ['<details><summary>全部已完成物理试验与逐项证据（包含未通过，不删样）</summary><table><tr><th>批次 / 身份</th><th>旧检查</th><th>接触合格</th><th>放置 mm</th><th>穿入 mm</th><th>录像 / 证据</th></tr>']
    for r in rows:
        p=Path(r['report']).parent;pen='未测' if r['penetration_mm'] is None else f'{r["penetration_mm"]:.3f}';parts += [f'<tr><td>{r["trial"]} / {r["scenario"]}</td><td>{r["legacy_pass"]}</td><td>{r["contact_qualified"]}</td><td>{r["placement_mm"]:.2f}</td><td>{pen}</td><td>'+link(p/'continuous.mp4','录像')+' / '+link(p/'report.json','报告')+'</td></tr>']
    parts += ['</table></details><h2>复现固定 baseline</h2><p>在原项目目录运行下面命令。先校验冻结案例、预测网格及控制源码，再重新运行三种外形的物理抓放。这里复用已保存的 RGB 预测，不是对任意新视频的一键端到端推理；输出目录必须尚不存在。</p><pre>tools/hand_mesh_env/bin/python -m perception.replay_rgb_baseline --suite nominal --output artifacts/rgb_only/baseline_replay_new</pre><p>只做输入校验可用 <code>--suite nominal --validate-only</code>；其他固定条件用 <code>--suite placement</code> 或 <code>--suite load-friction</code>。全部需要原项目已安装的 Isaac 环境，不在真实机器人执行。</p><p>'+link(ROOT/'physical_results.csv','汇报表 CSV')+' · '+link(ROOT/'delivery_summary.json','可核查汇总 JSON')+' · '+link(ROOT/'inference_inventory.json','输入与模型推理实际数量')+' · '+link(ROOT/'verification.json','视频及来源完整核验')+'</p>'];(ROOT/'index.html').write_text('\n'.join(parts))
    print(title,flush=True)

if __name__=='__main__':main()
