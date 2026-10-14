"""Single entry point and immutable-output inventory for the two development arms."""
import json,time,xml.etree.ElementTree as ET
from pathlib import Path
from perception.dev_identity_pipeline import sha,dump
from perception.dev_round1 import ROOT as ORIGINAL
from perception.dev_whole_resume import ROOT as WHOLE

OUT=Path('artifacts/rgb_only/BASELINE-ROUND1-2026-10-10')

def main():
    OUT.mkdir(exist_ok=True)
    a=json.loads((ORIGINAL/'summary.json').read_text());b=json.loads((WHOLE/'summary.json').read_text());v=[json.loads((p/'verification.json').read_text()) for p in [ORIGINAL,WHOLE]]
    physics=[]
    for p in (WHOLE/'physics').glob('*/report.json'):
        r=json.loads(p.read_text());physics.append(dict(id=p.parent.name,checks=r['checks'],single_trial_pass=r['single_trial_pass'],physics_steps=r['physics_steps'],hold_min_bottom_m=r['hold_min_bottom_m'],hold_relative_drift_m=r['hold_relative_drift_m'],placement=r['placement'],path=str(p)))
    attempts=json.loads((WHOLE/'physics/batch.json').read_text()) if (WHOLE/'physics/batch.json').exists() else None
    result=dict(created_unix=time.time(),development_only=True,source_rgb_frames=750,source_videos=5,regional_meshes=a['mesh_predictions'],whole_prompt_meshes=b['mesh_predictions'],total_mesh_predictions=a['mesh_predictions']+b['mesh_predictions'],unique_rigid_object_count=None,shared_rgb_depth_predictions=155,case_terminal_records=a['candidate_case_records']+b['candidate_case_records'],physics_attempts=attempts,completed_physics_trials=physics,strict_goal_successes=0,network_training=False,rl_updates=0,gt_used=False,pretrained_overlap_unknown=True,video_count=sum(x['video_count'] for x in v),fully_decoded_frames=sum(x['decoded_frames'] for x in v),tests_passed=33)
    dump(OUT/'summary.json',result)
    tree=ET.parse(ORIGINAL/'test_results.xml');testcases=tree.findall('.//testcase')
    assert not tree.findall('.//failure') and not tree.findall('.//error')
    result['tests_passed']=len(testcases)
    all_videos=[]
    import imageio.v2 as imageio
    from perception.dev_whole_round1 import DEV as WHOLE_DEV
    for base in [ORIGINAL,WHOLE,WHOLE_DEV]:
        for path in sorted(base.rglob('*.mp4')):
            with imageio.get_reader(path) as reader:frames=sum(1 for _ in reader)
            assert frames>0
            all_videos.append(dict(path=str(path),frames=frames,sha256=sha(path)))
    result['video_count']=len(all_videos);result['fully_decoded_frames']=sum(r['frames'] for r in all_videos)
    dump(OUT/'all_videos.json',all_videos);dump(OUT/'summary.json',result)
    source_paths=['perception/dev_round1.py','perception/dev_round1_mesh_resume.py','perception/dev_round1_depth.py','perception/dev_round1_cases.py','perception/dev_round1_delivery.py','perception/dev_whole_round1.py','perception/dev_whole_resume.py','perception/dev_round1_execute.py','perception/isaac_demo_grasp.py',__file__]
    paths=[]
    for p in [ORIGINAL,WHOLE]:
        paths+=list(p.glob('cases/*/*.json'))+list(p.glob('meshes_completed/*/report.json'))+list(p.glob('motion/*.json'))+list(p.glob('physics/*/report.json'))
    dump(OUT/'implementation.json',dict(recorded_after_predictions=True,source_sha256={p:sha(p) for p in source_paths},output_sha256={str(p):sha(p) for p in paths},geometry_checkpoint=json.loads(Path('tools/rgb_models/MoGe2/revision.json').read_text()),depth_protocol=json.loads((ORIGINAL/'depth/protocol.json').read_text()),instantmesh_revisions=json.loads(Path('tools/rgb_models/InstantMesh/revisions.json').read_text()),implementation_changes_disclosed='Scoped input-directory adapters, local checkpoint-path resolution and alpha-bbox framing; no network training. Whole detector/track stages preceded postprocess-only source additions. Not a blind/test-frozen experiment.'))
    sim=''
    for p in physics:
        sim+=f'<h2>实际物理试验 {p["id"]}</h2><video controls src="../WHOLE-OBJECT-ROUND1-CROP/physics/{p["id"]}/continuous.mp4"></video><p>物理步 {p["physics_steps"]}；预设工程检查全部通过：{p["single_trial_pass"]}。不是已证实的人类示范复现。</p>'
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Baseline 首轮开发总入口</title><style>body{{max-width:1100px;margin:35px auto;background:#142231;color:#eef4ff;font:19px/1.8 sans-serif;padding:20px}}a{{color:#90ddff}}video{{width:100%}}.card{{padding:20px;margin:20px 0;background:#253749}}</style><h1>Baseline 首轮开发结果</h1><p>同一批五段 HOT3D 开发 RGB，750 帧。没有重新选手模型，也没有使用冻结测试视频调参。</p><div class="card"><a href="../DEV-BASELINE-ROUND1/index.html">原区域分支：16 个网格 + 全部手物配准/运动案例</a><p>保留局部、背景、人体等候选。数值门槛通过的孔洞区域未当完整物体执行。</p></div><div class="card"><a href="../WHOLE-OBJECT-ROUND1-CROP/index.html">整物体修正分支：五视频同步结果、五个网格及工程案例</a><p>GroundingDINO 使用统一通用任务提示 “an object held in hands.”，未输入具体类别；SAM 分割后由 SAM2 跟踪。并非已认证的五个完整独立刚体。001849 自动目标在选定帧中位于桌面，并未显示有效抓放；该情况保留，不充当示范成功。</p></div><p>共 {result['total_mesh_predictions']} 份网格，不是 {result['total_mesh_predictions']} 种物体。155 张 MoGe2 RGB 点图由两分支共享。共 {result['case_terminal_records']} 条终态记录；完整物体、真实接触、真实6D运动、对象级训练未见尚未认证。</p><p>物理完成 {len(physics)} 次，严格最终目标成功数仍为 0。无新网络训练或 RL 更新。真实视频 {result['video_count']} 段／{result['fully_decoded_frames']} 帧完成解码。</p>{sim}<h2>关键改变及仍有的假设</h2><p>新增 MoGe2 深度、尺度和相机参数预测，并以背景 SIFT 对应点与3D相似变换估计相机运动。轨迹是可见表面中心，遮挡和尺度漂移仍影响结果，不是完整刚体6D位姿。手部来自原 HaWoR，同帧哈希对齐，深度重投影并未修复全部手形和投影误差。</p><p>新的 Isaac 入口采用预测网格、学习尺度、人手方向及RGB运动位移，不用仿真物体当前位置规划控制；但虚拟初始布局、顶向下路径、凸包碰撞、质量摩擦和阶段规则仍是工程设定。不得将工程仿真通过当作最终单RGB zero-shot复现。</p><p><a href="summary.json">机器可读总表</a> · <a href="implementation.json">模型版本／实现／结果摘要</a></p><p>下一步必须验证目标确实被操作，并提高完整物体、支持面与手物共同坐标可靠性；不继续无限网格采样，不借旧罐成功数，不用开发或测试对象训练后再称零样本。</p></html>'''
    (OUT/'index.html').write_text(page)
    from perception.dev_identity_delivery import Links
    links=Links();links.feed(page);assert all((OUT/p).exists() for p in links.targets)
    print('FINALIZED',str(OUT),json.dumps(result),flush=True)

if __name__=='__main__':main()
