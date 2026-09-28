"""Audit and visualize the completed HandFlow-to-Isaac task adaptation.

This audits saved physics, never trains a model or reads dataset annotations.
"""
import copy
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/rgb_only/handflow_grasp_v1'
RUN = OUT / 'isaac_midbody_v1'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(path, expected):
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), path
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    assert count == expected and abs(fps - 20) < 1e-6, (path, count, expected, fps)
    return dict(path=str(path.relative_to(OUT)), frames=count, fps=fps)


def axis(pose):
    q = pose[3:]
    return Rotation.from_quat([*q[1:], q[0]]).as_matrix()[:, 2]


def board(items, name):
    canvas = Image.new('RGB', (1200, 460), '#142331')
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 20)
    draw = ImageDraw.Draw(canvas)
    for i, (path, label) in enumerate(items):
        im = Image.open(path).convert('RGB')
        im.thumbnail((590, 405))
        canvas.paste(im, (i * 600, 48))
        draw.text((i * 600 + 8, 8), label, font=font, fill='white')
    canvas.save(OUT / name, quality=92)


def main():
    initial, recovery = read(OUT/'case.json'), read(OUT/'case_midbody.json')
    # Verify the actual executed intervention, without relying on its generator.
    a, b = copy.deepcopy(initial), copy.deepcopy(recovery)
    assert a['grasp']['center_object_height_units'][2] == .2
    assert b['grasp']['center_object_height_units'][2] == 0
    for c in b['grasp']['contacts_object_height_units']:
        assert c[2] == 0
    a['grasp']['center_object_height_units'][2] = 0
    for c in a['grasp']['contacts_object_height_units']:
        c[2] = 0
    a.pop('case'); b.pop('case'); b['adaptation'].pop('recovery')
    assert a == b, 'Unexpected intervention beyond height and descriptive metadata'
    for source in recovery['sources']:
        path = (ROOT/source['path']).resolve()
        path.relative_to(ROOT/'artifacts/rgb_only')
        assert sha(path) == source['sha256'], path
    report = read(RUN/'report.json')
    assert sha(OUT/'case_midbody.json') == report['case_sha256']
    phases = report['phases']
    rows = {p: read(RUN/f'{p}_physics.json') for p in phases}
    assert sum(map(len, rows.values())) == report['physics_steps'] == 5800
    videos = [decode(RUN/f'{p}.mp4', len(rows[p])//10) for p in phases]
    videos.append(decode(RUN/'continuous.mp4', 580))
    failed_phases = ['settle', 'approach_above', 'descend', 'close', 'lift']
    for p in failed_phases:
        count = len(read(OUT/'isaac_v1'/f'{p}_physics.json'))//10
        videos.append(decode(OUT/'isaac_v1'/f'{p}.mp4', count))
    videos.append(decode(OUT/'isaac_v1/continuous.mp4', 250))
    held = rows['hold']
    relative = np.array([r['object_in_hand_m'] for r in held])
    drift = float(np.linalg.norm(relative-relative[0], axis=1).max())
    assert np.isclose(drift, report['hold_relative_drift_m'], atol=1e-12)
    assert np.isclose(min(r['object_bottom_m'] for r in held), report['hold_min_bottom_m'])
    reference = rows['after_release'][-1]
    withdraw = rows['withdraw'] + rows['observe_clear']
    poses = np.array([r['object_pose_world'] for r in withdraw])
    motion = np.linalg.norm(poses[:, :3]-reference['object_pose_world'][:3], axis=1)*1000
    z0 = axis(reference['object_pose_world'])
    tilt = np.array([np.degrees(np.arccos(np.clip(z0@axis(p), -1, 1))) for p in poses])
    assert np.isclose(motion.max()/1000, report['withdrawal']['max_center_motion_m'])
    assert np.isclose(tilt.max(), report['withdrawal']['max_axis_change_deg'])
    before_tilt = float(np.degrees(np.arccos(np.clip(z0[2], -1, 1))))
    absolute_tilt = np.array([np.degrees(np.arccos(np.clip(axis(p)[2], -1, 1))) for p in poses])
    assert not report['single_trial_pass'] and sum(report['checks'].values()) == 8
    board([(OUT/'isaac_v1/lift.png', '原映射：抬升时空提'),
           (RUN/'lift.png', '只改抓取高度：圆柱实际抬升')], 'lift_comparison.jpg')
    board([(RUN/'after_release.png', '松开后：仍靠近夹爪'),
           (RUN/'observe_clear.png', '撤离后：最终留在桌面')], 'withdraw_comparison.jpg')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    t = (np.arange(len(withdraw))+1)*.005
    for ax, data, label in zip(axes, [motion, tilt], ['Center displacement (mm)', 'Axis change (deg)']):
        ax.plot(t, data)
        ax.axhline(5, color='red', linestyle='--', label='Predeclared limit: 5')
        ax.axvline(3, color='gray', linestyle=':', label='Withdrawal ends')
        ax.set_ylabel(label); ax.legend(loc='upper right'); ax.grid(alpha=.2)
    axes[-1].plot(t, absolute_tilt, color='green', label='Absolute tilt from vertical')
    axes[-1].legend(loc='upper right')
    axes[-1].set_xlabel('Seconds since withdrawal starts (200 Hz physics log)')
    fig.tight_layout(); fig.savefig(OUT/'withdraw_motion.png', dpi=120); plt.close(fig)
    labels = ['物体落稳', '到达上方', '下降接近', '夹爪闭合', '抬升', '保持',
              '横向搬运', '下降放置', '松开', '松开后观察', '夹爪撤离', '撤离后观察']
    descriptions = ['确认物体在重力作用下落稳。', '张开夹爪移动到物体上方。', '下降到罐身中部规则给定的高度。',
                    '闭合夹爪，参考点间距不等于完整接触面的间距。', '物体确实离开桌面；与首次空提对照。',
                    '保持阶段最低离桌101.39毫米；相对夹爪位移小不代表世界位置不动。', '按预设任务横移10厘米，并非重放人手轨迹。',
                    '主动下降到桌面附近；报告中的108毫米下降含这段运动。', '发出张开命令，核实实际开口。',
                    '原报告10.84毫米放置误差在此时计算，非最终撤离后位置误差。', '向上撤离，出现9毫米位移与9.49度轴线偏转。',
                    '最后物体独立留在桌面；最终静态状态不能掩盖撤离中的扰动。']
    sections = ''.join(f'<h2>{i+1}. {label}</h2><p>{desc}</p><img src="isaac_midbody_v1/{p}.png"><p><a href="isaac_midbody_v1/{p}.mp4">这一阶段真实视频</a></p>'
                       for i, (p, label, desc) in enumerate(zip(phases, labels, descriptions)))
    checks = ''.join(f'<li>{html.escape(k)}：{"通过" if v else "未通过"}</li>' for k, v in report['checks'].items())
    page = f'''<!doctype html><meta charset="utf-8"><title>HandFlow 到 Isaac：实际抓放与撤离限制</title>
<style>body{{max-width:1100px;margin:30px auto;background:#142331;color:#eee;font:18px sans-serif;line-height:1.7}}img,video{{max-width:100%}}a{{color:#83d7ff}}</style>
<h1>实际完成12阶段；严格验收8/10，尚未全部通过</h1>
<p>任务链：HOT3D第一视角RGB → HandFlow预测右手网格 → 原有预测区域拟合的圆柱近似 → 夹持方向/高度规则 → Isaac物理抓放。
固定第75帧与原焦距假设，不继续搜索焦距。HandFlow是把视频里的手恢复成三维表面的模型；本次只把它的指尖连线用于任务级夹持方向。</p>
<p>物体高10厘米、实心圆柱、质量0.1千克均为仿真假设。目标位置使用仿真物体落稳反馈，不是RGB恢复的米制世界坐标。没有附着或强制跟随，未用数据集物体真值。</p>
<img src="mapping.jpg"><p>绿点是规则生成的机器人目标，不能当真实人手接触。</p>
<h2>一次有明确边界的修复</h2><p>原映射空提失败。保留HandFlow方向、几何、控制器和物理参数，只把抓取高度从中心上方20毫米降到中部，随后成功抬起并搬运。属于看过失败后的工程修复，不能当盲测或模型精度提升。</p>
<img src="lift_comparison.jpg"><p><a href="isaac_v1/continuous.mp4">失败试验原始录像（12.5秒，在抬升后停止）</a></p>
<h2>完整29秒录像</h2><video controls src="isaac_midbody_v1/continuous.mp4"></video>
<p>5800个物理步；580帧录像。保持相对位移0.00349毫米是仿真记录量，不是感知精度或接触可靠性证明。</p>
<h2>撤离仍有意义的失败</h2><img src="withdraw_comparison.jpg"><img src="withdraw_motion.png">
<p>以撤离前最后一个物理步为参考：最大位移9.00毫米、轴线变化9.49度，均超过5的预设阈值。红虚线是阈值，竖虚线是撤离结束。最终参考点竖直间隙约108毫米。</p><p>注意：轴线变化是相对撤离前，而非相对竖直。撤离前实际倾斜{before_tilt:.2f}度，最终{absolute_tilt[-1]:.2f}度。绿色曲线是实际倾斜，说明物体在撤离期间站直；不能据此断言夹爪把物体碰歪，也不能在缺少接触力记录时确认原因。验收阈值未修改。</p>
<ul>{checks}</ul><p>8/10是本次检查项数量，不是80%成功率。夹指参考点小于直径的解释、接触力/穿透、扰动重复测试仍未完成；不替换原HaWoR主模型，不进入residual学习。</p>
{sections}<p><a href="isaac_midbody_v1/report.json">原仿真报告</a> · <a href="delivery_audit.json">交付核验</a></p>'''
    (OUT/'index.html').write_text(page)
    import re
    for link in re.findall(r'(?:src|href)="([^"]+)"', page):
        if link != 'delivery_audit.json':
            assert (OUT/link).is_file(), link
    files = [OUT/'case.json', OUT/'case_midbody.json', RUN/'report.json', RUN/'entry_source.py']
    audit = dict(height_only_intervention=True, source_hashes_verified=True, physics_samples=5800,
                 recomputed_withdrawal_motion_mm=float(motion.max()), recomputed_axis_change_deg=float(tilt.max()),
                 before_withdraw_absolute_tilt_deg=before_tilt, final_absolute_tilt_deg=float(absolute_tilt[-1]),
                 checks_passed=8, checks_total=10, full_trial_pass=False, videos=videos,
                 hashes={str(p.relative_to(OUT)):sha(p) for p in files},
                 note='Runtime entry_source.py is the saved simulator source; dependencies are workspace-local, not a standalone clean-checkout release.')
    (OUT/'delivery_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
