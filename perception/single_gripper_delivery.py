"""Package the actual single-gripper baseline progress; never mark missing stages done."""
import json
from html.parser import HTMLParser
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from perception.pinch_diagnostics import BENCH, digest

OUT = BENCH / 'single_gripper_v1'


def main():
    if (OUT / 'physics_delivery.json').exists():
        raise RuntimeError('New physics results exist. Use python -m perception.rgb_grasp_delivery to preserve the current report.')
    case = json.loads((OUT / 'case.json').read_text())
    mesh = json.loads((OUT / 'cup_mesh/report.json').read_text())
    assert mesh['gt_inputs_used'] is False and mesh['network_finetuned'] is False
    assert digest(Path(mesh['input_rgba'])) == mesh['input_sha256']
    assert digest(OUT / 'empty_cup_segmentation/report.json') == mesh['segmentation_report_sha256']
    detector_counts = []
    for inputs, detection, segmentation in [
        ('cup_rgb_samples', 'cup_detections', 'cup_segmentation'),
        ('cup_empty_reference', 'empty_cup_detections', 'empty_cup_segmentation')]:
        manifest = json.loads((OUT / inputs / 'rgb_manifest.json').read_text())
        detector = json.loads((OUT / detection / 'report.json').read_text())
        segments = json.loads((OUT / segmentation / 'report.json').read_text())
        assert manifest['annotation_payloads_read'] is False
        assert detector['gt_inputs_used'] is False and segments['gt_inputs_used'] is False
        assert len(manifest['frames']) == len(detector['frames']) == len(segments['frames'])
        for inp, det, seg in zip(manifest['frames'], detector['frames'], segments['frames']):
            assert inp['image'] == det['image'] == seg['image']
            assert digest(OUT / inputs / inp['image']) == inp['input_sha256'] == det['input_sha256']
            mask = OUT / segmentation / (Path(inp['image']).stem + '_mask.png')
            assert digest(mask) == seg['mask_sha256']
            with Image.open(mask) as im:
                assert int((np.array(im) > 0).sum()) == seg['mask_area_px']
        detector_counts.append(len(detector['frames']))
    videos = [(OUT / 'left_cup_first50_rgb.mp4', 50),
              (OUT / 'cup_mesh/mesh_turntable.mp4', 36),
              (BENCH / 'pinch_diagnostic_v1/epic_P03_02/synchronized.mp4', 150)]
    for path, frames in videos:
        with imageio.get_reader(path) as video:
            assert video.count_frames() == frames
            assert video.get_data(frames-1).shape[2] == 3
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 24)
    small = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 20)
    board = Image.new('RGB', (1500, 780), '#14202e')
    draw = ImageDraw.Draw(board)
    draw.text((15, 12), '单夹爪主线：目标杯的 RGB → 可见区域 → 初始三维形状', font=font, fill='white')
    crop = json.loads((OUT / 'empty_cup_segmentation/report.json').read_text())['frames'][0]['crop_xyxy']
    with Image.open(OUT / 'cup_empty_reference/000080.png') as im:
        raw = im.crop(tuple(crop)).convert('RGB')
    with Image.open(OUT / 'empty_cup_segmentation/000080_rgba.png') as im:
        rgba = im.copy()
    cutout = Image.new('RGB', rgba.size, 'white')
    cutout.paste(rgba, mask=rgba.getchannel('A'))
    with Image.open(OUT / 'cup_mesh/mesh_views.png') as im:
        mesh_views = im.copy()
    for x, pic, label in [(0, raw, '第80帧原图：使用后面的空杯观察'),
                           (400, cutout, '预测可见区域：杯把仍被手遮挡')]:
        draw.text((x+10, 64), label, font=small, fill='white')
        tile = ImageOps.contain(pic, (380, 580))
        board.paste(tile, (x+(400-tile.width)//2, 120))
    draw.text((810, 64), '实际三维结果：侧面偏扁、杯把不完整', font=small, fill='#ffbe72')
    tile = ImageOps.contain(mesh_views, (690, 570))
    board.paste(tile, (805, 160))
    draw.text((15, 725), '尚未通过抓取几何检查；未预测手物共同位姿/尺度；未作为准确碰撞物体送入 Isaac。', font=small, fill='#ffbe72')
    board.save(OUT / 'baseline_progress.png')
    status = {'case': case['example'], 'task_frames_inclusive': [0, 49], 'active_hand': 'Left',
              'rgb_only': True, 'gt_evaluation': False,
              'early_object_samples': detector_counts[0], 'later_object_samples': detector_counts[1],
              'mesh_vertices': mesh['vertices'], 'mesh_faces': mesh['faces'],
              'mesh_watertight': mesh['watertight'], 'geometry_ready_for_grasp': False,
              'mesh_quality_review': 'Qualitative: flattened side view, incomplete handle. Not a measured 3D error.',
              'hand_object_alignment_complete': False, 'gripper_targets_complete': False,
              'rgb_isaac_grasp_executed': False, 'residual_started': False,
              'videos_verified': {str(p.relative_to(BENCH)): n for p,n in videos}}
    (OUT / 'baseline_status.json').write_text(json.dumps(status, indent=2))
    html = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>RGB 到 Isaac 抓取基础方案</title>
<style>body{font:19px sans-serif;background:#14202e;color:#edf3f8;max-width:1500px;margin:30px auto;line-height:1.7}a{color:#7ce5ff}img,video{max-width:100%}.note{padding:16px;background:#283644}</style>
<h1>最终目标：从人的彩色视频到 Isaac 实际抓取，再加入 residual</h1>
<p>Baseline 是能够完整运行并重复检查的基础方案；residual 是之后在基础控制动作上增加小幅修正。当前限定一只操作手、一个目标物体、一个夹爪。</p>
<p class="note">当前：已有手预测、目标杯分割和第一版物体网格；网格存在抓取相关缺陷。手物空间对齐、夹爪目标和这条 RGB 流程的 Isaac 抓取尚未完成。旧数据集标注驱动的抓取不计入本轮。</p>
<img src="baseline_progress.png" alt="原始空杯、预测区域和失败可见的三维网格">
<h2>1. 为什么选择这段动作</h2>
<p>HOT3D 原视频前50帧：左手接近并拿取白色带把杯。后面右手取出杯内花叶的协作动作不在首个抓取组件内。本片段不是完整拿起放下示范。助手依据RGB选择任务，文字提示为 a white mug with a handle.；不是无提示自动识别。</p>
<video controls preload="metadata" src="left_cup_first50_rgb.mp4"></video>
<p><a href="cup_raw_sequence.png">完整150帧的原图抽样</a> · <a href="case.json">案例与提示记录</a></p>
<h2>2. 物体输入的实际问题</h2>
<p>早期6张图的预测区域混入杯内花叶；后面4张空杯参考改善这个问题，但手挡住的杯把仍有缺口。这是利用同一视频未来画面的离线处理，不是实时方法；没有人工修改分割区域。</p>
<p><a href="cup_segmentation/segmentation.png">早期分割失败</a> · <a href="empty_cup_segmentation/segmentation.png">后续空杯参考</a></p>
<h2>3. 第一版三维物体</h2>
<p>TripoSR 从第80帧预测区域生成网格。4542个顶点、9052个三角面，不代表精度。侧面偏扁、杯把不完整、网格非封闭；形状尚未通过抓取检查，实际尺寸未知。下方是旋转展示，不是预测的源视频物体运动。</p>
<video controls preload="metadata" src="cup_mesh/mesh_turntable.mp4"></video>
<p><a href="cup_mesh/predicted_mesh.glb">三维网格</a> · <a href="cup_mesh/report.json">模型、输入与限制</a></p>
<h2>4. 保留一个双手干扰诊断</h2>
<p>双手只是检查是否串换身份或遮挡，不是要求两个夹爪。曲线空白保留未知；模型间一致也不证明正确。</p>
<p><a href="../pinch_diagnostic_v1/epic_P03_02/synchronized.mp4">指尖同步视频</a> · <a href="../pinch_diagnostic_v1/epic_P03_02/000099.png">真实放大图</a> · <a href="../pinch_diagnostic_v1/epic_P03_02/trace.csv">逐帧数值</a></p>
<h2>接下来的工程重点</h2>
<p>只修复阻碍端到端抓取的物体几何，补齐手物共同位置/尺度和夹爪目标，接入独立的RGB Isaac入口，再逐阶段检查物理抓取。不扩大手模型和数据集比较，不提前训练residual。</p>
<p><a href="../../../../docs/rgb_to_isaac_baseline.md">完整验收表</a> · <a href="baseline_status.json">实际完成状态</a></p></html>'''
    (OUT / 'index.html').write_text(html)
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for k,v in attrs:
                if k in ['src', 'href']:
                    assert (OUT / v).exists(), v
    Links().feed(html)
    print('SINGLE_GRIPPER_DELIVERY_AUDIT_PASS', json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
