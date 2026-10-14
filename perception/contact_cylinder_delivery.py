"""Evidence-backed report and artifact verification for cylinder development."""
import json
from html.parser import HTMLParser
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from perception.contact_cylinder_prepare import ROOT
from perception.contact_hawor_bridge import sha

def main():
    inputs=json.loads((ROOT/'inputs.json').read_text());lock=json.loads((ROOT/'input_lock.json').read_text())
    for name,digest in lock.items():assert sha(ROOT/name)==digest
    for row in inputs['frames']:assert sha(ROOT/row['rgb'])==row['rgb_sha256']
    for row in inputs['instances']:assert sha(ROOT/row['crop'])==row['crop_sha256']
    for method in ['hawor','wilor']:
        folder=ROOT/'predictions'/method;report=json.loads((folder/'report.json').read_text())
        assert report['complete'] and report['gt_read'] is False and report['network_finetuned'] is False
        assert sha(folder/'cylinder.npz')==report['clips'][0]['prediction_sha256']
        with np.load(folder/'cylinder.npz',allow_pickle=False) as z:
            assert set(z['ids'])=={r['id'] for r in inputs['instances']}
            assert np.isfinite(z['vertices']).all()
    manual=json.loads((ROOT/'object_identity_review/report.json').read_text())
    reviewed=json.loads((ROOT/'object_segmentation_reviewed/report.json').read_text())
    assert manual['manual_identity_selection'] is True
    assert reviewed['frames'][0]['prompt_box']==manual['frames'][0]['boxes_xyxy'][0]
    video_paths=['predictions/hawor/cylinder.mp4','predictions/wilor/cylinder.mp4',
                 'hawor_native_crop/continuous.mp4','hand_review/synchronized.mp4','mesh_frame0/mesh_turntable.mp4']
    verified=[]
    for name in video_paths:
        with imageio.get_reader(ROOT/name) as video:n=sum(1 for _ in video)
        assert n==(36 if name.startswith('mesh_frame0') else 150)
        verified.append(dict(path=name,frames=n,sha256=sha(ROOT/name)))
    status=dict(rgb_frames=150,shared_hand_instances=247,right_hand_frames=150,gt_inference=False,
                verified_videos=verified,contacts_verified=False,robot_commands=False,
                qualified_new_shapes=0,raw_mesh_candidates=1,manual_identity_corrections=1,
                benchmark_ranking_unchanged=True,main='hawor',backup='wilor')
    (ROOT/'delivery.json').write_text(json.dumps(status,indent=2))
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>圆柱罐：RGB到接触的阶段证据</title>
<style>body{max-width:1200px;margin:30px auto;padding:0 20px;background:#14202e;color:#eee;font:18px/1.65 sans-serif}img,video{max-width:100%;background:#fff}a{color:#80d8ff}section{margin:35px 0}.warn{background:#513423;padding:20px}h2{color:#9fe4ed}</style>
<h1>圆柱罐案例：已完成感知诊断，尚未通过接触执行门槛</h1>
<p>主模型HaWoR、备用WiLoR不变。这里不是新的模型排行榜，而是检查它们能否把真实抓罐动作转成可信的手物信息。</p>
<div class="warn">150帧、247个共享手实例，5个视频完整检查；新生成1个原始物体网格，但合格新增形状仍为0。没有生成机器人命令、没有新Isaac抓取，不把失败网格当可执行资产。</div>
<section><h2>1. 输入与动作</h2><p>HOT3D官方RGB预览P0002_016222d1的68–73秒，右手把黄盖罐从桌上搬到架子。左手另拿瓶子，属于保留的干扰。助手从RGB人工指定任务，无GT姿态、相机标定或CAD；这是开发案例，不是盲测。</p><img src="fixed_rgb.jpg"></section>
<section><h2>2. 相同帧的三维手预测</h2><p>手检测框来自RGB。HaWoR用连续图像预测手表面，WiLoR用单帧预测；二者都不输出经验证的真实接触。作者裁剪对照更紧，只改变裁剪及匹配的框尺度输入，未训练模型，也未覆盖固定评测。</p><img src="hand_review/000075.jpg"><video controls src="hand_review/synchronized.mp4"></video><p>从左到右：原图、HaWoR统一裁剪、HaWoR作者裁剪、WiLoR统一裁剪。使用相同显示方法和假设相机。第75帧作者裁剪减轻尺寸偏大，指尖与遮挡区域仍不能确认。右手150帧都有输出不等于150帧正确。</p></section>
<section><h2>3. 物体定位与分割的失败</h2><p>文字提示为“a cylindrical container with a yellow lid.”。检测器给框，SAM根据框抠出可见像素，均为预测。六帧最高分规则在120帧选成纸盒、149帧选成另一瓶；分割自报高分也没排除身份错误。</p><img src="object_segmentation/segmentation.png"><p>中间三帧的缺口来自手遮挡，不代表物体缺损；末两行拒绝作为目标形状输入。</p></section>
<section><h2>4. 一次明确披露的人工身份校正</h2><p>第149帧人工从已有预测框选择架子上的完整罐子（原候选索引2），没有画新框或读取标注。此结果不计作自动跟踪成功。</p><img src="object_segmentation_reviewed/000149_comparison.png"></section>
<section><h2>5. 原始三维网格：生成成功不等于形状合格</h2><p>选第0帧未遮挡抠图，经公开预训练TripoSR恢复8051顶点、16024面。背面由模型推测，尺度不是米。正面相似，侧面偏扁；148条边界边，仅合并近重合顶点后仍120条。原文件未修补、未替换。</p><video controls src="mesh_frame0/mesh_turntable.mp4"></video><img src="geometry_audit/diagnostic.jpg"><p>主方向跨度1.107/0.700/0.497是预测形状描述，不是真实尺寸或准确率。拒绝作为可信接触和碰撞几何；没有靠封洞把形状误差藏起来。</p><p><a href="mesh_frame0/predicted_mesh.glb">原始GLB（仅检查用）</a> · <a href="mesh_frame0/report.json">模型与输入记录</a> · <a href="geometry_audit/report.json">几何检查</a></p></section>
<section><h2>6. 决策与尚未完成的环节</h2><p>没有新增手模型。现在应优先解决目标身份跨帧一致性、利用多帧RGB约束物体形状，再检验手物同坐标和接触的不确定性。只有门槛通过后才生成Robotiq夹爪目标；Isaac物理成功也不能替代前端几何准确性。</p><p>旧杯无界平移优化已发现退化，固定边界后26/37帧拒绝；杯把缺失也不允许把杯身近邻当真实抓杯把接触。<a href="../contact_hawor_v1/progress.html">旧杯失败与纠正记录</a></p><p><a href="delivery.json">交付核验</a> · <a href="../../HOT3D-MVP-EVAL-v1/delivery/index.html">固定评测</a></p></section></html>'''
    # The benchmark is a sibling within rgb_only.
    page=page.replace('../../HOT3D-MVP-EVAL-v1','../HOT3D-MVP-EVAL-v1')
    (ROOT/'index.html').write_text(page)
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for key,value in attrs:
                if key in ['href','src']:assert (ROOT/value).exists(),value
    Links().feed(page);print(json.dumps(status,indent=2))

if __name__=='__main__':main()
