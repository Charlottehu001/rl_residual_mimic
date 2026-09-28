"""Validate locked HandFlow artifacts and publish a local teaching page; no GT."""
import json
import re
import subprocess
import imageio.v2 as imageio
import numpy as np
import torch
from perception.handflow_baseline import ROOT, REPO, SOURCE, OUT, sha, dump


def main():
    other=ROOT/'artifacts/rgb_only/handflow_baseline_f600_v1'
    manifest=json.loads((SOURCE/'rgb_manifest.json').read_text())
    checks=[]
    for directory in [OUT,other]:
        protocol=json.loads((directory/'protocol.json').read_text())
        lock=json.loads((directory/'prediction_lock.json').read_text())
        for filename,key in [('predictions.npz','predictions_sha256'),('protocol.json','protocol_sha256'),('frontend.pt','frontend_sha256')]:
            assert sha(directory/filename)==lock[key]
        assert sha(REPO/'weights/handflow_denoiser.pt')==protocol['checkpoint_sha256']
        assert sha(REPO/'weights/normalization_stats.npz')==protocol['stats_sha256']
        assert sha(SOURCE/'rgb_manifest.json')==protocol['source_manifest_sha256']
        assert protocol['annotation_inputs'] is False and protocol['training'] is False
        for row in protocol['frames']:
            assert re.fullmatch(r'\d{6}\.png',row['image'])
            assert sha(SOURCE/row['image'])==row['sha256']
        pred=np.load(directory/'predictions.npz',allow_pickle=False)
        assert pred['vertices'].shape==(150,778,3)
        assert np.isfinite(pred['vertices']).all() and (pred['vertices'][...,2]>0).all()
        assert pred['faces'].min()>=0 and pred['faces'].max()<778
        with imageio.get_reader(directory/'review/synchronized_30fps.mp4') as reader:
            assert abs(reader.get_meta_data()['fps']-manifest['playback_fps'])<1e-5
            count=sum(1 for _ in reader)
        assert count==150
        checks.append(dict(directory=str(directory.relative_to(ROOT)),locked_files_verified=True,
                           rgb_hashes_verified=150,weights_verified=True,finite_positive_depth=True,
                           decoded_frames=count,fps=30,detected_frames=int(pred['detected'].sum())))
    a=torch.load(OUT/'frontend.pt',weights_only=False,map_location='cpu')
    b=torch.load(other/'frontend.pt',weights_only=False,map_location='cpu')
    unchanged=[]
    for key in a:
        if key=='crop_intrinsics':continue
        if isinstance(a[key],torch.Tensor):assert torch.equal(a[key],b[key]),key
        else:assert a[key]==b[key],key
        unchanged.append(key)
    old_intr=np.load(OUT/'intrinsics.npy');new_intr=np.load(other/'intrinsics.npy')
    assert np.array_equal(old_intr[2:],new_intr[2:]) and np.all(new_intr[:2]==600)
    assert torch.equal(a['crop_intrinsics'][:,2:],b['crop_intrinsics'][:,2:])
    torch.testing.assert_close(a['crop_intrinsics'][:,:2]*torch.from_numpy(new_intr[:2]/old_intr[:2]),b['crop_intrinsics'][:,:2],rtol=0,atol=0)
    audit=dict(checks=checks,unchanged_frontend_fields=unchanged,camera_intervention_verified=True,
               gt_read=False,accuracy_improvement_verified=False,main_model='HaWoR retained',
               source_commit=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
               dependency_commit=subprocess.check_output(['git','-C',str(ROOT/'tools/handflow_manopth'),'rev-parse','HEAD'],text=True).strip(),
               adapter_sha256=sha(ROOT/'perception/handflow_baseline.py'),
               fps_correction='Old synchronized.mp4:25fps; final synchronized_30fps.mp4:source30fps')
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>HandFlow接入对照</title>
<style>body{max-width:1100px;margin:auto;padding:24px;background:#14202e;color:#eee;font:18px/1.7 sans-serif}a{color:#8bd9ff}img,video{width:100%}</style>
<h1>HandFlow已接入，尚未证明优于HaWoR</h1>
<p>目的：检查新手模型能否改善抓取所需的姿态。本轮不修改已完成的简化圆柱Isaac抓放，不将新手预测送给夹爪。</p>
<p>来源：HOT3D官方RGB预览P0002_016222d1的68–73秒，150帧，30帧/秒。此前人工选择任务，本轮固定全部帧和右手，未读取标注、标定或物体几何。</p>
<h2>原图→预测框→实际输入</h2><p>图像检测器找右手，HaMeR提取图像特征与预测二维点，HandFlow结合连续画面输出三维网格。没有训练。150/150有检测不是准确率；末帧右手已拿另一瓶，不是持续抓罐。</p><img src="input_crops.jpg">
<h2>原假设焦距1991.21：明显偏大</h2><p>焦距取图像对角线，是假设，不是标定。蓝色是预测网格；叠加不证明深度正确。</p><img src="review/000075.jpg"><video controls src="review/synchronized_30fps.mp4"></video>
<h2>作者默认焦距600：投影缩小，仍有偏差</h2><p>只改焦距和派生裁剪焦距，图像、框、二维点、特征和种子不变。HaWoR保留原假设相机；这不是统一相机的精度排名。不能把投影变小当三维准确度提升。</p><img src="../handflow_baseline_f600_v1/review/000075.jpg"><video controls src="../handflow_baseline_f600_v1/review/synchronized_30fps.mp4"></video>
<h2>决策与未完成项</h2><p>保留HaWoR主、WiLoR备，HandFlow作为候选。未做五段统一GT评分、世界轨迹、真实接触或新Isaac执行；预训练片段交集未知。不继续扫焦距挑最好看的结果。</p>
<p>两个最终视频均150帧、源速度30fps。最初25fps预览保留，不再作为标准播放入口。</p>
<p><a href="protocol.json">原协议</a> · <a href="../handflow_baseline_f600_v1/protocol.json">相机对照协议</a> · <a href="prediction_lock.json">预测锁</a> · <a href="delivery_audit.json">实际核验</a></p></html>'''
    dump(OUT/'delivery_audit.json',audit)
    for ref in re.findall(r'(?:src|href)="([^"]+)"',html):
        assert (OUT/ref).is_file(),ref
    (OUT/'index.html').write_text(html)
    print(json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':main()
