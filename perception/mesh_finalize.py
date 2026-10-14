"""Audit and document completed mesh runs; never invent missing runs."""
from pathlib import Path
import json,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/rgb_only/hand_bench'
METHODS=['hamer','wilor','hamba','mobrecon','hawor']

def main():
 rows=[]
 for source in ['hot3d','egohos']:
  for method in METHODS:
   path=BASE/f'{method}_{source}_mesh_v1/report.json'
   if not path.exists():continue
   r=json.loads(path.read_text())
   if r.get('summary',{}).get('video_frames_verified')!=150:continue
   # Correct the historical empty-first-frame warmup flag without altering predictions or times.
   seen=False
   for frame in r['frames']:
    frame.pop('first_frame_includes_warmup',None)
    frame['contains_first_model_call']=bool(frame['mesh_forward_ms']) and not seen
    if frame['mesh_forward_ms']:seen=True
   r.pop('implementation_sha256',None)
   r['handedness_note']='MediaPipe predicted handedness used as reported on unmirrored RGB; labels may be wrong or flip across frames; no GT correction.'
   r['metric_note']='No GT accuracy. Per-hand timing summaries discard first actual model call, not first video frame.'
   r['audit_current_implementation_sha256']={n:hashlib.sha256((ROOT/'perception'/n).read_bytes()).hexdigest() for n in ['mesh_benchmark.py','mesh_adapters.py','hawor_benchmark.py']}
   if method=='mobrecon':
    r['target_optimization']='Camera translation optimized against this model own predicted 2D joints; no network training; no GT.'
    r['camera']='Assumed crop focal=500 px at 128 px crop, center at crop midpoint; full-frame camera derived from predicted box. No camera file read.'
   path.write_text(json.dumps(r,indent=2))
   rows.append((source,method,r['summary']['frames_with_mesh'],r['summary']['mesh_hands']))
 docs=ROOT/'docs/hand_mesh_five_methods_2026-09-17.md'
 lines=['# 五种 RGB 手网格方法的真实试运行','',
 '## 先理解当前做的是什么','',
 '普通彩色视频（RGB）→ 找出手的位置 → 各方法预测手表面 → 放回照片中显示。网格是由小三角形拼成的表面。当前还没有把手与物体统一到可靠的三维尺度，也没有验证接触或执行机器人动作。',
 '','五种方法都使用不同的作者公开训练权重。训练权重可以理解为程序已经学到的经验。本轮不训练或微调网络。合法 MANO 左右手模板来自用户上传的 `rl/mano_v1_2.zip`，完整性已核对，安装在 `tools/mano/`。',
 '', '## 方法与本轮实际版本','',
 '|名称|初学者应理解的作用|本轮实际运行与限制|','|---|---|---|',
 '|HaMeR|从单张手部照片预测三维表面，作为共同参照|官方网格网络；共用 MediaPipe 预测手框，非官方完整找人找手流程|',
 '|WiLoR|从照片恢复手，原版也提供找手功能|官方网格网络；本轮共用预测手框，未测试其原版检测器|',
 '|Hamba|用另一种内部计算方式处理手指间关系|官方权重；扫描计算改用作者数学参考函数，通过标量递推小测试；未对照专用编译组件，不作原版速度声明|',
 '|MobRecon|较轻量的三维手表面预测程序|官方 SpiralConv 版本；128 像素输入；用自身预测平面关节优化相机位置；无网络训练|',
 '|HaWoR|一起看连续图片，利用前后动作预测手|官方视频手模块；按预测左右手分轨，缺失处分段；每16帧处理，末段重复最后帧补齐；未运行相机运动与世界轨迹部分|',
 '', 'MediaPipe 是先前已运行的找手和骨架程序。本轮只拿它从 RGB 预测的手位置与左右手判断作为入口，因此五个方法的有输出比例主要由同一个入口决定。左右手判断可能错误，未用正确答案修正。前四种裁剪扩展2倍，HaWoR沿用官方1.2倍；输入分辨率也不同，不能解释为完全相同的网络精度实验。',
 '', '## 输入来源','',
 '- HOT3D 是头戴相机记录手与物体互动的视频资料集合。只用此前已固定的 clip-001889 前150张彩色图片；不读姿态、相机轨迹、标注框或物体网格。播放30帧/秒是沿用假设。',
 '- EgoHOS 是第一视角手物研究项目。本轮只用官方厨房示例视频的前150帧，播放约29.97帧/秒来自视频文件。其正式数据集与划分未经核实，不能当成已证实的第二独立测试集。',
 '- HaWoR 作者权重配置明确列出 HOT3D_TRAIN；具体片段是否出现在训练中未知。其他方法预训练交集未知。零样本在这里仅表示没有针对这段视频训练，不代表严格未见过。',
 '', '## 已完成并核对的视频','', '|来源|方法|有手表面的帧 / 150|手实例总数|','|---|---|---:|---:|']
 lines += [f'|{s}|{m}|{n}|{h}|' for s,m,n,h in rows]
 lines += ['', '## 怎么看可视化和指标','',
 '每个方法目录内 `continuous.mp4` 是原始连续顺序的视频；`*_viz.png` 顶部是原图/表面叠加，下方是局部原图/表面/侧视图。侧视图只是预测形状的另一观察角度，不是另一台相机拍到的真值。早期 HaMeR/WiLoR 侧视图取景有裁切，`review_centered/` 保存不改几何的居中修复版本。',
 '', '汇总页：`artifacts/rgb_only/hand_bench/five_mesh_hot3d_v1/index.html` 与 `five_mesh_egohos_v1/index.html`（仅在生成完成后可用）。其中包括五方法同步视频、原始分辨率重画的手部细节比较、输出时间图、CSV/JSON指标。手部案例为结果后选取，只用于教学，不参与输入裁剪和指标筛选。',
 '', '- 有输出帧数：程序生成过至少一只手，不说明那只手预测正确。',
 '- 最长连续全空段：连续多少帧所有手都无输出，不是某一只手追踪精度。',
 '- 中位耗时（P50）：一半调用比它快；P95：约95%调用不超过该值。首个实际模型调用已排除；不包含找手、读图、裁剪、绘图和视频编码。MobRecon调用含相机位置优化。HaWoR段耗时包含读图、裁剪和补齐帧，不能混排。部分作业可能共用显卡，速度仅作诊断。',
 '- 数据完整性：检查每个网格为778个顶点、所有坐标为有限数；这只是工程检查，不是三维精度。',
 '- 准确率、毫米级关节/表面误差、接触精度：未测；没有读取正确答案（GT）。',
 '', '## 已看到的失败','',
 'HOT3D第59帧握魔方的手没有进入找手入口，五方法都没有对应表面；第125帧的重复/重叠候选产生明显错位或多余手。HaWoR每侧最多一个候选因此实例数较少，这不是准确度改善证明。厨房拧瓶盖样例的手轮廓偏大，托住瓶子的手漏检。不能因为表面完整平滑就认为可以直接做接触控制。',
 '', '## 复现入口','', '```bash',
 'tools/hand_mesh_env/bin/python -m perception.mesh_benchmark --method hamer --source hot3d --limit 150 --output artifacts/rgb_only/hand_bench/NEW_RUN',
 '# method 还可选 wilor、hamba、mobrecon；source 还可选 egohos。禁止覆盖既有输出。',
 'tools/hand_mesh_env/bin/python -m perception.hawor_benchmark --source hot3d --limit 150 --output artifacts/rgb_only/hand_bench/NEW_HAWOR_RUN',
 'tools/hand_mesh_env/bin/python -m perception.mesh_comparison --source hot3d --output artifacts/rgb_only/hand_bench/five_mesh_hot3d_v1',
 '```', '', '所有推理输入有固定 RGB 清单及文件散列（文件内容指纹），每个报告保存模型权重散列、作者代码版本、相机假设与适配信息。原仿真环境未修改；专用环境 `tools/hand_mesh_env` 不用于运行仿真。']
 docs.write_text('\n'.join(lines)+'\n')
 print('Verified completed runs:',rows)
if __name__=='__main__':main()
