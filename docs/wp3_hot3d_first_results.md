# HOT3D 首批真实数据结果

已通过官方工具包指向的公开 Hugging Face 入口下载训练集 clips 001849–001858（10 段，每段 150 帧）。无须完整 VRS 下载注册。原始文件放在被 Git 忽略的 `tools/hot3d_data/`，派生视频/几何放在 `artifacts/hot3d/`，不重新发布数据。

## 已运行与复现

复用官方 `hand_tracking_toolkit` 的 UmeTrack `forward_kinematics` 和鱼眼相机 `world_to_window`，无新增模型训练、无额外依赖安装。输出是标注真值的三维恢复，不是 RGB 手姿态预测。

官方仓库版本：

- `facebookresearch/hot3d`: `146b34afef8c1a32adeef7e981c070109f225c87`
- `facebookresearch/hand_tracking_toolkit`: `950d64f7e8d2ba1fd38cd2ceede6608a8fa7f5aa`

```bash
PYTHONPATH=tools/hand_tracking_toolkit /home/jiajia/miniconda3/envs/isaaclab/bin/python scripts/inspect_hot3d_clip.py tools/hot3d_data/clip-001853.tar --output artifacts/hot3d/clip-001853
/home/jiajia/miniconda3/envs/isaaclab/bin/python scripts/plot_hot3d_object.py tools/hot3d_data/obj_000029.glb artifacts/hot3d/clip-001853/geometry.json --output artifacts/hot3d/eraser_geometry.png
```

每段输出 `rgb_hand_overlay.mp4`、`preview.png`、`geometry.json`、`manifest.json`。manifest 保存原始 tar 的 SHA256；几何记录保留秒时间戳、世界系米制手关键点和物体位姿。视频按时间戳推得约 30.005 fps，画面为原图/投影并排 1280×640。全部 10 个视频已重新解码，均为 150 帧。抽取首、中、末帧做了视觉检查，尚未量化投影误差。右手绿色，左手橙色；表面点显示包含被遮挡的真值点，不代表可见像素分割。

## 初筛（依据三帧预览，非完整逐帧动作标注）

| clip | 观察 | 判断 |
|---|---|---|
| 001849–001851 | 键盘操作、双手搬动 | 不用作单手夹爪 MVP |
| 001852 | 单手持板擦擦白板 | 几何诊断可用；动作超出首个抓放任务 |
| 001853 | 板擦持握/放回、随后杯状笔筒与细物体交互 | 板擦子段候选；未覆盖完整接近抓取 |
| 001854–001855 | 多物体操作并转向键盘 | 整段不合适，须裁剪再评估 |
| 001856–001858 | 手机、细物体与多手操作 | 暂不选，未发现干净的完整抓放 |

当前没有把任何整段宣布为 MVP-001。下一步需加密采样并寻找含接近、抓取、搬运、释放的连续片段。

## 物体检查

官方 `object_models_eval/obj_000029.glb` 对应 whiteboard_eraser。模型包围盒轴向尺寸为 0.0677007、0.0365056、0.147270 m，4324 个顶点，非封闭。两个短方向在 85 mm 开口以内只是必要条件，不是夹爪可执行性的证明。后续采用最近三角表面距离，避免对非封闭 mesh 直接做可靠内外判定。接触点成对法向、闭合方向、TCP 朝向、机器人可达性和碰撞仍待验证。

`eraser_geometry.png` 显示实际网格和 clip-001853 中标注的物体世界系位移。这是模型读取与轨迹读取的证据，尚未导入 Isaac，也未完成真实视频预测重建、接触提取或机器人抓取。

## 研究依据

- [官方 HOT3D-Clips 文档](https://github.com/facebookresearch/hot3d/tree/main/hot3d/clips)：训练片段提供几何真值，测试片段有隐藏标注，故这里使用训练集建立可诊断基线。
- [官方数据入口](https://huggingface.co/datasets/bop-benchmark/hot3d)：按单个 tar 与单个 GLB 获取，避免下载全量。
- [官方手追踪工具包](https://github.com/facebookresearch/hand_tracking_toolkit)：复用手部前向运动学与鱼眼投影，减少自行实现坐标变换的错误。

该选择依据可用标注、可复现实现和当前两指夹爪需求，不宣称 HOT3D 是绝对最热门数据集或此基线是 SOTA。
