# 第一视角 RGB 手部恢复：五网格方法与首轮诊断

## 项目位置与教学目标

项目主线是：RGB 视频 → 预测物体几何与位姿、预测手表面与姿态 → 手物坐标／尺度统一 → 接触区域与不确定性 → 平行夹爪映射 → 仿真验证。当前只在**手部感知选型**，尚未走到接触或机器人执行。

用户最新要求为五种手网格方法，MediaPipe 和 RTMPose 仅为检测／骨架辅助对照，绝不计入五个网格方法完成数。第一轮运行这些对照是为了发现第一视角手定位是否可靠，不能代替网格测试。

## 五个网格候选：为什么选，缺什么

这是一组有公开实现、覆盖不同技术路线的候选，不是 2026 年全任务前五名断言。单帧方法可逐帧用于视频，但不会自动拥有时序一致性。

| 方法 | 研究依据与作用 | 推理约束与当前状态 |
|---|---|---|
| [HaMeR，CVPR 2024](https://github.com/geopavlakos/hamer) | Transformer 单帧手网格基线；广泛被后续方法复用，适合作共同参照 | 需预测手框／左右手与 MANO_RIGHT.pkl；当前未运行网格 |
| [WiLoR，CVPR 2025](https://github.com/rolpotamias/WiLoR) | 手定位与网格恢复，直接针对野外整图推理 | 需检测器、网格权重及 MANO_RIGHT.pkl；模型与依赖各有许可；当前未运行网格 |
| [HaWoR，CVPR 2025](https://github.com/ThunderVVV/HaWoR) | 第一视角视频的世界系手运动；用于检验连续帧是否优于孤立帧 | 需左右 MANO、视频模型、DROID-SLAM／Metric3D 等；官方 demo 即使 cam 模式也执行 SLAM，必须审计预测相机与尺度假设；当前未运行网格 |
| [Hamba，NeurIPS 2024](https://github.com/humansensinglab/Hamba) | 图引导 Mamba；与 Transformer 作结构对照，作者报告发布时的强基准成绩 | 需 MANO_RIGHT.pkl、Mamba／selective-scan 扩展，实际显存与兼容性未测；当前未运行网格 |
| [MobRecon，CVPR 2022](https://github.com/SeanChenxy/HandMesh) | 轻量网格方法，补充效率维度；不是最新 SOTA 断言 | 官方明确要求接受 MANO 许可并提供模型；另有图网格依赖，当前未运行网格 |

项目目录及已检查 Conda 环境内没有 MANO_RIGHT.pkl／MANO_LEFT.pkl。五项共同前置条件未满足，不能声称五方法已测完。需要用户从 [MANO 官方网站](https://mano.is.tue.mpg.de/) 合法获取模型并提供服务器路径；不下载未经授权再分发的副本，不代替用户注册或接受许可。通用 MANO 模型是形状先验，不是当前视频的 GT，合法取得后可按 RGB-only 协议使用。

## 数据与公平性

- HOT3D：旧开发片段 clip-001889，但新入口只解码 RGB；抽样版六帧固定为 0、30、60、90、120、149。它不是未见测试集。
- [EgoHOS 官方示例图](https://github.com/owenzlz/EgoHOS/blob/main/download_testimages.sh)：仅解码 `testimages/images/` 下全部 20 张 RGB；同一包的已有预测与标签完全不读取。来源包含 Ego4D 六张、EPIC 两张及其他场景，按文件名保留来源，不能把同一示例集合重复当多个独立验证集。
- [EgoHOS 官方示例视频](https://github.com/owenzlz/EgoHOS/blob/main/download_testvideos.sh)：固定首个 `testvideo1_short.mp4` 的前 150 帧，基础数据集与 split 未经证实，仅称“官方示例视频”。不是论文级的第二独立数据集验证。
- EgoHands 官方旧下载地址跳转主页，新域名候选地址 404，本轮没有取得该数据集，不伪称已测试。
- 预训练与这些来源是否重叠未知。零样本仅指无目标序列训练／微调，不代表严格训练集无交集。
- 每方法用自己的预测检测器，不共享 GT 框。这是端到端管线诊断，不能解释为纯姿态回归器排名。

## 已有静态辅助结果（非网格）

| 方法／样本 | 有输出图数 | 预测手总数 | CPU 推理中位耗时 |
|---|---:|---:|---:|
| MediaPipe／HOT3D 六帧 | 3/6 | 4 | 11.06 ms |
| RTMDet + RTMPose／HOT3D 六帧 | 5/6 | 7 | 17.25 ms |
| MediaPipe／EgoHOS 示例 20 图 | 12/20 | 17 | 11.14 ms |
| RTMDet + RTMPose／EgoHOS 示例 20 图 | 16/20 | 23 | 17.87 ms |

**这些不是准确率／召回率。** 没有读取 GT，也没有计算 MPJPE、MPVPE、PCK 或 IoU。预测数量可能包含误检；少量或不完整骨架也算模型产生了输出。

可视化观察：HOT3D 第 60 帧两种方法均未恢复拿魔方的手，RTMPose 只输出拿手机的手。EgoHOS 读书样例中 RTMPose 比 MediaPipe 多输出一只手，但其手指不完整。戴手套样例两种均无输出。厨房握物样例的 RTMPose 仅少量关键点超过显示阈值，不能因“检出”就称姿态可用。

指标定义：耗时测量模型调用（包含内部检测与预处理），排除权重加载、一次预热、磁盘读取及 PNG/MP4 编码。RTMPose 使用四个 ONNX 推理线程，MediaPipe 使用其默认 CPU 执行配置；两者线程预算不完全相同。图中五种颜色代表手指而不是置信度。

## 如何看结果

### 已完成连续视频的实测指标

两段分别 150 帧，共 300 帧。HOT3D 六张静态样本与其连续视频重叠，不能额外计入独立样本总数。两种管线都是逐帧独立预测，未使用视频滤波或补全。

| 视频／方法 | 有输出帧 | 零输出帧 | 至少两手的帧 | 最长全空段 | 推理 P50 / P95 |
|---|---:|---:|---:|---:|---:|
| HOT3D／MediaPipe | 90/150 | 60 | 6 | 15 帧 | 11.04 / 14.42 ms |
| HOT3D／RTMPose | 122/150 | 28 | 30 | 13 帧 | 17.44 / 26.50 ms |
| 厨房示例／MediaPipe | 78/150 | 72 | 0 | 22 帧 | 9.88 / 13.43 ms |
| 厨房示例／RTMPose | 105/150 | 45 | 16 | 15 帧 | 12.45 / 20.50 ms |

P50 是中位数，P95 是约 95% 帧耗时不超过的数值。零输出段是所有手都无输出，不是某只手的身份追踪中断长度。没有检测到手时少做姿态推理，耗时会偏低；因此不能用这些速度直接宣称部署性能优劣。输出数量变化也不等于抖动误差，可能包括真运动、遮挡、重复或误检。

可视化：

- [HOT3D 同屏连续对比＋固定画面裁剪](../artifacts/rgb_only/hand_bench/compare_hot3d_video_v1/comparison.mp4)
- [HOT3D 数量／耗时曲线](../artifacts/rgb_only/hand_bench/compare_hot3d_video_v1/metrics.png)
- [厨房同屏连续对比](../artifacts/rgb_only/hand_bench/compare_egohos_video_v1/comparison.mp4)
- [厨房数量／耗时曲线](../artifacts/rgb_only/hand_bench/compare_egohos_video_v1/metrics.png)
- [逐手局部失败放大](../artifacts/rgb_only/hand_bench/lessons_v1/failure_closeups.png)：后验选图用于解释，不用于指标筛选；ROI 仅显示用，未输入模型。
- 各 compare 目录内的 metrics.csv / metrics.json 保存实际数值，各方法目录的 report.json 保存逐帧完整关键点、输入散列、模型散列、阈值和耗时。

两个对比视频各解码验证 150 帧。没有生成／替换手网格；准确率、MPJPE、MPVPE 均为未测，不补造数字。

### 复现入口

```bash
# 已存在的输入目录不覆盖；新实验请使用新的输出目录。
tools/hand_bench_env/bin/python -m perception.hand_video_input --source hot3d --archive tools/hot3d_data/clip-001889.tar --output artifacts/rgb_only/hand_bench/hot3d_video_input_v1
tools/hand_bench_env/bin/python -m perception.hand_video_input --source egohos_demo --archive tools/egohos_testvideos.zip --output artifacts/rgb_only/hand_bench/egohos_video_input_v1
tools/hand_bench_env/bin/python -m perception.hand_benchmark --method mediapipe --input artifacts/rgb_only/hand_bench/hot3d_video_input_v1 --output artifacts/rgb_only/hand_bench/mediapipe_hot3d_video_v1
tools/hand_bench_env/bin/python -m perception.hand_benchmark --method rtmpose --input artifacts/rgb_only/hand_bench/hot3d_video_input_v1 --output artifacts/rgb_only/hand_bench/rtmpose_hot3d_video_v1
# 厨房实验使用 egohos_video_input_v1 及独立输出目录。
tools/hand_bench_env/bin/python -m perception.hand_bench_compare --input artifacts/rgb_only/hand_bench/hot3d_video_input_v1 --a artifacts/rgb_only/hand_bench/mediapipe_hot3d_video_v1 --b artifacts/rgb_only/hand_bench/rtmpose_hot3d_video_v1 --output artifacts/rgb_only/hand_bench/compare_hot3d_video_v1
tools/hand_bench_env/bin/python -m perception.hand_bench_lessons
tools/hand_bench_env/bin/python -m unittest discover -s tests -p 'test_hand_bench.py' -v
```

本轮四项新测试覆盖禁止掩码／标签／越界路径、读取 RGB、拒绝 GT 清单、零检测不执行整图姿态 fallback，以及全空段统计；原有两项 RGB tar 测试继续通过。测试是工程边界验证，不是感知精度验收。

- 静态结果位于 `artifacts/rgb_only/hand_bench/{mediapipe,rtmpose}_{hot3d,egohos}_v1/`：每帧左右原图对比、overview.png、review.mp4、完整 report.json。
- 静态 review.mp4 是每张停留一秒的浏览视频，不是原始连续运动。连续输入／结果需由独立 sequence_contiguous 字段标识。
- MediaPipe 的三维坐标属于预测的手局部几何；即使 API 使用米单位，也不是经测量验证的物理尺度，不能直接与归一化物体网格算毫米接触。
- RTMPose-Hand 输出二维点，没有深度和表面。它不能直接产生手网格或三维接触点。
- 对接触任务更重要的是目标物体旁的手是否稳定可见，而非画面中任意一只手有结果。

## 环境与已修复问题

`tools/hand_bench_env` 是基于 Conda `rgb_perception` 的隔离 venv，继承基础依赖但安装写入仅在 venv；不用于 Isaac。固定 mediapipe 0.10.32、rtmlib 0.0.13、numpy 1.26.4、opencv 4.11.0.86。RTMLib 0.0.14 要求 numpy>=2.3.4，因此退回兼容版本。原环境未改动。

MediaPipe 为官方 float16/1 手部模型，独立 IMAGE 模式、最多四手、检测／存在阈值均 0.5；RTMDet 手检测阈值 0.3，RTMPose 点显示阈值 0.43。全部阈值在看结果前固定，没有按图调参。RTMLib 默认在零检测时对整图预测一个手，本适配器显式关闭该 fallback，保留真正无检测状态。

服务器 urllib 下载出现截断，旧 RTMLib 未校验后解压失败；适配器改用 curl 完整传输检查和 ZIP CRC 验证，仅取 end2end.onnx，不加载包内示例图片。模型及输入 SHA256 保存在 report.json。MediaPipe 首轮解释器退出时出现析构警告，后续显式 close 修复，不改变预测。

## 下一验收门槛

当前网格实测数为 **0/5**。合法 MANO 到位后，逐方法运行同一冻结 RGB 样本，分别交付原图网格投影、手部局部放大、侧视图、连续视频、检测中断和耗时；再决定扩大到 2–3 个独立 ego 数据集。需要准确度指标时，另获许可建立隔离评估入口，GT 不得回流推理、裁剪或参数选择。
