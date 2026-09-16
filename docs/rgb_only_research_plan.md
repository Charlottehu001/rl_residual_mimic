# RGB-only 零样本手物重建：纠偏与方法选择

核查日期：2026-09-16。用户目标是从第一视角 RGB 零样本提取物体初始网格、6D 位姿、手网格／姿态和接触，而不是读取这些量的标注。旧 GT 教学与抓放记录保留但不计入主线成果。本文件是方法取舍和实施记录，不宣称新算法或 SOTA 已经成立。

## 输入契约与零样本含义

- 允许公开预训练模型；本项目不对目标示范训练／微调权重。几何变量优化必须说明，目标序列神经场拟合不是这里默认的前馈零样本设定。
- 禁止 GT 手／物姿态、框、掩码、网格、接触、相机世界轨迹和已知物体大小进入推理，包括它们派生出的旧裁剪／参考。相机内参默认不读；需要时另行披露估计／假设。
- GT 评估独立且默认关闭，须用户另行同意。预训练数据是否覆盖当前片段未知；只证明没有目标微调，不证明严格训练集无重叠。
- HOT3D 可以作为 RGB 来源，数据集含 GT 本身不是泄漏；实际读取 GT 才违背协议。当前片段我们已经看过，必须标为熟悉的开发样例，未来需另选未用于调试的 RGB 测试集。
- 单目尺度和隐藏表面不可唯一观测。输出归一化尺度／尺度假设与不确定性，不偷偷用魔方实际尺寸。鱼眼输入也不能直接当已标定针孔图像。

## 1. 初始物体网格有哪些可用路线？

这里把 primitive mesh 理解为可进入后续位姿／接触推理的初始几何，而非必然限制为方盒。若采用长方体、圆柱、超二次曲面拟合，必须标明形状先验；不能因已知目标是魔方就直接生成已知尺寸的完美盒子并称之为 RGB 提取。

| 方法 | 输入／输出 | 本项目判断 |
|---|---|---|
| [TripoSR](https://github.com/VAST-AI-Research/TripoSR) | 单张物体图 → 三维网格；官方默认约 6 GB 显存 | 首个轻量基线。先从 RGB 预测目标与可见掩码；背面补全来自先验，尺度不是实测。适合先看失败是什么，不是当前最强方法的断言。 |
| [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) | 图像与物体 mask → 几何／纹理／布局 | 更贴近自然场景重建；[官方安装说明](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md)要求至少 32 GB 显存和权重授权，当前 16 GB 卡不直接满足。不能保证遮挡后的接触表面正确。 |
| [ForeHOI](https://github.com/Tao-11-chen/ForeHOI) | 单目手物视频 → 物体重建及位姿流程 | 更贴近我们的手遮挡问题，列为主要多帧对照候选。官方演示用手／物点击提示、SAM2、预测深度与 FoundationPose；必须改成离屏入口并审计全部输入，不能直接运行带 GT 的评测路径。尚未本地验证资源需求。 |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | 图像 → 高质量三维资产 | 适合作高质量生成对照；官方至少 24 GB 显存，不是当前默认本地路线。生成漂亮资产不等于保留真实接触几何。 |

关键可视化：原图、预测框、可见掩码、带遮挡缺口的重建输入、预测网格多视图。可见 mask 的缺口不可误当成物体真实缺口；后续需分别比较低遮挡单帧与多帧补全。

## 2. 物体 6D 位姿

6D 是三个平移自由度与三个旋转自由度；必须说明相对哪台相机／参考帧，以及平移的尺度。

- [MegaPose](https://github.com/megapose6d/megapose6d)：官方支持 RGB（深度可选），但需要相机内参、物体网格和框。选择其 RGB 分支作为候选，只允许输入本项目从 RGB 预测的网格和框。重建误差会传递到位姿，归一化网格只能给出对应尺度下的平移。
- [FoundationPose](https://github.com/NVlabs/FoundationPose)：不能把常规 RGB-D／已知模型流程冒称原生纯 RGB 无模型。可以组合 RGB 预测深度与重建网格，但这是组合管线，有深度尺度误差；ForeHOI 的演示采用这一方向。
- 几何对照：RGB 特征匹配／PnP 或渲染轮廓匹配，仅在已有预测三维几何、可用内参和足够对应时成立；物体对称、鱼眼畸变及遮挡都会造成多解。头戴相机也在运动，不能把相机系物体轨迹直接当机器人世界轨迹。

关键可视化：预测网格投影回原视频、轮廓错位、坐标轴、多个姿态假设及时间连续性。不能拿 GT 位姿对齐后再展示“预测”。

## 3. 手网格与手姿态

- [HaMeR](https://github.com/geopavlakos/hamer)：预训练 RGB 手网格恢复基线，有官方推理和网格导出。手框必须预测；不能导入官方标注手。需合法获取 MANO 模型，不代替用户注册／接受其条款。
- [WiLoR](https://github.com/rolpotamias/WiLoR)：整合手定位与重建，是另一可复用候选；官方说明包含 MANO 获取要求及单独模型许可，需逐项遵循。
- MANO 是通用参数化手模型，不等同于某个样本的 GT 手姿态；可合法作为预训练方法的模型先验。但预测的手大小／相机平移不是实测尺度，也不能未经对齐直接与物体网格算毫米距离。

关键可视化：左右手定位、关键点／网格原图叠加、侧视图、遮挡帧的抖动。必须检查手与物体是否真的在同一相机坐标与尺度中。

## 4. 接触区域／点

- 第一基线：对已对齐的**预测**手物网格计算表面近接、法向关系和时序持续性，输出区域及置信／不确定性，而不是直接把 5 mm 阈值当真接触。未知尺度时不宣称可靠毫米接触。
- [ContactOpt](https://github.com/facebookresearch/ContactOpt)：输入手物网格，利用预训练接触模型与可微接触优化手姿态；不是 RGB 接触检测器，不负责物体网格恢复。可作为几何优化对照，必须记录优化变量、初始化来源和 MANO 参数格式。
- 二维手物重叠／接触状态检测只作为辅助线索，不能输出可靠三维物体表面接触点或力。我们先恢复预测几何再讨论接触，避免把先验近接画成真值。

关键可视化：RGB 上的接触概率区域、三维双方最近表面、遮挡与穿透警告、时间一致性。不要只给一个“漂亮且确定”的点。

## 本轮已经运行的部分

1. `perception/rgb_input.py` 仅允许读取 tar 中 `NNNNNN.image_214-1.jpg`，独立目录输出六个均匀样本。两项测试覆盖禁止标注／网格／路径穿越／其他相机流和符号链接。这是工程输入契约，不是 OS 安全沙箱。
2. `perception/grounded_object.py`：Grounding DINO tiny 冻结权重，文字提示 `a rubik's cube.`，CPU 推理。六帧均有一个预测框，视觉检查对准魔方；分数约 0.725–0.806，不是测得准确率。模型 revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`。
3. `perception/segment_object.py`：SAM ViT-B 仅使用上一步最高分预测框，不用 GT／手工 mask。输出掩码、透明图及六组放大对照。第 30、60 帧的可见掩码缺口来自手遮挡；必须保留这类失败／歧义。
4. `perception/reconstruct_object.py`：TripoSR 冻结权重，从第一帧预测 RGBA 生成网格与真实离屏渲染，输出 `artifacts/rgb_only/mesh_v1/`。CPU 推理及提取约 9.13 秒，11,556 顶点、23,024 三角面，非封闭；尺寸仅为归一化单位。六视图与 36 帧 / 12 fps 视频已检查并展示：偏薄、表面不规则、纹理模糊，不能当可靠接触几何。旋转展示不是视频位姿恢复。模型 revision `5b521936b01fbe1890f6f9baed0254ab6351c04a`，官方代码 commit `107cefdc244c39106fa830359024f6a2f1c78871`。

图像与各模型 revision／输入散列／提示记录在 `artifacts/rgb_only/input_v1/`、`grounded_v1/`、`segmented_v1/`。下载仅为模型权重，未上传视频。未对目标训练／微调。没有宣称 6D 位姿、手恢复或接触已经跑通。

## 研究贡献应怎样建立

复用 Grounding DINO、SAM、TripoSR 等是基线，不是贡献。可检验的候选研究问题是：在纯 RGB 遮挡与尺度不确定条件下，多帧手物一致性及接触不确定性是否能减少错误重定向？至少需要单帧／多帧、无接触约束／有约束、有无不确定性筛选的对照，以及未用于开发的示范。必须先检查相关研究与输入条件，再决定创新点；现在不承诺新颖性或 SOTA。

## 复现当前感知入口

### 网格重建独立环境

`rgb_perception` 从 `isaaclab` 离线克隆，用于隔离 TripoSR 的旧 Transformers 依赖；不要用它运行 Isaac。实际版本：Python 3.11、torch 2.7.0+cpu、torchvision 0.22.0+cpu、transformers 4.35.0、einops 0.7.0、rembg 2.0.59、numpy 1.26.0、trimesh 4.5.1、imageio 2.37.0、matplotlib 3.10.3。

安装失败记录：torchmcubes 的隔离构建看不到 torch；关闭构建隔离后 CUDA 版 torch 又要求本机 CUDA 编译工具。仅在新环境改用 CPU torch 后成功，官方 torchmcubes 源码固定为 `879926d0ef58e6ce0ac2630fdecb5e53af7ed3ff`，以 `--no-build-isolation --no-deps` 安装。rembg 间接导入 Numba 时与 coverage 7.4.4 冲突，在新环境升级到 7.16.1 后通过；这不满足克隆残留 Isaac 包的 coverage 约束，因此该环境只能用于感知。原 `isaaclab` 的 torch 2.7.0+cu128 / transformers 5.17.0 已复查保持不变。

重建命令（输出目录须不存在）：

```bash
/home/jiajia/miniconda3/envs/rgb_perception/bin/python -u -m perception.reconstruct_object --segmentation artifacts/rgb_only/segmented_v1 --output artifacts/rgb_only/mesh_v1 --device cpu
```

脚本固定选取均匀采样结果中的第一帧，不参考 GT 接触帧；官方默认密度阈值 25、等值面分辨率 96。网格单位为归一化单位，背面是预训练先验补全。

### RGB 输入、检测与分割

```bash
/home/jiajia/miniconda3/envs/isaaclab/bin/python -m unittest discover -s tests -p test_rgb_input.py -v
# 下面输出目录必须不存在，避免覆盖实验。
/home/jiajia/miniconda3/envs/isaaclab/bin/python -m perception.rgb_input --archive tools/hot3d_data/clip-001889.tar --output artifacts/rgb_only/input_v1
/home/jiajia/miniconda3/envs/isaaclab/bin/python -m perception.grounded_object --input artifacts/rgb_only/input_v1 --output artifacts/rgb_only/grounded_v1 --device cpu
/home/jiajia/miniconda3/envs/isaaclab/bin/python -m perception.segment_object --input artifacts/rgb_only/input_v1 --detections artifacts/rgb_only/grounded_v1 --output artifacts/rgb_only/segmented_v1
```
