# LEVEL2-HOCAP-v1：二级测试集冻结记录（2026-11-13）

> 服务：章程 RQ-U（未见物体成功率）的最终验收；章程 §8 “二级测试 = 另一个带物体标注的第一人称数据集”。
> 用户 2026-11-13 同意：HOT3D 18 个物体全部转为开发池，模块优化只在开发池上做；新数据集在优化开始前冻结，优化结束后只跑一次。

## 1. 数据集

- **HO-Cap**（Wang et al., “HO-Cap: A Capture System and Dataset for 3D Reconstruction and Pose Tracking of Hand-Object Interaction”, arXiv 2406.06843, 2024）。
  第一视角 = HoloLens 2 PV 相机 1280×720；另有 8 台 RealSense（不使用）。数据 CC BY 4.0；工具代码 GPL-3.0（只读，未运行）。
- 选择理由（调研对比 ADT / OakInk2 / HOI4D 等）：有专门的单手抓放任务；物体无动捕标记，RGB 外观与仿真网格一致；
  64 个物体与 HOT3D 无同名物；HaWoR 训练集（HOT3D、ARCTIC、DexYCB、HO3D）不含 HO-Cap。SAM 3D / ForeHOI / GraspGenX 的训练数据是否含 HO-Cap 未核实。
- 本地：`~/repos/datasets_ext/hocap_data`（与本仓库并列）。工具仓库 `~/repos/datasets_ext/hocap_toolkit` commit 576c63ebf3b84dfec8744ba0f021234213bf0dab。

| 文件 | SHA256 |
|---|---|
| models.zip | ff2149d5e3fbc62fe2ca0eea28b2dbba4f2a650312d0094b0ac8e3dba4b7071e |
| poses.zip | 11c56cf1566c0769723c8f0126344d17ea1e29436fc5b9663a0e2b6f48296f69 |
| calibration.zip | 91924c0b132cfa2086882faf60b93b25df58ef2c8ecb0d9502def279d699304c |
| meta_all.json（64 个 meta.yaml，`scripts/hocap_remote_meta.py` 以 HTTP 范围请求只读取 meta，未下载任何图像） | 4a685015a89d80b819dce80a33918e01d013aea1b84d58e4f0cdd320bc792f13 |

## 2. 冻结内容（只用 GT 网格尺寸、元数据和 GT 运动，未打开任何 HO-Cap 图像）

- 规则与脚本：`scripts/select_hocap_level2.py`（SHA256 3933d8ea9fbc6b80f1fc44bac83eb6f744fee2975ce00dbcecffc610c80dca01），
  与 HOT3D 留出集同一套：尺寸规则（最短边 ≥30 mm、次短边 <80 mm）→ 单手录制 → 静止→移动 ≥15 cm→静止、期间无其他物体移动 → 路径最短优先，每物体一段；
  窗口 [move_start−30, move_end+60]；提示 `a <物体描述>.`。
- 结果：`artifacts/level2_hocap/test_choice.json`（SHA256 e23739c74bcef776e0012ee3664f4e79d0fa0bc4671dc80fd6ba1bf1652b1f14）。
  64 个物体中 15 个过尺寸规则，其中 2 个（dandruff_shampoo、chocolate_bar）没有合格单手片段，**测试集 13 个物体**：

| 物体 | 录制 | 手 | 窗口（帧） | 提示 |
|---|---|---|---|---|
| G05_2 body_lotion | subject_2/20231022_201316 | 右 | 658–819 | a body lotion. |
| G06_2 pumpkin_creamer | subject_6/20231025_111357 | 右 | 270–452 | a pumpkin creamer. |
| G06_4 dish_brush | subject_2/20231022_201942 | 左 | 1024–1207 | a dish brush. |
| G09_3 toothpaste_box | subject_9/20231027_123725 | 右 | 417–549 | a toothpaste box. |
| G10_2 gel_toothpaste | subject_3/20231024_155008 | 右 | 861–985 | a gel toothpaste. |
| G11_1 coconut_water | subject_9/20231027_124057 | 右 | 327–452 | a coconut water. |
| G11_2 baby_powder | subject_9/20231027_124057 | 右 | 705–841 | a baby powder. |
| G15_3 cooking_spray | subject_1/20231025_165807 | 左 | 676–797 | a cooking spray. |
| G16_2 laundry_detergent | subject_4/20231026_163223 | 右 | 324–483 | a laundry detergent. |
| G16_3 small_coconut_water | subject_3/20231024_161209 | 右 | 687–830 | a small coconut water. |
| G16_4 fabric_softener_sheets | subject_4/20231026_163223 | 右 | 485–611 | a fabric softener sheets. |
| G19_3 deodorant | subject_1/20231025_170959 | 右 | 485–612 | a deodorant. |
| G20_4 dog_toy_bone | subject_3/20231024_162327 | 右 | 14–142 | a dog toy bone. |

- 提示由规则机械生成，语法不通处（fabric softener sheets）不手改。G06_2 的片段来自 task 3（功能性使用）录制，规则不按任务类型过滤，照收。

## 3. 使用规则（到最终评估前一直有效）

1. 在“优化后链路”冻结前，**不对这 13 个物体的录制运行任何感知、名义生成或仿真**，也不看其 RGB。
2. HoloLens 适配（读帧、内参、去畸变、相机位姿格式）只允许在**非测试**的 HO-Cap 录制上调试：未过尺寸规则的物体或双手录制，
   且只做基础设施检查，不用其成功率挑方法。
3. 最终评估：优化后链路（模块 A–F + 残差/U 流程）先打 tag 冻结，然后 13 物体各跑一次，与开发物体相同的扰动、种子（0–3 × 64）、判据；
   仿真物体用 HO-Cap 网格。理想感知臂（GT 运动）与纯 RGB 臂分开报告。所有失败如实记录，不换片段、不改提示、不改阈值。
4. HOT3D 上的旧正式结论（M4、u-pipeline-v1）不变；HOT3D 上的新结果一律标为开发池结果。
