# 模块 H 讲义：二级测试集——为什么选 HO-Cap，怎么挑、怎么冻结

> 对应章程 RQ-U（只在开发物体上调好的整条链路，在没见过的物体上成功率多少）。冻结记录 `docs/freeze/LEVEL2-HOCAP-v1.md`，
> 挑选脚本 `scripts/select_hocap_level2.py`，结果 `artifacts/level2_hocap/test_choice.json`，git 标签 `level2-hocap-v1`。

## 1. 为什么需要新数据集（科学方法上的原因）

- **开发集 / 测试集分离**是机器学习评估的基本规则：凡是被用来**做决定**（选方法、调参数、改规则）的数据，在它上面测出的分数都会偏高，
  因为方法已经“适应”了它。这叫**数据泄漏**或“对测试集过拟合”。
- 我们 HOT3D 的 18 个可用物体结果全部看过；模块优化又必须盯着失败物体改。所以新的最终数字必须来自**改方法时完全没看过的物体**。
- 额外收益：换一个数据集 = 换相机、换场景、换拍摄的人，能检验方法是不是只适应了 HOT3D（**跨数据集泛化**）。

## 2. 候选数据集对比（2026-11-13 调研，只看一手来源）

| 数据集 | 第一视角 RGB | 物体网格 | 逐帧 6D 位姿 | 单手抓放 | 许可 | 结论 |
|---|---|---|---|---|---|---|
| **HO-Cap** [论文](https://arxiv.org/abs/2406.06843) · [项目页](https://irvlutd.github.io/HOCap/) · [代码](https://github.com/IRVLUTD/HO-Cap) | HoloLens 2 头显，1280×720 | 64 个，带纹理、封闭 | 有 | 有专门的抓放任务 | CC BY 4.0，免注册 | **选用** |
| Aria Digital Twin [论文](https://arxiv.org/abs/2306.06362) · [页面](https://www.projectaria.com/datasets/adt/) | Aria（和 HOT3D 同一种相机） | 398 个，5 mm 精度 | 动捕 | 日常活动，不是专门抓放 | 非商业，禁再分发，需邮箱登记 | 备选；部分物体与 HOT3D 同名，要剔除 |
| OakInk2 [项目页](https://oakink.net/v2/) | 有 | 75 个 | 有 | 以双手复杂任务为主 | CC BY-SA 4.0 | 物体上贴了动捕反光标记，RGB 和仿真网格外观不一致 |
| HOI4D [论文](https://arxiv.org/abs/2203.01577) · [页面](https://hoi4d.github.io/) | 头盔相机，15 fps | 800 个 | 每 10 帧人工标再插值 | 有 | CC BY-NC 4.0 | 位姿精度较低，物体有贴纸 |
| ARCTIC / TACO / H2O | 有 | 有 | 有 | 双手、铰接或工具使用 | — | 排除 |
| DexYCB / HO-3D | **第三人称** | YCB | 有 | — | — | HaWoR 训练用过，排除 |

**HO-Cap 的关键优点。**
1. 物体**没有动捕标记**（用 RealSense 多视角 RGB-D + BundleSDF 重建），视频里看到的物体和仿真里的网格外观一致。
2. 64 个物体是网购家居品，和 HOT3D **没有同名物体**。
3. 我们的手模型 HaWoR 训练用的是 HOT3D、ARCTIC、DexYCB、HO3D（[HaWoR 论文](https://arxiv.org/abs/2501.02973)），**不含 HO-Cap**。
   SAM 3D、ForeHOI、GraspGenX 的训练数据是否包含 HO-Cap 未核实，最终论文需写明。
4. 许可最宽松，下载不需要等审批。

**风险（要在论文里写的局限）。**
- 换成 HoloLens 相机 = 新的相机域。这对 RQ-U 是更难的考验，但如果失败，要能分清是“相机域不适配”还是“方法不行”。
- 网格由 RGB-D 重建，不如 HOT3D 的扫描仪精细。
- 每个场景 4 个物体，有干扰物。

## 3. 怎么挑物体和片段（全部自动，规则与 HOT3D 测试集一致）

只用了：物体网格尺寸、录制元数据（几只手、哪些物体）、物体与头显的 GT 运动。**没有打开任何一张图像。**
元数据是用 HTTP 范围请求从远程压缩包里只读出 `meta.yaml`（`scripts/hocap_remote_meta.py`），没有下载约 100 GB 的视频。

1. **尺寸规则**（从夹爪几何推出，`scripts/screen_test_objects.py` 同一规则）：物体平放时最短边 ≥ 30 mm、次短边 < 80 mm。
   理由：夹爪开口 85 mm（留 5 mm 余量）；指尖比指垫中心低 20.6 mm 且必须离桌 ≥ 8 mm，所以物体至少 30 mm 高。
   尺寸用网格的**有向包围盒**（能贴合物体的最小长方体）测量。64 个物体中 15 个通过。
2. **片段规则**：
   - 只要**单手**录制（元数据里只有一只手）→ 不可能出现双手交接；
   - 物体运动段：速度 > 0.05 m/s 的帧，间隔 ≤ 15 帧合并，至少 10 帧；
   - 前后静止，起点到终点位移 ≥ 15 cm（真正的“拿起→移动→放下”）；
   - 运动期间其他物体不动；头显位姿在整个窗口内有效；
   - 多段合格时选**物体路径最短**的（与 HOT3D 开发/测试同一规则）。
3. **处理窗口**：[运动开始 − 30 帧, 运动结束 + 60 帧]；**文字提示**由数据集物体名机械生成，如 `a body lotion.`。

结果：13 个物体（2 个通过尺寸但没有合格单手片段：去屑洗发水、巧克力棒）。

## 4. “冻结”是什么、为什么这样做

- **冻结 = 把决定写死并留下可验证的指纹。** 物体名单、片段、窗口、提示写进 JSON；数据文件和脚本都记录 SHA256 校验码（内容改一个字节，校验码就完全不同）；
  git 提交并打标签 `level2-hocap-v1`。以后任何人都能检查“测试集是不是事先定好的”。
- **为什么在优化之前冻结**：如果先优化再挑测试物体，就可能有意无意挑“看起来适合我们方法”的物体。先冻结则不可能。
- **在最终评估前不碰它**：不跑感知、不看 RGB、不仿真。HoloLens 读帧和相机参数的适配，只在不属于测试集的 HO-Cap 录制上调试。
- 最终：所有模块优化结束 → 整条链路打标签冻结 → 13 个物体各跑一次（种子 0–3 × 64）→ 如实报告，失败不换片段、不改提示。

## 5. 答辩可能被问到的问题

1. *为什么不继续在 HOT3D 上测？* 18 个物体都用过，在上面的提升只能算开发结果。
2. *13 个物体够吗？* 只能说明趋势（和 HOT3D 测试集一样的局限）；但每个物体 256 个随机扰动回合，单物体结论有统计意义。
3. *GT 不是不能用吗？* 章程 §6：GT 只能用于评估、理想感知对照组、以及**选片**（决定用哪段视频）。这里正是选片，不进入任何推理。
4. *为什么物体名能当提示？* 它是数据集元数据，不含几何；HOT3D 测试时同样规则。

## 参考文献

1. J. Wang et al., “HO-Cap: A Capture System and Dataset for 3D Reconstruction and Pose Tracking of Hand-Object Interaction,” 2024. https://arxiv.org/abs/2406.06843
2. X. Pan et al., “Aria Digital Twin,” ICCV 2023. https://arxiv.org/abs/2306.06362
3. X. Zhan et al., “OakInk2,” CVPR 2024. https://oakink.net/v2/
4. Y. Liu et al., “HOI4D,” CVPR 2022. https://arxiv.org/abs/2203.01577
5. P. Banerjee et al., “HOT3D,” CVPR 2025. https://arxiv.org/abs/2411.19167
6. J. Zhang et al., “HaWoR: World-Space Hand Motion Reconstruction from Egocentric Videos,” CVPR 2025. https://arxiv.org/abs/2501.02973
7. B. Wen et al., “BundleSDF,” CVPR 2023. https://arxiv.org/abs/2303.14158

（作者名与会议信息写论文前逐条核对原文。）
