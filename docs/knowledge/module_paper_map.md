# 按模块的论文地图：读懂我们的 baseline，并找改进方向

> 2026-11-16 整理。模块字母 A–H 与 `docs/module_optimization_plan.md` 一致。
> 每个模块写四件事：
> 1. 我们现在怎么做（baseline）；
> 2. 读哪几篇能看懂它为什么这样做（经典）；
> 3. 当前 SOTA 怎么做；
> 4. 对我们的启发（idea）。
>
> 瓶颈数字全部来自 module_optimization_plan §2。
>
> 链接核对状态：
> - 标 ✓ 的：已在 `docs/literature_2026-10.md` 或本次（2026-11-16）联网核对；
> - 标 ○ 的：凭记忆写，写论文前再查。
>
> 已有详细讲义的模块（D、G、H）只列要点，细节看对应讲义。
>
> 章程约束：§9 不再更换手模型或物体网格模型，所以 A/B 的 SOTA 只作理解和讨论用；
> 允许动的是 C/D/E/F 的规则和算法，以及 H 的评估方式。

---

## A 物体识别与分割

**我们的 baseline**：
- 检测：Grounding DINO + 文字提示，先给出框；
- 分割：SAM 在框内出掩码；
- 跟踪：SAM2 把掩码传播到整段视频。
- 瓶颈：留出物体 1/5 认错了对象（拿错物体）。

| 角色 | 论文 | 读它为了什么 |
|---|---|---|
| 经典 | Kirillov et al., *Segment Anything*, ICCV 2023 ✓ https://arxiv.org/abs/2304.02643 | 理解“提示（点/框）→ 掩码”的范式 |
| 经典 | Liu et al., *Grounding DINO*, ECCV 2024 ✓ https://arxiv.org/abs/2303.05499 | 理解开放词汇检测：文字 → 框 |
| 经典 | Ravi et al., *SAM 2*, ICLR 2025 ✓ https://arxiv.org/abs/2408.00714 | 带记忆的视频分割传播 |
| 第一视角专用 | Shan et al., *Understanding Human Hands in Contact at Internet Scale*（100DOH），CVPR 2020 ✓ https://arxiv.org/abs/2006.06669 | 检测手、手的接触状态，以及“正在被手接触的物体框” |
| 第一视角专用 | Zhang et al., *Fine-Grained Egocentric Hand-Object Segmentation*（EgoHOS），ECCV 2022 ✓ https://arxiv.org/abs/2208.03826 · 代码 https://github.com/owenzlz/EgoHOS | 第一视角下逐像素分出手、被操作物体和接触边界 |
| SOTA | Carion et al., *SAM 3: Segment Anything with Concepts*, ICLR 2026 ✓ https://arxiv.org/abs/2511.16719 · 代码 https://github.com/facebookresearch/sam3 | 一个模型同时做“名词提示 → 所有实例的掩码 + 身份 + 视频跟踪”，把我们的检测、分割、传播三步合一 |

**启发**：
1. 我们认错物体的根因是“文字说得对，但画面里同类东西不止一个”。100DOH/EgoHOS 的思路是用**手的接触状态**来决定目标：被手接触并随手移动的那个才是目标。可以在多个候选里优先选“与手接触 + 随手运动”的那个，正是计划里的“手持物优先”。
2. SAM 3 是这条线的 SOTA。但章程不重开模型选型，所以只在论文局限一节写“更新的分割模型可能减少识别错误”。

## B 物体网格与米制尺度

**我们的 baseline**：
- 网格：ForeHOI 用 8 帧视频出网格；
- 朝向：SAM 3D 提供输入帧位姿，ICP 把 ForeHOI 网格对齐过去；
- 尺度：手尺规则 v2，即人手的米制深度与物体点云深度之比。
- 瓶颈：牛奶盒高度只有真实的 56%（−44%，单视图形状错）；BBQ 瓶尺度偏 15–30%。

| 角色 | 论文 | 读它为了什么 |
|---|---|---|
| 正在用 | Chen et al., *ForeHOI: Feed-forward 3D Object Reconstruction from Daily Hand-Object Interaction Videos*, CVPR 2026 ✓ https://arxiv.org/abs/2602.06226 · 代码 https://github.com/Tao-11-chen/ForeHOI | 一个网络同时做“补全被手挡住的 2D 掩码”和“3D 形状补全”，约 1 分钟出网格 |
| 正在用 | SAM 3D Team, *SAM 3D: 3Dfy Anything in Images*, 2025 ✓ https://arxiv.org/abs/2511.16624 | 单图出网格 + 位姿；paper_log 实验 2 证明它输出的尺寸与深度的绝对尺度脱钩 |
| 手当尺子的先例 | Cao et al., *Reconstructing Hand-Object Interactions in the Wild*（RHOI），ICCV 2021 ✓ https://arxiv.org/abs/2012.09856 | 用人手的已知大小约束物体尺度，和我们的手尺规则同一思路，**论文里应引它作为出处** |
| 手当尺子的先例 | Wu et al., *Reconstructing Hand-Held Objects in 3D from Images and Videos*（MCC-HO），3DV 2026 ✓ https://arxiv.org/abs/2404.06507 | 手物一起重建，物体尺度跟随手 |
| 米制深度 | Wang et al., *MoGe-2*, NeurIPS 2025 ✓ https://arxiv.org/abs/2507.02546 | 单图给出带米制尺度的点图，可以作为手尺之外的第二把“尺子” |
| 经典（多视图） | Wen et al., *BundleSDF*, CVPR 2023 ✓ https://arxiv.org/abs/2303.14158 | 视频中边跟踪边重建未知物体，是“多帧形状一致”的代表做法 |

**启发**：
1. **两把尺子交叉校验**：手尺 v2 与 MoGe-2 米制深度各给一个尺度。两者差别大时说明有一个不可信，此时取中位数或标为低置信度。对应计划里的“尺度用度量深度与手尺交叉校验”。
2. 牛奶盒形状错的本质是视角单一。ForeHOI 吃 8 帧，可以**按视角多样性挑这 8 帧**（例如物体被转动时的帧），而不是均匀取帧。这只改输入选择，不换模型，符合章程。

## C 物体 6D 跟踪 + 相机自身运动

**我们的 baseline**：
- 物体跟踪 v2d：光流 + PnP + SAM2 轮廓校正；
- 相机运动：MoGe-2 深度 + SIFT + PnP。
- 瓶颈：
  - 搬运期物体位移误差中位 138–204 mm，主要来自深度跳变；
  - 起始朝向错 2/5；
  - 大幅转头时相机误差 28–51 mm。

| 角色 | 论文 | 读它为了什么 |
|---|---|---|
| 经典 | Lepetit et al., *EPnP*, IJCV 2009 ○ | PnP：已知 3D 点和它们的 2D 投影，求相机位姿。是我们 v2d 的核心 |
| 经典 | Hodaň et al., *BOP benchmark*, ECCV 2018 ✓ https://arxiv.org/abs/1808.08319 | 6D 位姿该怎么评，ADD 等指标的出处 |
| SOTA（有网格） | Wen et al., *FoundationPose*, CVPR 2024 ✓ https://arxiv.org/abs/2312.08344 | 给网格就能对新物体做 6D 估计和跟踪，靠渲染-比较迭代精修；需要深度图效果才好 |
| SOTA（无网格） | Lee et al., *Any6D: Model-free 6D Pose Estimation of Novel Objects*, CVPR 2025 ✓ https://arxiv.org/abs/2503.18673 | 一张 RGB-D 锚点图同时估位姿和**尺寸**，正好碰到我们的尺度问题 |
| 点跟踪 | Karaev et al., *CoTracker3*, ICCV 2025 ✓ https://arxiv.org/abs/2410.11831 | 长时、抗遮挡的点跟踪，可以替换 LK 光流 |
| 相机运动 | Li et al., *MegaSaM*, CVPR 2025 ✓ https://arxiv.org/abs/2412.04463 | 动态视频（有人手在动）里估计相机和深度 |
| 相机运动 | Murai et al., *MASt3R-SLAM*, CVPR 2025 ✓ https://arxiv.org/abs/2412.12392 | 用 3D 重建先验做实时单目 SLAM |
| 相机运动 | Wang et al., *VGGT*, CVPR 2025 ✓ https://arxiv.org/abs/2503.11651 | 前馈一次得到多帧的相机和深度 |

**启发**：
1. 深度跳变是单目 PnP 的固有弱点：物体只有约 70 px 时，PnP 对深度不敏感。FoundationPose 的“渲染-比较”加上**米制深度图**（MoGe-2 或 MegaSaM 输出），等于给跟踪器补上它最需要的深度。这是 C 最有希望的一步。
2. 相机：MegaSaM 是专门为“画面里有东西在动”的视频设计的，比 SIFT + PnP 更适合第一视角。可以只在大幅转头片段上做对比，作为模块指标。

## D 手线 + 手物配准

已有详细讲义：[D_hand_object_registration.md](D_hand_object_registration.md)（21 篇，含 R1–R3 方案）。

**我们的 baseline**：
- HaWoR 给出手的网格，取拇指尖（顶点 745）和食指尖（顶点 317）的连线作为闭合线；
- 这条线必须穿过物体网格，名义才可规划。
- 瓶颈：扩展集 8 个物体里只有 2 个可规划，6 个卡在闭合线穿不过 RGB 网格。

**必读三篇**：
- 经典：ContactOpt（CVPR 2021），用“接触”优化手物关系。
- 视频手物重建：HOLD（CVPR 2024）。
- SOTA：Open-CHOIR（SIGGRAPH Asia 2026），沿视线修正深度 + 接触联合优化。

**启发**：问题本质是“手和物体的深度不在同一个尺度上”。最小改动是沿相机视线移动物体，让闭合线贴合网格表面（讲义 R1），属于接触约束优化。

## E 名义动作生成

**我们的 baseline**：
- 名义规则 v1.4：把物体轨迹和抓取位置变成机器人 TCP/夹爪轨迹；
- B1-se2：按观测到的物体起点，对整条名义做平移 + 绕竖直轴旋转（偏航）。

| 角色 | 论文 | 读它为了什么 |
|---|---|---|
| 经典 | Mandlekar et al., *MimicGen*, CoRL 2023 ✓ https://arxiv.org/abs/2310.17596 | 把示范分成以物体为中心的片段，按新物体位姿变换。**B1-se2 本质就是这个思路**，论文里应引用 |
| 近期 | Xue et al., *DemoGen*, RSS 2025 ✓ https://arxiv.org/abs/2502.16932 | 1 条示范加 3D 编辑，生成新布局下的轨迹 |
| 以物体为中心的视频模仿 | Li et al., *OKAMI*, CoRL 2024 ✓ https://arxiv.org/abs/2410.11792；Zhu et al., *ORION*, 2024 ✓ https://arxiv.org/abs/2405.20321 | 从单段人类视频得到物体运动和抓取，重定向到机器人，也就是我们的 B0 这一类 |
| 第一视角视频 → 技能 | Shi et al., *ZeroMimic*, ICRA 2025 ✓ https://arxiv.org/abs/2503.23877 | 把技能拆成“抓取阶段”和“抓后阶段”，自己也承认直接重定向手腕、没处理身体差异，这正是残差要补的 |
| 人类示范 + 仿真 RL | Lum et al., *Human2Sim2Robot*, CoRL 2025 ✓ https://arxiv.org/abs/2504.12609 | 从一条人类示范取“物体轨迹奖励 + 抓前位姿”，在仿真里训 RL，和我们结构非常接近 |

**启发**：
1. 写论文时把 B1-se2 明确定位成“MimicGen 式的以物体为中心的变换”，审稿人会立刻看懂。
2. ZeroMimic 和 Human2Sim2Robot 都把“抓前位姿”和“物体轨迹”分开处理。这支持我们“保留人类物体运动、抓取单独规划”的 U 流程叙事。

## F 抓取重规划（U 流程）

**我们的 baseline**：
1. GraspGen-X 生成 616 个候选抓取；
2. 可行性检查 + 全轨迹 IK；
3. 打分 = 置信度 − 5/m × 到人手捏合点的距离；
4. 凸包仿真预演，选出执行的抓取。

瓶颈：
- RGB ranch 67→42%：预演平局时取了靠前的候选；
- 黑色支架预演全 0、真实却 85%：凸包预演过于悲观。

| 角色 | 论文 | 读它为了什么 |
|---|---|---|
| 经典 | Mahler et al., *Dex-Net 2.0*, RSS 2017 ○ https://arxiv.org/abs/1703.09312 | 用大量仿真抓取训练抓取质量网络，是“仿真评估抓取”的源头 |
| 经典 | Sundermeyer et al., *Contact-GraspNet*, ICRA 2021 ○ https://arxiv.org/abs/2103.14127 | 从场景点云直接出 6-DoF 平行夹爪抓取 |
| 经典 | Fang et al., *AnyGrasp*, T-RO 2023 ○ https://arxiv.org/abs/2212.08333 | 稠密抓取 + 时间上的抓取跟踪 |
| 正在用 | Murali et al., *GraspGen*, 2025 ✓ https://arxiv.org/abs/2507.13097 | 扩散模型生成抓取 + 判别器打分；判别器用生成器自己的样本训练 |
| 正在用 | Han et al., *GraspGen-X: Cross-Embodiment 6-DOF Diffusion-based Grasping*, CVPR 2026 ✓ https://arxiv.org/abs/2606.00998 · 代码 https://github.com/NVlabs/GraspGenX | 一个模型适配任意夹爪（以夹爪扫掠体积为条件） |
| 人类视频 → 抓取先验 | Bahl et al., *VRB: Affordances from Human Videos*, CVPR 2023 ✓ https://arxiv.org/abs/2304.08488 | 从人类视频学“人会在哪接触、往哪动”，作为机器人抓取先验 |
| 仿真预演选方案 | Torne et al., *RialTo*, RSS 2024 ✓ https://arxiv.org/abs/2403.03949 | 真实场景转成仿真，在仿真里提升鲁棒性 |

**启发**：
1. 我们的“−5/m × 到人手距离”就是 VRB 思想的简化版：人手位置当抓取先验。论文里可以这样定位它。
2. 预演过悲观的修法有两种：
   - 预演里加入多次小扰动，看平均成功率，而不是单次结果；
   - 平局时按“离人手最近”排序，而不是按列表顺序。

   两者都是规则改动，不换模型。

## G 残差 RL

已有详细讲义：[G_residual_rl_ppo.md](G_residual_rl_ppo.md)（16 篇）。

**我们的 baseline**：
- 算法：SAC + TD3+BC，按物体分别训练；正在切换到 PPO（PPO-1）。
- PPO-1 是什么：用 skrl 实现的残差 PPO，在汤罐、RGB 名义上训练。和底座 B1-se2（只做名义变换、不加残差）以及 SAC-3（SAC 版残差）在同一组扰动上配对评估：B1-se2 171/256、SAC-3 210/256、PPO-1 245/256。

**必读**：
- 原始提法：Johannink 2019、Silver 2018。
- 和我们最像：ResiP（ICRA 2025）。
- 支持我们负结果的：Policy Decorator（ICLR 2025）分析了“底座要有中等成功率，残差才学得动”。

**跨物体为什么失败**（2026-10-27 文献核对，见 literature_2026-10 末节）：
- ResDex（ICLR 2025）https://arxiv.org/abs/2410.02475 用了 3200 个训练物体，并让底座不看几何、残差看点云编码；
- Huang et al. 2021 https://arxiv.org/abs/2111.03062 用点云条件的多任务策略。

我们只有 30–72 个程序生成物体、3 条示范动作，多样性差了几个数量级。

**启发**：论文里把“残差不跨物体”写成与文献一致的发现（多样性不足 + 策略看不到几何），而不是方法失败。

## H 评估协议

已有讲义：[H_level2_test_hocap.md](H_level2_test_hocap.md)（二级测试集 HO-Cap）。

**我们的 baseline**：
- 固定扰动分布、成功判据和随机种子；
- 用 McNemar 配对检验比较两种方法；
- 判据缺“放置后直立”；从零 RL 基线还没跑。

| 角色 | 论文 | 读它为了什么 |
|---|---|---|
| 经典 | Henderson et al., *Deep Reinforcement Learning that Matters*, AAAI 2018 ○ https://arxiv.org/abs/1709.06560 | 种子数、实现细节如何让 RL 结论不可复现 |
| 经典 | Agarwal et al., *Deep RL at the Edge of the Statistical Precipice*, NeurIPS 2021 杰出论文 ✓ https://arxiv.org/abs/2108.13264 · 库 rliable | 少量种子时应该报区间而不是单个均值：bootstrap 置信区间、IQM（四分位均值） |
| 经典 | Calli et al., *Benchmarking in Manipulation Research: The YCB Object and Model Set*, 2015 ○ https://arxiv.org/abs/1502.03143 | 抓放任务怎么定义成功、怎么写协议 |

**启发**：
1. 跨种子的结果（例如 PPO 4 个种子）用 rliable 报 bootstrap 95% 置信区间。审稿人对“3 个种子取平均”很敏感。
2. 离线补一列“直立率”，让成功判据和 YCB 式协议对齐。

---

## 一句话总结：每个模块最值得读的 1 篇

| 模块 | 1 篇 | 原因 |
|---|---|---|
| A | 100DOH（CVPR 2020） | “手在接触谁”是第一视角找目标物的关键 |
| B | RHOI（ICCV 2021） | 手尺规则的学术出处 |
| C | FoundationPose（CVPR 2024） | 6D 跟踪 SOTA，正好补我们的深度跳变 |
| D | ContactOpt（CVPR 2021） | 接触约束配准的经典 |
| E | MimicGen（CoRL 2023） | B1-se2 的理论身份 |
| F | GraspGen（2025） | 正在用的模型原理 |
| G | ResiP（ICRA 2025） | 和我们最像的残差 PPO |
| H | Agarwal et al.（NeurIPS 2021） | 少种子时如何可信地报结果 |
