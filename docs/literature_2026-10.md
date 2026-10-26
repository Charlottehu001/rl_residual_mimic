# 文献清单（2026-10，已联网核对）

> 来源：2026-10-20 会话中的两轮论文推荐（原文导出见本文末尾说明）。2026-10-21 用 5 个并行检索代理对每一篇在 arXiv / 会议页面上逐篇核对了题目、第一作者、会议与年份、arXiv 链接。
> 本文与 `docs/PROJECT_CHARTER.md` 的研究问题对应：RQ1 残差 vs 开环 vs 从零 RL；RQ2 扰动鲁棒性；RQ-P 感知误差影响；RQ5 真机迁移（后续）。
> 约定：会议栏写正式发表处；只有预印本的写 "arXiv 年份"。备注里写明核对时未能从官方页面确认的点，写论文时按所引版本再查一次。

## 0. 建议精读顺序

| 顺序 | 论文 | 为什么先读 |
|---|---|---|
| 1 | Johannink 2019（残差 RL 原始论文） | 方法根基，公式与你一样 |
| 2 | ResiP（Ankile, ICRA 2025） | 示范 → 名义 → 仿真 PPO 残差 → 真机，设定最接近 |
| 3 | ManipTrans（CVPR 2025） | 人类示范加残差修正，区别只是灵巧手 vs 两指夹爪 |
| 4 | Track2Act（ECCV 2024） | 人类视频给名义动作，残差修执行误差 |
| 5 | Policy Decorator（ICLR 2025） | 有界残差加受控探索，支持 tanh 限幅设计 |
| 6 | FISH（RSS 2023） | 一分钟示范、残差、与示范相似度奖励 |
| 7 | IndustReal（RSS 2023） | Franka 上 GPU 仿真 RL 与 sim2real 工程 |
| 8 | Firoozi 综述（IJRR 2025） | foundation model 在机器人中的全局图景 |
| 9 | DrEureka（RSS 2024） | 基础模型辅助设计奖励与域随机化范围 |

## 1. 残差 RL（RQ1 方法根基）

| 论文 | 第一作者 | 发表 | 链接 | 和本项目的关系 | 核对备注 |
|---|---|---|---|---|---|
| Residual Reinforcement Learning for Robot Control | Johannink T. | ICRA 2019 | https://arxiv.org/abs/1812.03201 | 残差 RL 原始提法：手工控制器加 RL 修正，真实机械臂接触任务。必引 | 一致 |
| Residual Policy Learning | Silver T. | arXiv 2018 | https://arxiv.org/abs/1812.06298 | 同期独立提出；"残差初始化为零"与"基础策略不完美时仍能学好"的分析。必引 | 未见正式会议版 |
| From Imitation to Refinement – Residual RL for Precise Assembly（ResiP） | Ankile L. | ICRA 2025 | https://arxiv.org/abs/2407.16677 | 少量示范训 BC 做名义，仿真 PPO 学每步残差，再迁真机。实验设计可直接参考 | ICRA 2025 来自作者仓库 BibTeX，arXiv 页未标；v1 题目含 "Visual"，引用用现行题目 |
| Residual Off-Policy RL for Finetuning Behavior Cloning Policies（ResFiT） | Ankile L. | arXiv 2025 | https://arxiv.org/abs/2509.19301 | ResiP 的离策略版，样本效率更高；RQ1 样本效率讨论的参照 | 另有 ICLR 2026 workshop poster，非主会 |
| Policy Decorator: Model-Agnostic Online Refinement for Large Policy Model | Yuan X. | ICLR 2025 | https://arxiv.org/abs/2412.13630 | 任意基础策略外加有界残差加受控探索；佐证 ±2 cm / ±10° 限幅 | 一致 |
| Teach a Robot to FISH: Versatile Imitation from One Minute of Demonstrations | Haldar S. | RSS 2023 | https://arxiv.org/abs/2303.01497 | 基础策略加残差，奖励用最优传输衡量与示范的相似度；对应 M4 "无跟踪奖励"消融 | 一致 |
| Residual Learning from Demonstration: Adapting DMPs for Contact-rich Manipulation | Davchev T. | IEEE RA-L 2022 | https://arxiv.org/abs/2008.07682 | 示范生成的 DMP 上加残差 | 一致 |
| TossingBot: Learning to Throw Arbitrary Objects with Residual Physics | Zeng A. | RSS 2019 | https://arxiv.org/abs/1903.11239 | 物理模型加学习残差的早期成功案例 | 另有 T-RO 扩展版 |

## 2. 从零 RL / 示范辅助 RL（RQ1 基线与对照）

| 论文 | 第一作者 | 发表 | 链接 | 用途 | 核对备注 |
|---|---|---|---|---|---|
| Proximal Policy Optimization Algorithms | Schulman J. | arXiv 2017 | https://arxiv.org/abs/1707.06347 | 所用算法，必引 | 一致 |
| Learning Complex Dexterous Manipulation with Deep Reinforcement Learning and Demonstrations（DAPG） | Rajeswaran A. | RSS 2018 | https://arxiv.org/abs/1709.10087 | 示范加 RL 的经典路线，可作附加基线 | 一致 |
| Overcoming Exploration in Reinforcement Learning with Demonstrations | Nair A. | ICRA 2018 | https://arxiv.org/abs/1709.10089 | 示范引导探索的经典 | 一致 |
| Jump-Start Reinforcement Learning | Uchendu I. | ICML 2023 | https://arxiv.org/abs/2204.02372 | 引导策略先带一段再交给 RL，与残差不同的利用方式 | 一致 |
| Efficient Online Reinforcement Learning with Offline Data（RLPD） | Ball P. J. | ICML 2023 | https://arxiv.org/abs/2302.02948 | 离策略加示范的强基线 | 一致 |
| Imitation Bootstrapped Reinforcement Learning（IBRL） | Hu H. | RSS 2024 | https://arxiv.org/abs/2311.02198 | 同上，审稿人可能问"为何不用" | 一致 |

## 3. 人类视频 / 第一视角示范 → 机器人（相关工作主体）

| 论文 | 第一作者 | 发表 | 链接 | 和本项目的关系 | 核对备注 |
|---|---|---|---|---|---|
| ManipTrans: Efficient Dexterous Bimanual Manipulation Transfer via Residual Learning | Li K. | CVPR 2025 | https://arxiv.org/abs/2503.21860 | 人手动作迁移到机器人手：先模仿再学残差。必读 | 一致 |
| Bridging the Human to Robot Dexterity Gap through Object-Oriented Rewards（HuDOR） | Guzey I. | ICRA 2025 | https://arxiv.org/abs/2410.23289 | 从人类视频提取物体轨迹做奖励，在线 RL 修正；可借鉴"跟物体不跟手"的奖励 | ICRA 2025 据 proceedings 目录，arXiv 页无 venue |
| Track2Act: Predicting Point Tracks from Internet Videos enables Generalizable Robot Manipulation | Bharadhwaj H. | ECCV 2024 | https://arxiv.org/abs/2405.01527 | 视频点轨迹给名义动作，再学残差修正；与本项目定位最一致 | 一致 |
| Robot See Robot Do: Imitating Articulated Object Manipulation with Monocular 4D Reconstruction（RSRD） | Kerr J. | CoRL 2024 | https://arxiv.org/abs/2409.18121 | 单目视频重建物体运动交给机器人；纯回放无残差的同类工作 | 一致 |
| OKAMI: Teaching Humanoid Robots Manipulation Skills through Single Video Imitation | Li J. | CoRL 2024 | https://arxiv.org/abs/2410.11792 | 单段视频以物体为中心重定向，属开环模仿，即本项目的 B0 一类 | 一致 |
| Vision-based Manipulation from Single Human Video with Open-World Object Graphs（ORION） | Zhu Y. | arXiv 2024 | https://arxiv.org/abs/2405.20321 | 同上 | 实验室页面称期刊版 Autonomous Robots 2026，arXiv 页无 journal-ref |
| DexMachina: Functional Retargeting for Bimanual Dexterous Manipulation | Mandi Z. | ICML 2026 | https://arxiv.org/abs/2505.24853 | 人类手物示范在仿真中功能性重定向，RL 加课程学习；参考仿真设定 | icml.cc 虚拟页面显示 poster |
| Reconciling Reality through Simulation: A Real-to-Sim-to-Real Approach for Robust Manipulation（RialTo） | Torne M. | RSS 2024 | https://arxiv.org/abs/2403.03949 | 少量示范加数字孪生，RL 增强鲁棒性；对应 RQ2 与 M5 | 一致 |
| MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations | Mandlekar A. | CoRL 2023 | https://arxiv.org/abs/2310.17596 | 按物体位姿变换少量示范生成大量轨迹；关联 RQ2 初始位姿扰动与 RQ3 示范数量 | 一致 |
| DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills | Peng X. B. | ACM TOG / SIGGRAPH 2018 | https://arxiv.org/abs/1804.02717 | 跟踪参考动作的奖励设计经典 | 一致 |
| Latent Action Pretraining from Videos（LAPA） | Ye S. | ICLR 2025 | https://arxiv.org/abs/2410.11758 | 从无动作标签视频学潜在动作 | 正式题目无 "LAPA:" 前缀 |
| Any-point Trajectory Modeling for Policy Learning（ATM） | Wen C. | RSS 2024 | https://arxiv.org/abs/2401.00025 | 视频预测点轨迹作策略中间表示 | RSS 接收据清华公告，未直接查论文集 |
| Gen2Act: Human Video Generation in Novel Scenarios enables Generalizable Robot Manipulation | Bharadhwaj H. | CoRL 2025 | https://arxiv.org/abs/2409.16283 | 视频生成模型"想象"人类做法再让机器人跟随 | 原清单只写 2024 |
| EgoMimic: Scaling Imitation Learning via Egocentric Video | Kareer S. | ICRA 2025 | https://arxiv.org/abs/2410.24221 | 第一视角人类数据与机器人数据联合训练 | ICRA 2025 据 DBLP |
| Humanoid Policy ~ Human Policy | Qiu R.-Z. | CoRL 2025 | https://arxiv.org/abs/2503.13441 | 同上 | 一致 |
| EgoVLA: Learning Vision-Language-Action Models from Egocentric Human Videos | Yang R. | arXiv 2025 | https://arxiv.org/abs/2507.12440 | 同上 | 未查到会议接收 |
| Phantom: Training Robots Without Robots Using Only Human Videos | Lepert M. | CoRL 2025 | https://arxiv.org/abs/2503.00779 | 同上 | 一致 |

## 4. 仿真训练、鲁棒性与 sim2real（RQ2，章程第 4 节设计约束）

| 论文 | 第一作者 | 发表 | 链接 | 对应设计 | 核对备注 |
|---|---|---|---|---|---|
| Asymmetric Actor Critic for Image-Based Robot Learning | Pinto L. | RSS 2018 | https://arxiv.org/abs/1710.06542 | critic 用特权状态。必引 | 一致 |
| Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World | Tobin J. | IROS 2017 | https://arxiv.org/abs/1703.06907 | 域随机化。必引 | 一致 |
| Sim-to-Real Transfer of Robotic Control with Dynamics Randomization | Peng X. B. | ICRA 2018 | https://arxiv.org/abs/1710.06537 | 质量、摩擦等动力学随机化。必引 | 一致 |
| IndustReal: Transferring Contact-Rich Assembly Tasks from Simulation to Reality | Tang B. | RSS 2023 | https://arxiv.org/abs/2305.17110 | Franka 上 GPU 仿真 RL 接触任务迁真机；奖励设计与动作积分器 | 一致 |
| Factory: Fast Contact for Robotic Assembly | Narang Y. | RSS 2022 | https://arxiv.org/abs/2205.03532 | GPU 仿真接触建模，解释穿入与接触验收 | 一致 |
| Variable Impedance Control in End-Effector Space: An Action Space for Reinforcement Learning in Contact-Rich Tasks | Martín-Martín R. | IROS 2019 | https://arxiv.org/abs/1906.08880 | RL 动作空间选择，支持"绝对 TCP + 阻抗接口" | 一致 |
| Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments | Mittal M. | IEEE RA-L 2023 | https://arxiv.org/abs/2301.04195 | 平台。必引 | 一致 |
| Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning | Mittal M. | arXiv 2025 | https://arxiv.org/abs/2511.04831 | 平台。必引 | 仅预印本 |

## 5. 在基础模型策略上用 RL 修正（与残差 RL 最直接相关的 foundation model 线）

| 论文 | 第一作者 | 发表 | 链接 | 一句话 | 核对备注 |
|---|---|---|---|---|---|
| Policy Decorator（见第 1 节） | Yuan X. | ICLR 2025 | https://arxiv.org/abs/2412.13630 | 大策略外加有界残差 | 一致 |
| ResFiT（见第 1 节） | Ankile L. | arXiv 2025 | https://arxiv.org/abs/2509.19301 | 冻结基础策略只学残差 | 见上 |
| Steering Your Diffusion Policy with Latent Space Reinforcement Learning（DSRL） | Wagenmaker A. | CoRL 2025 | https://arxiv.org/abs/2506.15799 | 不改权重，用 RL 调输入噪声"驾驶"扩散策略；残差之外的修正方式 | 一致 |
| Diffusion Policy Policy Optimization（DPPO） | Ren A. Z. | ICLR 2025 | https://arxiv.org/abs/2409.00588 | PPO 直接微调扩散策略；"微调整个策略"的对照 | 一致 |
| Policy Agnostic RL: Offline RL and Online RL Fine-Tuning of Any Class and Backbone（PA-RL） | Mark M. S. | arXiv 2024 | https://arxiv.org/abs/2412.06685 | 对任意结构大策略做 RL 改进 | 仅见 ICLR 2025 workshop 收录 |
| RLDG: Robotic Generalist Policy Distillation via Reinforcement Learning | Xu C. | RSS 2025 | https://arxiv.org/abs/2412.09858 | RL 训专家再蒸馏回通用策略 | 原清单只写 2024 |
| Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning（HIL-SERL） | Luo J. | Science Robotics 2025 | https://arxiv.org/abs/2410.21845 | 真机 RL 精密操作接近 100% 成功；M5 背景 | 一致 |
| SimpleVLA-RL: Scaling VLA Training via Reinforcement Learning | Li H. | ICLR 2026 | https://arxiv.org/abs/2509.09674 | 直接对 VLA 做 RL 微调，热点之一 | 一致 |
| VLA-RL: Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning | Lu G. | arXiv 2025 | https://arxiv.org/abs/2505.18719 | 同上 | 未查到会议 |
| ConRFT: A Reinforced Fine-tuning Method for VLA Models via Consistency Policy | Chen Y. | RSS 2025 | https://arxiv.org/abs/2502.05450 | 同上 | 一致 |

## 6. 机器人基础模型 / VLA 本体（背景，一段即可）

| 论文 | 第一作者 | 发表 | 链接 | 核对备注 |
|---|---|---|---|---|
| RT-1: Robotics Transformer for Real-World Control at Scale | Brohan A. | RSS 2023 | https://arxiv.org/abs/2212.06817 | 原清单写 2022，应为 RSS 2023 |
| RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control | Brohan A.（arXiv）/ Zitkovich B.（CoRL 版） | CoRL 2023 | https://arxiv.org/abs/2307.15818 | 正式版第一作者与 arXiv 版不同，按所引版本写 |
| Open X-Embodiment: Robotic Learning Datasets and RT-X Models | Open X-Embodiment Collaboration | ICRA 2024 | https://arxiv.org/abs/2310.08864 | 原清单写 2023 |
| Octo: An Open-Source Generalist Robot Policy | Octo Model Team | RSS 2024 | https://arxiv.org/abs/2405.12213 | 一致 |
| OpenVLA: An Open-Source Vision-Language-Action Model | Kim M. J. | CoRL 2024 | https://arxiv.org/abs/2406.09246 | 一致 |
| π0: A Vision-Language-Action Flow Model for General Robot Control | Black K. | RSS 2025 | https://arxiv.org/abs/2410.24164 | 原清单写 2024 |
| π0.5: a Vision-Language-Action Model with Open-World Generalization | Black K. | CoRL 2025 | https://arxiv.org/abs/2504.16054 | 补会议 |
| GR00T N1: An Open Foundation Model for Generalist Humanoid Robots | NVIDIA（Bjorck J.） | arXiv 2025 | https://arxiv.org/abs/2503.14734 | 未见会议版 |
| Gemini Robotics: Bringing AI into the Physical World | Gemini Robotics Team | arXiv 2025 | https://arxiv.org/abs/2503.20020 | 技术报告 |
| Diffusion Policy: Visuomotor Policy Learning via Action Diffusion | Chi C. | RSS 2023 | https://arxiv.org/abs/2303.04137 | 另有 IJRR 扩展版未核 |
| Foundation Models in Robotics: Applications, Challenges, and the Future（综述） | Firoozi R. | IJRR 2025 | https://arxiv.org/abs/2312.07843 | 原清单写 2023，期刊版 2025 |
| Toward General-Purpose Robots via Foundation Models: A Survey and Meta-Analysis（综述） | Hu Y. | arXiv 2023 | https://arxiv.org/abs/2312.08782 | TMLR 版未核实 |

## 7. 第一视角视觉预训练与数据（背景）

| 论文 | 第一作者 | 发表 | 链接 | 核对备注 |
|---|---|---|---|---|
| R3M: A Universal Visual Representation for Robot Manipulation | Nair S. | CoRL 2022 | https://arxiv.org/abs/2203.12601 | 一致 |
| Masked Visual Pre-training for Motor Control | Xiao T. | arXiv 2022 | https://arxiv.org/abs/2203.06173 | 原清单把两篇 MVP 合为一条 |
| Real-World Robot Learning with Masked Visual Pre-training | Radosavovic I. | CoRL 2022 | https://arxiv.org/abs/2210.03109 | 同上 |
| VIP: Towards Universal Visual Reward and Representation via Value-Implicit Pre-Training | Ma Y. J. | ICLR 2023 | https://arxiv.org/abs/2210.00030 | 一致 |
| Where are we in the search for an Artificial Visual Cortex for Embodied Intelligence?（VC-1） | Majumdar A. | NeurIPS 2023 | https://arxiv.org/abs/2303.18240 | 一致 |
| Ego4D: Around the World in 3,000 Hours of Egocentric Video | Grauman K. | CVPR 2022 | https://arxiv.org/abs/2110.07058 | 一致 |

## 8. 基础模型生成奖励 / 设计仿真训练（放相关工作与讨论，不引入主线）

| 论文 | 第一作者 | 发表 | 链接 | 和本项目的关系 | 核对备注 |
|---|---|---|---|---|---|
| Eureka: Human-Level Reward Design via Coding Large Language Models | Ma Y. J. | ICLR 2024 | https://arxiv.org/abs/2310.12931 | LLM 为 Isaac 仿真写奖励 | 一致 |
| DrEureka: Language Model Guided Sim-To-Real Transfer | Ma Y. J. | RSS 2024 | https://arxiv.org/abs/2406.01967 | LLM 设计奖励与域随机化范围再迁真机；对应 RQ2、M5 | 一致 |
| RoboCLIP: One Demonstration is Enough to Learn Robot Policies | Sontakke S. A. | NeurIPS 2023 | https://arxiv.org/abs/2310.07899 | 与一段示范视频的相似度当奖励 | 一致 |
| Vision-Language Models are Zero-Shot Reward Models for Reinforcement Learning（VLM-RM） | Rocamonde J. | ICLR 2024 | https://arxiv.org/abs/2310.12921 | VLM 作奖励 | 一致 |
| LIV: Language-Image Representations and Rewards for Robotic Control | Ma Y. J. | ICML 2023 | https://arxiv.org/abs/2306.00958 | 同上 | 一致 |

## 9. 感知（RQ-P 与 P2；只引实际用到或 P2 参照的）

| 论文 | 第一作者 | 发表 | 链接 | 项目中的用途 | 核对备注 |
|---|---|---|---|---|---|
| HOT3D: Hand and Object Tracking in 3D from Egocentric Multi-View Videos | Banerjee P. | CVPR 2025 | https://arxiv.org/abs/2411.19167 | 数据集 | 一致 |
| HaWoR: World-Space Hand Motion Reconstruction from Egocentric Videos | Zhang J. | CVPR 2025 | https://arxiv.org/abs/2501.02973 | 主手模型 | 一致 |
| WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild | Potamias R. A. | CVPR 2025 | https://arxiv.org/abs/2409.12259 | 备手模型 | 一致 |
| Segment Anything | Kirillov A. | ICCV 2023 | https://arxiv.org/abs/2304.02643 | 分割 | 一致 |
| SAM 2: Segment Anything in Images and Videos | Ravi N. | ICLR 2025 | https://arxiv.org/abs/2408.00714 | 视频分割传播 | 原清单写 2024 |
| SAM 3D: 3Dfy Anything in Images | Chen X.（SAM 3D Team） | arXiv 2025 | https://arxiv.org/abs/2511.16624 | P2 物体网格 | "SAM 3D Objects" 是模型名，论文题目如左 |
| Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection | Liu S. | ECCV 2024 | https://arxiv.org/abs/2303.05499 | 开放词汇检测 | 一致 |
| DINOv2: Learning Robust Visual Features without Supervision | Oquab M. | TMLR 2024 | https://arxiv.org/abs/2304.07193 | 特征 | 原清单写 2023 |
| MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images with Optimal Training Supervision | Wang R. | CVPR 2025 | https://arxiv.org/abs/2410.19115 | 单目几何 | 补副标题 |
| MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details | Wang R. | NeurIPS 2025 | https://arxiv.org/abs/2507.02546 | 单目几何（实际使用版本） | 补会议 |
| InstantMesh: Efficient 3D Mesh Generation from a Single Image with Sparse-view Large Reconstruction Models | Xu J. | arXiv 2024 | https://arxiv.org/abs/2404.07191 | 旧 baseline 网格 | 未查到会议 |
| FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects | Wen B. | CVPR 2024 | https://arxiv.org/abs/2312.08344 | P2 6D 跟踪参照（是否引入待定） | 一致 |
| VGGT: Visual Geometry Grounded Transformer | Wang J. | CVPR 2025 | https://arxiv.org/abs/2503.11651 | P2 可选参照 | Best Paper 奖项未从官方页核实 |
| MegaSaM: Accurate, Fast and Robust Structure and Motion from Casual Dynamic Videos | Li Z. | CVPR 2025 | https://arxiv.org/abs/2412.04463 | P2 可选参照 | 一致 |
| CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos | Karaev N. | ICCV 2025 | https://arxiv.org/abs/2410.11831 | P2 可选，替换 LK 光流 | 原清单写 2024 |
| Model Based Training, Detection and Pose Estimation of Texture-Less 3D Objects in Heavily Cluttered Scenes | Hinterstoisser S. | ACCV 2012 | 无 arXiv | ADD 指标出处 | 勿与同名 ECCV 2012 演示短文混淆 |
| BOP: Benchmark for 6D Object Pose Estimation | Hodaň T. | ECCV 2018 | https://arxiv.org/abs/1808.08319 | 位姿评估规范 | BOP Challenge 2020/2022/2023/2024 见 arXiv 2009.07378 / 2302.13075 / 2403.09799 / 2504.02812 |

## 10. 论文定位（摘自 2026-10-20 讨论）

- 现有工作要么只做开环模仿（OKAMI、RSRD、ORION），要么在灵巧手上做残差迁移（ManipTrans）。本项目的空白可写为三点：从 RGB 第一视角示范得到名义动作，在两指夹爪上做有界残差；系统比较 GT 名义与 RGB 名义对残差效果的影响（RQ-P）；系统评估扰动下的鲁棒性（RQ2）。
- foundation model 只在感知侧作为工具（零样本提取名义动作），不是贡献点；残差策略是从头训练的小网络。讨论里可以写：无论名义动作来自人类视频还是机器人基础模型（VLA），都需要修正身体差异和执行误差，本文研究有界残差 RL 在这一问题上的效果及感知误差对它的影响。
- 不建议把名义来源换成 VLA，也不微调大模型；章程第 1、6 节已把感知定位为配角。

## 11. 核对中未能从官方页面确认的点（写论文前再查）

- ResiP 的 ICRA 2025：来自作者仓库 BibTeX 与他文引用。
- ResFiT：只有 arXiv 与 ICLR 2026 workshop，写时不能称主会。
- HuDOR、EgoMimic 的 ICRA 2025：来自 proceedings 目录 / DBLP。
- ORION 的 Autonomous Robots 2026：来自作者实验室页面。
- ATM 的 RSS 2024：来自清华公告。
- EgoVLA、VLA-RL、GR00T N1、Gemini Robotics、Isaac Lab、InstantMesh、SAM 3D：只有预印本或技术报告。
- PA-RL：只见 ICLR 2025 workshop。
- Hu 综述的 TMLR 版、VGGT 的 Best Paper 奖项、Diffusion Policy 的 IJRR 版：未核。

## 12. 原文导出

2026-10-20 三轮问答的完整原文已从本地会话记录导出，放在会话草稿目录 `paper_chat_2026-10-20_export.md`（临时目录，不入库）。本文已包含其全部论文条目与定位结论。

## 2026-10-27 Residual policies that do not transfer to unseen objects -- literature check
- ResDex (ICLR 2025, arXiv 2410.02475): 3,200 training objects; frozen geometry-UNAWARE base policies (proprioception + object position only)
  + residual/hyper policy with a PointNet object code; train 94.6% vs unseen 94.4/95.4% (no gap). Claim: limiting base observations reduces
  object overfitting.
- Huang et al. 2021 (arXiv 2111.03062): one point-cloud-conditioned multi-task policy beats per-object oracles on 29 held-out objects.
- Contact-anchored retargeting + residual (arXiv 2609.24093): 25,454 human mocap trajectories, one shared residual; 7.3% -> 59.3%.
- Human2Sim2Robot (CoRL 2025, arXiv 2504.12609): object-pose-trajectory reward + pre-manipulation pose from one human demo.
- Video2Sim2Real (2026, arXiv 2606.08828): residual RL for local corrections + collision-aware planning for new layouts.
- RFS (arXiv 2602.01789): residual flow steering; unseen-object generalisation still limited.
Common factor of the methods that generalise: training diversity orders of magnitude above ours (3,200 objects / 25k trajectories vs our 30-72
procedural objects on only 3 demo motions) and a geometry representation the policy can actually perceive at test time.
