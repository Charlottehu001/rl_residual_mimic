# 模块 G 讲义：残差强化学习，以及为什么从 SAC 换到 PPO

> 对应章程 RQ1（残差 vs 刚性重定向底座 B1-se2，同物体成功率）和 RQ2（扰动鲁棒性）。
> 写于 2026-11-13，配套代码 `rl/m2/train_ppo.py`、`rl/m2/residual_env.py`，计划 `docs/ppo_switch_plan.md`。
> 每节都按“它解决什么问题 → 输入/输出 → 怎么运作 → 在本项目里为什么这样选”来讲。

---

## 1. 先把问题说清楚：机器人要学的到底是什么

**场景。** 人在视频里拿起一个罐子放到别处。感知模块（手线 + 物体线）把这段视频变成一条**名义动作**：
每个时间步，夹爪中心（TCP）应该在哪、朝哪、夹爪开多大。机器人照着这条轨迹走，就是基线 B0。

**为什么照做会失败。** 有两类误差：
1. **身体差异**：人手是五指、软的；Robotiq 夹爪是两指、硬的，开口最大 85 mm。人能做到的接触，夹爪不一定能。
2. **感知误差 + 场景扰动**：物体起点估计偏几厘米、质量/摩擦和视频里不同。

B1-se2 先处理掉“物体起点不一样”：把整条名义轨迹按观测到的物体起点**平移**，再绕竖直轴**旋转**（se2 = 平面上的平移 + 转角）。
剩下的毫米级问题（夹偏、撤离时手指蹭到物体）交给**残差策略**。

## 2. 残差强化学习（Residual RL）

**一句话。** 不让神经网络从零学整个动作，只学一个**叠加在底座上的小修正**：

$$a_t = a^{\text{base}}_t + \Delta a_t, \qquad \Delta a_t = s \cdot \tanh(\pi_\theta(o_t))$$

- $a^{\text{base}}_t$：B1-se2 给的动作（位置、姿态、夹爪宽度）。
- $\pi_\theta(o_t)$：神经网络（参数 $\theta$）看观测 $o_t$ 后的输出。
- $\tanh$ 把输出压到 (−1, 1)，再乘尺度 $s$ = 位置 ±2 cm、旋转 ±10°、夹爪 ±10 mm。所以**修正永远有上限**，网络再怎么乱也不会把机器人带飞。
- **最后一层权重初始化为 0** → 一开始 $\Delta a = 0$，机器人就是底座本身。学习只能“在底座附近改善”。

**好处。**
- 底座已经能成功一部分（罐头 B1-se2 67%），RL 不用从零摸索，样本效率高很多。
- 有界修正 = 安全、可解释（RQ4：看残差在哪个阶段最大，就知道底座哪里不行）。

**出处。**
- Johannink et al., *Residual Reinforcement Learning for Robot Control*, ICRA 2019. https://arxiv.org/abs/1812.03201 — 首次把“手工控制器 + RL 残差”用在真机接触任务上。
- Silver et al., *Residual Policy Learning*, 2018. https://arxiv.org/abs/1812.06298 — 提出最后一层零初始化、先只训评论家一段时间（burn-in）。
- Ankile et al., *From Imitation to Refinement — Residual RL for Precise Assembly*（ResiP），ICRA 2025. https://arxiv.org/abs/2407.16677 · 项目页 https://residual-assembly.github.io/ — 在扩散模型模仿策略上叠 PPO 残差，纯稀疏奖励也能学，和我们最像。
- Yuan et al., *Policy Decorator*, ICLR 2025. https://arxiv.org/abs/2412.13630 — 分析“底座要有中等成功率，残差才学得动”，和我们 RQ-U 的负结果一致。

## 3. 强化学习的基本零件（后面所有算法都用到）

| 名词 | 含义 | 本项目里是什么 |
|---|---|---|
| 观测 $o_t$（actor 看的） | 策略做决定时能看到的信息 | 机器人关节/TCP 状态、**带噪声的**物体位姿估计、名义动作、任务相位（共 83 维） |
| 状态 $s_t$（critic 看的） | 训练时额外能看到的“特权”信息 | 真实物体位姿、指尖接触力等（共 113 维）。真机上拿不到，所以只给评论家用 |
| 动作 $a_t$ | 每步输出 | 7 维残差：3 位置 + 3 旋转 + 1 夹爪宽度 |
| 奖励 $r_t$ | 每步打分 | 见 §6 |
| 回合（episode） | 一次完整抓放 | 630 个策略步（12600 物理步，每 20 物理步决策一次） |
| 折扣 $\gamma$ | 未来奖励打几折 | $\gamma^k$：k 步之后的奖励只算这么多份 |
| 回报 $G_t$ | 从现在开始的折扣奖励和 | $G_t=\sum_k \gamma^k r_{t+k}$ |
| 价值函数 $V(s)$ | 从状态 s 开始平均能拿多少回报 | PPO 的评论家学它 |
| 动作价值 $Q(s,a)$ | 在 s 做 a 之后平均能拿多少回报 | SAC 的评论家学它 |
| 优势 $A_t$ | 这一步的动作比“平均水平”好多少 | $A_t \approx G_t - V(s_t)$，正 = 该多做 |

**非对称 actor-critic**（Pinto et al. 2017, https://arxiv.org/abs/1710.06542）：actor 只看真机可得的量（为以后上真机留接口），critic 看特权状态（估值更准）。训练完只部署 actor，所以特权信息不会“作弊”进最终策略。

## 4. 两大类算法：on-policy（PPO）与 off-policy（SAC）

### 4.1 PPO（Proximal Policy Optimization）

论文：Schulman et al., 2017. https://arxiv.org/abs/1707.06347

**输入 → 输出。** 输入：一批刚刚用当前策略采到的 (观测, 动作, 奖励) 轨迹。输出：更新后的策略网络和价值网络。

**运作步骤（每一轮“迭代”）：**
1. **采样**：2048 个仿真环境并行，各走 32 步 → 65,536 条转移。
2. **算优势（GAE）**：Schulman et al. 2015, https://arxiv.org/abs/1506.02438
   $$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad A_t = \sum_{l\ge0} (\gamma\lambda)^l \delta_{t+l}$$
   $\delta_t$ 是“这一步比价值函数预期的好多少”；$\lambda$（0.95）在“只看一步（偏差大）”和“看到回合末（方差大）”之间折中。
3. **更新策略**：比率 $\rho_t = \pi_\theta(a_t|o_t)/\pi_{\text{old}}(a_t|o_t)$ 表示新策略比旧策略更（不）愿意做这个动作。目标
   $$L^{\text{clip}} = \mathbb{E}\big[\min(\rho_t A_t,\ \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t)\big],\ \epsilon = 0.2$$
   意思：好动作可以多做，但一轮最多改 20%；剪切让每次更新都是“小步”，所以叫 *Proximal*（近端）。
4. **更新价值网络**：让 $V(s_t)$ 逼近回报。
5. 数据用完就**扔掉**（on-policy：只能用当前策略采的数据）。

**优点。** 稳：剪切 + KL 自适应学习率，不会一步跑飞；天然适合 Isaac 的成千上万并行环境（数据多但便宜）；不需要学 Q(s,a)，没有“外推”问题。
**缺点。** 数据用一次就扔；如果关键信号极其稀少（我们撤离蹭物只占 0.16% 样本），每批里几乎看不到。

### 4.2 SAC（Soft Actor-Critic）与 TD3+BC

论文：Haarnoja et al., 2018. https://arxiv.org/abs/1801.01290 ；TD3+BC：Fujimoto & Gu, NeurIPS 2021, https://arxiv.org/abs/2106.06860

**运作。** 所有采过的转移存进**回放缓冲区**反复用（off-policy）。评论家学 $Q(s,a)$；actor 沿着“让 Q 变大”的方向改动作。
**我们遇到的坑（`docs/m2_plan.md` §8.10–8.12）。** 评论家只见过 ≈0 的残差，对大残差的 Q 是瞎猜（**外推误差**），actor 沿着瞎猜的梯度爬，150 步内把残差推满、Q 发散到 1e12。
**解决办法 TD3+BC。** actor 损失加一项“回到底座”：
$$L_{\text{actor}} = -\alpha \frac{Q(s,\mu(s))}{\text{mean}|Q|} + \|\mu(s)\|^2,\quad \alpha=2.5$$
第二项把残差均值 $\mu(s)$ 往 0 拉，只有 Q 很确定偏离更好时才离开 0。现在的主结果（罐头 RGB 67% → 82%）就是它。

## 5. 为什么以前 PPO 失败、这次为什么可能行

以前（2026-10-23，`docs/m2_plan.md` §8.3–8.9）的 PPO：

| 问题 | 机制解释 | 这次怎么改 | 依据 |
|---|---|---|---|
| 每轮只有 256×64 ≈ 1.6 万样本 | 撤离蹭物 0.16% → 每轮约 25 条有信号，梯度几乎全是噪声 | 2048×32 = 6.5 万，4 倍 | ResiP 1024 env、Video2Sim2Real 13 万/更新 |
| 价值损失 50–250，优势信噪比 ≈ 0.002 | 回报尺度大且变化大，V 学不准 → $A_t$ 主要是 V 的误差 | 价值目标做**滑动标准化**（RunningStandardScaler） | Video2Sim2Real（arXiv 2606.08828）把观测、价值、优势全部归一化 |
| γ = 0.95 | 撤离阶段离回合末约 100 步，$0.95^{100}≈0.006$：成功奖励传不回来 | γ = 0.995：$0.995^{100}≈0.61$ | ObjDex γ 0.998（arXiv 2411.04005）、ResiP γ 0.999 |
| 一开始 V 是随机的 | 前几轮的优势全是噪声，会把好策略推坏 | 前 10 次更新**冻结策略、只训评论家** | Silver 2018 burn-in |
| 稀疏信号离原因太远 | 成功奖励在回合末，撤离蹭物发生在中间 | 新增**事件奖励**：撤离阶段结束时全程无指接触 +5 | DemoBot（arXiv 2601.01651）阶段事件奖励 |

保留不变的：B1-se2 底座、tanh 限幅、最后一层零初始化、策略标准差 [0.05, 0.15]、错开起点（避免所有环境同时处于同一阶段）、固定种子观测噪声。

**也可能失败。** γ 调高会放大回报方差（这正是当年降到 0.95 的原因），所以必须和价值归一化、大批量一起改。止损：最多 3 个版本，赢不了 SAC 就保留 SAC，把 PPO 作为负结果写进论文。

## 6. 奖励（`rl/m2/residual_env.py`）

| 项 | 数值 | 作用 |
|---|---|---|
| wd_contact | 撤离阶段每步：接触 >0.05 N 扣 0.5，再按力大小最多扣 1 | 惩罚撤离时手指蹭物体（最常见失败） |
| action | −0.05‖Δa‖² | 修正越小越好，不必要就不改 |
| fell | −2 | 物体掉落/偏离太远 |
| contact | 搬运时双指接触 +0.5/步 | 鼓励稳稳夹住 |
| lift_bonus | 抬起阶段结束时离桌且双指夹住 +5 | 阶段事件 |
| **wd_clean（新）** | 撤离阶段结束时全程无指接触 +5 | 把稀疏信号放到原因附近 |
| 成功 | 回合末全部验收检查通过 +20 | 最终目标 |

**不加的：** reach/track（底座已经做对，只会加噪声，§8.6 修订 4 证实）；“模仿”项（消融里加上反而 82% → 71%）。

## 7. 怎么判断 PPO 是否成功（评估协议）

- 和以前所有结果**同一口径**：随机扰动（物体位姿、质量、摩擦）、种子 0–3 各 64 回合 = 256 回合，观测噪声固定种子。
- **配对**比较：同一种子同一环境下，扰动完全相同，所以可以逐回合比较 PPO 成功/失败 vs B1-se2、vs SAC-3。
- **McNemar 精确检验**：只看“一方成功一方失败”的回合数（赢/输），检验赢的是否显著多于输的。比直接比成功率更灵敏，因为相同的难易回合抵消了。
- 采用条件：PPO 对 B1-se2（171/256）显著更好，且对 SAC-3（210/256）不显著更差。

## 8. 答辩可能被问到的问题

1. *为什么不直接从零训 RL？* 630 步长回合、稀疏成功信号，从零探索几乎拿不到成功；残差从“已能成功 67%”起步。（论文还缺“从零 RL”基线，见 paper_plan §5.4。）
2. *为什么修正要有上限？* 安全（真机不会突然大动作）、可解释、并且防止 RL 学成“完全不像人”的动作。
3. *on-policy 和 off-policy 的区别？* 见 §4；一句话：PPO 只用新数据、稳但费样本；SAC 反复用旧数据、省样本但容易被 Q 的错误带偏。
4. *为什么 critic 能看特权信息？* 部署时只用 actor；critic 只在训练中帮忙估值。
5. *γ 是什么、为什么 0.995？* 见 §3、§5 的计算。

## 10. “从零 RL”基线（2026-11-30，章程 RQ1 的对照组）

**它是什么**：同一个仿真环境、同一个 PPO，但策略不再是“名义动作 + 小修正”，而是自己决定夹爪怎么走。用来回答“没有名义动作，RL 自己学得会吗、要多少样本”。

**出处**：
- Human2Sim2Robot（Lum et al., CoRL 2025）https://arxiv.org/abs/2504.12609 · 代码 https://github.com/tylerlum/human2sim2robot
  - 输入：一段第三人称 RGB-D 人类示范 + 扫描的物体网格。
  - 从示范取两样：物体 6D 轨迹（FoundationPose）、物体开始动之前的手姿态（抓前位姿，HaMeR → 重定向到 Allegro 灵巧手）。
  - 训练：IsaacGym 里 PPO 从零训练；每回合从抓前位姿附近开始；奖励 r = exp(−10·d)，d 是物体上 3 个锚点到参考轨迹的距离和；物体偏离 0.25 m 就重置。
  - 效果：7 个真机任务上比开环回放高 67%，比按物体位置变换的回放高 55%。
- X-Sim（Dan et al., 2025）https://arxiv.org/abs/2505.07096 ：Franka，同样用物体轨迹当奖励，完全不用人手信息。

**我们怎么实现**（`ResidualEnv(scratch=True)`）：

| 项 | 残差（PPO-2） | 从零（scratch） |
|---|---|---|
| 抓前 | 名义 + B1-se2 变换 | 相同（等价于“从抓前位姿开始”） |
| 从下降开始 | 名义 + 有界修正（±2 cm / ±10° / ±10 mm） | 策略自己积分指令（每步 ≤1 cm / 5° / 10 mm），没有名义 |
| 观测 | 含机器人名义动作 | 名义换成自己的指令 + 0.5 s 后的参考物体位姿 |
| 奖励 | 事件项为主（名义已提供动作） | 加稠密的物体轨迹跟随项（Human2Sim2Robot 式） |
| 探索噪声 | 0.1 | 0.5（从零学需要更大探索） |

**面试追问**

1. *为什么不直接跑 Human2Sim2Robot 的代码？* 它用 IsaacGym + KUKA + Allegro 灵巧手 + 自己的控制器，输入是 RGB-D。移植后比的是另一个任务。把它的核心配方（抓前位姿初始化 + 物体轨迹奖励）放进我们的环境，才是只改一个变量的对照。
2. *Human2Sim2Robot 自己说残差更差，你们为什么相反？* 它的残差底座是重定向出来的灵巧手关节轨迹，手姿估计一偏底座就差，而且没有给数字（只有单任务奖励曲线）。我们的底座 B1-se2 是按物体位姿变换的夹爪轨迹，在汤罐上本身有 67% 成功；Policy Decorator（ICLR 2025）指出残差需要底座有中等成功率才学得动，两边结论其实一致。
3. *从零基线公平吗？* 环境、扰动、观测噪声、成功判据、PPO 超参都相同；它还多拿了稠密奖励和抓前位姿。预算给两档：与残差相同、以及 4 倍。
4. *从零 RL 仍然用了示范，算“从零”吗？* 算“不用机器人名义动作”。示范只通过物体参考轨迹和阶段时钟进入，这与 Human2Sim2Robot、X-Sim 的定义一致。

## 参考文献

1. J. Schulman et al., “Proximal Policy Optimization Algorithms,” 2017. https://arxiv.org/abs/1707.06347
2. J. Schulman et al., “High-Dimensional Continuous Control Using Generalized Advantage Estimation,” ICLR 2016. https://arxiv.org/abs/1506.02438
3. T. Haarnoja et al., “Soft Actor-Critic,” ICML 2018. https://arxiv.org/abs/1801.01290
4. S. Fujimoto and S. Gu, “A Minimalist Approach to Offline Reinforcement Learning” (TD3+BC), NeurIPS 2021. https://arxiv.org/abs/2106.06860
5. T. Johannink et al., “Residual Reinforcement Learning for Robot Control,” ICRA 2019. https://arxiv.org/abs/1812.03201
6. T. Silver et al., “Residual Policy Learning,” 2018. https://arxiv.org/abs/1812.06298
7. L. Ankile et al., “From Imitation to Refinement — Residual RL for Precise Assembly” (ResiP), ICRA 2025. https://arxiv.org/abs/2407.16677
8. X. Yuan et al., “Policy Decorator,” ICLR 2025. https://arxiv.org/abs/2412.13630
9. K. Li et al., “ManipTrans,” CVPR 2025. https://arxiv.org/abs/2503.21860
10. Z. Mandi et al., “DexMachina,” 2025. https://arxiv.org/abs/2505.24853
11. ObjDex, 2024. https://arxiv.org/abs/2411.04005（会议未核）
12. A. Ren et al., “Diffusion Policy Policy Optimization” (DPPO), 2024. https://arxiv.org/abs/2409.00588
13. DemoBot, 2025. https://arxiv.org/abs/2601.01651（技术报告）
14. Video2Sim2Real, 2026. https://arxiv.org/abs/2606.08828（预印本）
15. L. Pinto et al., “Asymmetric Actor Critic for Image-Based Robot Learning,” RSS 2018. https://arxiv.org/abs/1710.06542
16. N. Rudin et al., “Learning to Walk in Minutes Using Massively Parallel Deep RL,” CoRL 2021. https://arxiv.org/abs/2109.11978

（作者名与会议信息写论文前逐条核对原文。）

### 10.x 从零 RL 基线的结果（2026-12-01）

汤罐、RGB 名义、256 个配对扰动回合：B1-se2 171，残差 PPO-2 246，从零（下降前接管）1 倍和 4 倍预算都是 0，从零（抓取位接管）最终存档 8、
训练峰值存档（3200 步）158。详见 `docs/paper_log.md` 2026-11-30 条。

- **问：从零 RL 为什么 4 倍预算仍是 0？** 答：碰倒罐子被罚、不碰还能拿到前半段物体轨迹奖励，策略停在“不碰”的局部最优；这是探索问题，不是样本量问题。
- **问：抓取位接管后为什么最终只有 8/256？** 答：抓、抬、搬、放都学会了（抬起 229/256），但松开后重新张开夹爪和干净撤离没学稳，训练成功率在 3200 步到 68% 后退化。残差有界（±2 cm/±10°/±10 mm），最差回到名义附近，没有这种退化。
- **问：158/256 和 246/256 的比较公平吗？** 答：对从零基线偏宽：它有抓取位、稠密奖励，并且挑了训练峰值存档；PPO-2 用最终存档。配对检验 90 比 2，p≈1.7e-24。限制是各只有一个训练种子、一个开发物体。
