# A 机器人平台：Franka Panda + Robotiq 2F-85

## 是什么
- 机械臂：Franka Emika Panda，7 个转动关节（`panda_joint1..7`），协作臂。
- 夹爪：Robotiq 2F-85，两指平行夹爪，最大开口 85 mm（2F = two-finger，85 = 开口 mm）。
- 仿真资产：Isaac Lab 自带 `isaaclab_assets.robots.franka.FRANKA_ROBOTIQ_GRIPPER_CFG`（原 Franka Hand 换成 2F-85）。
- 控制接口：绝对 TCP 位姿（夹爪指尖中心的 6D 位姿）+ 夹爪开口宽度；仿真里用差分 IK 转成关节目标。

## 何时、为什么定下
- 2026-09-07 研究文档 `research_egocentric_residual_rl.md` 首行写明“硬件基线：Franka 机械臂（Cartesian impedance 控制器）”；
  2026-09-14 首个提交 `7a4ccdd` 即建立 `franka_robotiq_env/`（WP1：Isaac 中的 Franka + 2F-85）。项目开始前就定了，不是实验中选出来的。
- 原因（文档 §2.4）：实验室已有真机 Franka + Cartesian impedance 控制器、遥操作记录器（LeRobot 格式）、π0.5 微调流程，
  动作空间都是绝对 TCP + 夹爪开合；仿真接口与之一致，后续 sim-to-real（章程 RQ5，后续阶段）可以直接复用。
- 文档还写明“不做灵巧手；目标平台是 Franka 两指夹爪”。

## 对项目的影响
- 人手五指 vs 两指夹爪 = 身体差异（embodiment gap），正是残差 RL 要弥补的东西（RQ1）。
- 85 mm 开口 + 指尖比指垫中心低 20.6 mm → 物体尺寸规则（最短边 ≥ 30 mm、抓取宽度 < 80 mm）→ HOT3D 33 个物体只剩约 9 个可用（章程 §7）。
- 7 关节臂的可达性：物体旋转大时 IK 会翻腕、碰倒物体 → B1-se2r 的可达性回退（paper_log 2026-10-25）。

## 面试追问
- **为什么不用灵巧手，人手不是五指吗？** 目标是落地到实验室已有的真机；两指夹爪是工业/研究最常见末端。身体差异大正好是研究问题：残差学“这副身体怎么做到”。
- **为什么换掉 Franka 自带的手？** 2F-85 开口 85 mm，比原装 Franka Hand（约 80 mm）略大，并与真机配置一致（以实验室真机为准）。
- **用了绝对 TCP 而不是关节角，好处？** 与真机 Cartesian impedance 控制器接口一致；名义动作从人手位姿推出，天然是笛卡尔空间量。
- **夹爪限制了物体集，这算不算挑物体？** 规则由夹爪几何推出、对所有物体统一应用、在看测试结果前固定，通过规则的未用于开发的物体全部进测试集。
