# WP1-B：ROS2 到 Isaac Lab 外部控制验证

验证时间：2026-09-14。此验证**不使用** `--builtin-circle`；圆轨迹只由系统 ROS2 Rolling 进程中的 `ros2_circle_demo.py` 发布。

## 进程拓扑

```text
ros2_circle_demo.py (系统 Python 3.12, 50 Hz)
    -> /tcp_target, /gripper_cmd
ros2_bridge_node.py (系统 Python 3.12)
    -> localhost TCP JSON (5557；停止专项测试用 5560)
isaac_ros2_control.py (Conda isaaclab, Python 3.11)
    -> Isaac Lab Differential IK + Robotiq 驱动
    -> TCP JSON state -> ROS2 /tcp_pose, /joint_states,
       /gripper_state, /object_pose
```

ROS2 进程必须从一个未激活 Conda 的终端运行（或显式使用 `/usr/bin/python3`）；Rolling 的 `rclpy` 是 Python 3.12 扩展，不能由 `isaaclab` 的 Python 3.11 加载。

## 主验证结果

运行日志：`logs/wp1_b/20260914_172725/`（本地保留，因可再生而不提交）。

| 验收项 | 结果 | 证据 |
| --- | --- | --- |
| Isaac 端没有内置圆轨迹 | 通过 | 启动命令仅含 `--headless`，没有 `--builtin-circle`。 |
| 外部 TCP 圆轨迹 | 通过 | `/tcp_target` 平均 **50.003 Hz**，最小/最大间隔均约 20 ms。 |
| 外部夹爪命令 | 通过 | `/gripper_state` 读到 **0.0601 m**，位于 demo 的 0.085 m 与 0.035 m 开合命令之间。 |
| 状态反馈 | 通过 | 收到 13 个关节名称、位置与速度；也收到 TCP、夹爪和物体位姿。 |
| 状态发布速率 | 约 108 Hz 墙钟 | `/tcp_pose` 测得约 108 Hz；实现按每两个 100 Hz 物理步发布一次，即 50 Hz **仿真时间**。headless 仿真跑快于实时，故墙钟状态率更高；外部控制输入率为严格 50 Hz。 |

关节反馈中存在非零速度，且夹爪驱动关节位置处于中间开度，结合 50 Hz 外部 `/tcp_target` 发布证明运动来源是 ROS2 demo，而不是控制器内置轨迹。

## 停止外部发布后的行为

隔离运行使用 TCP 端口 5560，日志：`logs/wp1_b/20260914_173035_stop_final/`。

- demo 运行期间 TCP 位姿的 `y = -8.24 mm`；
- 停止 demo 后 3 秒：`y = -52.46 mm`，控制器仍在向最后一个已经接收的外部目标收敛；
- 停止后第 3 秒至第 5 秒，TCP 位置总位移仅 **1.17 mm**。

因此，停止发布后没有持续画圆；控制器保持最后一条外部目标并收敛。这符合安全的“保持最后命令”语义。所有验证进程已使用 `SIGINT` 正常停止，5557 与 5560 均已释放。

## 未在本步骤覆盖的范围

本步骤不涉及方块抓取、TCP 标定误差阈值，也不涉及 PPO 训练。这些留给后续 WP1 验收与 WP5。
