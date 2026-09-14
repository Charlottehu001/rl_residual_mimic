# WP1：Franka + Robotiq 2F-85 + ROS2

这个包提供单机器人 Isaac Lab 场景，而不是 RL 环境。它的职责是把与真机一致的**绝对 TCP 位姿**和**夹爪开口宽度（m）**变成仿真动作，并回传状态。

## 为什么是两个进程

本机的 Isaac Lab 是 Python 3.11；ROS2 Rolling 是系统 Python。两者不能安全地互相导入 `rclpy`。因此：

```text
ROS2 topics <-> ros2_bridge_node.py (system Python) <-> TCP localhost <-> isaac_ros2_control.py (Isaac Python)
```

TCP 仅是本机进程间适配层；对上游用户暴露的仍是 ROS2 话题。

## 话题契约

| 方向 | 话题 | 消息 | 单位 / 坐标系 |
|---|---|---|---|
| 输入 | `/tcp_target` | `geometry_msgs/PoseStamped` | 绝对位姿，`base_link`，m，四元数 `xyzw` |
| 输入 | `/gripper_cmd` | `std_msgs/Float32` | 夹爪开口宽度，m，范围 `[0, 0.085]` |
| 输出 | `/tcp_pose` | `geometry_msgs/PoseStamped` | 当前 TCP，`base_link`，m |
| 输出 | `/joint_states` | `sensor_msgs/JointState` | Isaac 资产原始关节名、rad、rad/s |
| 输出 | `/gripper_state` | `std_msgs/Float32` | 估计开口宽度，m |
| 输出 | `/object_pose` | `geometry_msgs/PoseStamped` | 蓝色 5 cm 测试方块的特权 world 位姿 |

Isaac 内部用 `wxyz`，ROS 用 `xyzw`；桥接脚本在边界处完成重排。

## 第一次运行：先验证 IK，不需要 ROS2

在终端 A：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab
export OMNI_KIT_ACCEPT_EULA=YES
cd ~/repos/rl_residual_mimic
python -m franka_robotiq_env.isaac_ros2_control --headless --builtin-circle
```

这会使用 Isaac Lab 已带的 `FRANKA_ROBOTIQ_GRIPPER_CFG`：它选择 `Robotiq_2F_85` USD variant，并配置驱动和 mimic/passive 关节；无需手工把 USD 拼到 Panda 上。

检查启动日志中的 `robot bodies`。当前 TCP 以 `panda_hand` 为参考，默认沿局部 `+Z` 偏移 0.165 m 到两指中心。这个值是**仿真初值，不是已验证标定**；用可视化画面确认后再固定。可临时覆盖：`--tcp-offset-z 0.165`。

## ROS2 全链路测试

在终端 A 启动 Isaac：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab
export OMNI_KIT_ACCEPT_EULA=YES
cd ~/repos/rl_residual_mimic
python -m franka_robotiq_env.isaac_ros2_control --headless
```

在终端 B 启动系统 ROS2 bridge：

```bash
source /opt/ros/rolling/setup.bash
cd ~/repos/rl_residual_mimic
python3 -m franka_robotiq_env.ros2_bridge_node
```

在终端 C 运行 50 Hz 圆轨迹与开合夹爪：

```bash
source /opt/ros/rolling/setup.bash
cd ~/repos/rl_residual_mimic
python3 -m franka_robotiq_env.ros2_circle_demo
```

在终端 D 检查状态频率与内容：

```bash
source /opt/ros/rolling/setup.bash
ros2 topic hz /tcp_pose
ros2 topic echo --once /joint_states
ros2 topic echo --once /gripper_state
ros2 topic echo --once /object_pose
```

`/tcp_pose` 的频率目标为 50 Hz；物理仿真以 100 Hz 步进。静态目标可直接用 `ros2 topic pub` 发布到 `/tcp_target` 和 `/gripper_cmd`。

## WP1 验收顺序

1. `--builtin-circle` 下无 ROS 的 IK 运行稳定；记录 TCP 视觉偏差。
2. 三终端 ROS2 链路中 `/tcp_pose` 达到约 50 Hz，且 `/joint_states`、`/gripper_state` 与 `/object_pose` 有数据。
3. 给一个固定目标，测量 TCP 跟踪误差；门槛是 `< 2 mm / 1°`。
4. 最后才做抓起测试：发送接近、闭合、抬升的序列，验证 5 cm 方块抬高 10 cm 后不掉落。

第 3–4 步不能仅凭代码宣称通过：需要在这台 GPU 主机实际运行并记录数值。若夹爪宽度的物理映射不准，先校准 `GRIPPER_CLOSED_JOINT_RAD`，不要改高层 ROS 接口。
