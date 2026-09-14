# WP1：外部 ROS2 TCP 控制录像

本录像是为 SSH / VS Code 工作流保存的本地验证产物；它不需要 Isaac Lab livestream、WebRTC 或远程 viewport。

- 视频：[external_ros2_tcp_circle.mp4](../artifacts/wp1_ros2_tcp_demo/external_ros2_tcp_circle.mp4)
- 三帧预览：[timeline_preview.png](../artifacts/wp1_ros2_tcp_demo/timeline_preview.png)
- 录制命令：`scripts/render_wp1_external_control.sh`
- 输出规格：640 × 480、20 fps、240 帧、12 秒仿真时间。

## 画面中发生了什么

蓝色方块是场景中的静态参考物。白色 Franka 手臂的末端（TCP）在方块前方沿一个小圆运动，夹爪每两秒在开（0.085 m）与合（0.035 m）命令间切换。录像中的命令不是 `--builtin-circle` 在 Isaac 进程内部生成的：脚本同时启动系统 ROS2 的 `ros2_circle_demo.py` 与 `ros2_bridge_node.py`，经本机 TCP `:5557` 送入 Isaac Lab。

三帧预览依次为 0.00、5.95、11.95 秒；机械臂姿态改变而方块保持原位。它把抽象的数据链路对应到了可见的机械臂运动。

```text
ros2_circle_demo.py (50 Hz TCP / 夹爪命令)
        -> ros2_bridge_node.py
        -> TCP JSON :5557
        -> Isaac Lab Differential IK
        -> 本地 MP4 相机帧
```

## 这验证了什么

它验证在无交互式远程渲染的条件下，我们能把外部 ROS2 TCP 目标转化为 Isaac Lab 中可见、连续的机械臂运动，并保存为可复查的视频。结合 WP1-B 的话题频率测量，外部目标的发布频率为约 50 Hz。

## 这还不能证明什么

这不是抓取，也不是 PPO 已经学会控制。方块没有被接触或移动；视频也不替代实体机器人上的 TCP 标定、安全边界或延迟测试。这些是后续阶段的独立验收项。
