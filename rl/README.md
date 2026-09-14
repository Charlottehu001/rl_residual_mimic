# RL 基线与参考轨迹接口

当前先复用 Isaac Lab 的 `Isaac-Lift-Cube-Franka-v0` 作为 GPU、PPO、日志和渲染链路的已验证基线。它不是最终的人类演示任务；最终任务在 WP4 产出 `reference.npz` 后，以相同的 RSL-RL 管线替换目标命令、观测和奖励。

## 已验证的短训练

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab
export OMNI_KIT_ACCEPT_EULA=YES
cd ~/repos/rl_residual_mimic
python ~/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Lift-Cube-Franka-v0 --num_envs 8 --max_iterations 1 \
  --video --video_length 40 --video_interval 1 --headless --seed 42
```

训练日志存放在 `logs/rsl_rl/franka_lift/<时间戳>/`。SSH/VS Code 工作流中请直接打开其中的 `videos/train/*.mp4`；不要依赖交互式 Isaac 视口。

## 同步观察 Isaac Sim

需要边运行边看时，在 VS Code 的集成终端执行：

```bash
cd ~/repos/rl_residual_mimic
bash scripts/live_wp1.sh
```

它会启动 WebRTC 直播的圆轨迹 IK 演示。打开 VS Code 的 **Ports** 面板并转发 `49100`；在你的本机 Isaac Sim WebRTC Streaming Client 中连接 `localhost:49100`。这个终端需要保持运行。直播用于交互理解；每个实验仍应额外保存 PNG 或 MP4，供回看与可复现验证。

## `reference.npz` 契约

`reference_trajectory.py` 定义 WP4 写入、WP5 读取的格式：

| 字段 | 形状 | 说明 |
| --- | --- | --- |
| `time_s` | `(T,)` | 严格递增的秒时间戳 |
| `tcp_pos_m`, `tcp_quat_wxyz` | `(T,3)`, `(T,4)` | base frame TCP 位姿 |
| `gripper_width_m` | `(T,)` | `[0, 0.085]` 的夹爪宽度 |
| `object_pos_m`, `object_quat_wxyz` | `(T,3)`, `(T,4)` | base frame 物体位姿 |
| `phase` | `(T,)` | 离散操作相位 |

后续环境的观测会加入当前相位、未来若干帧 TCP/夹爪/物体目标；主要奖励为物体位置、姿态与接触事件跟踪，TCP 与夹爪宽度仅作弱项。这一层不假定策略是残差网络。
