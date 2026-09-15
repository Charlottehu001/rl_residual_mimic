# 原视频到机器人：逐步可视化与实现边界

本轮暂停孤立抓放和 PPO，解释 clip-001889 第 55 帧的来源与映射。全部图位于 `artifacts/hot3d/MVP-001/teaching/`，来自真实视频、现有几何及 Isaac 离屏渲染，不是生成式图像。

## 1. 人手姿态

`01_hand.png`：左为原 RGB，右为官方 UmeTrack 三维手表面（橙）和关键点（绿）的相机投影。读取 `__hand_shapes.json__` 的手型与 `000055.hands.json` 的关节角／手腕世界位姿，用官方 `forward_kinematics` 恢复表面和关键点；利用该帧鱼眼相机模型投影。没有运行 RGB 姿态预测网络。遮挡后的标注也可能投影出来，不等于可见性分割。参考[官方工具包](https://github.com/facebookresearch/hand_tracking_toolkit)。

## 2. 接触估计

`02_contact.png`：同一帧原图对照现有接触结果。红色是手部远端区域距物体三角表面小于 5 mm 的顶点，绿色连接持续候选的两个物体表面代表点。每指至少 3 个顶点、法向方向评分至少 0.8、同一对侧指连续至少 5 帧。选中拇指—无名指侧，跨度约 57.55 mm。

这是基于标注几何的无符号距离启发式，不是从 RGB 预测接触，不是压力或力闭合证明。复用现有 `extract_hot3d_contacts.py` 输出，未重新实现接触算法。网格不封闭，不能靠距离符号排除穿透。

## 3. 物体网格

`03_mesh_projection.png`：现成 `obj_000030.glb` 按同一帧的标注位姿投影回原图（青色顶点）；`03_mesh_3d.png`：模型本体。不是从本段 RGB 重建的网格，原始纹理未重现。投影包含背面／被手遮挡点，不是分割。标注轨迹可以读取，但未知视频的物体重建和位姿追踪尚未完成。

## 4. 从人手到抽象夹爪

`04_mapping.png`：左是同帧人手与物体，右是抽象两指中心线，两侧保留完全相同的物体系接触点。保留两点中点、闭合线和跨度，不逐关节复制人手。预抓开口为 57.55+10=67.55 mm。手腕方向提供初始接近提示，之后可以因桌面和机器人结构调整。

关键变换：`p_object = R_world_object.T @ (p_world - t_world_object)`。把手、物体及接触统一到物体系后，再共同变换到人为布置的仿真物体位姿；这不是现实相机到机器人外参标定。

## 5. Isaac 中的人手

`05_isaac_human.png`：同帧恢复的人手网格与物体已在 Isaac 中显示。人手没有刚体或碰撞，不是重新预测出的手；为了并排教学，人手及对应物体整体沿世界 Y 平移 0.28 m，不改变物体相对关系。运行脚本在此暂停，展示和解释之后才回车继续。

## 6. Isaac 中的实际机器人映射

`06_isaac_robot.png` 与 `06_isaac_both.png`：实际 Robotiq 和人手的对应关系。候选的闭合 X 轴映射到 panda_hand 的 Y 轴；接近方向取向下在闭合轴正交平面上的投影。用现有 IK 和仿真指垫几何反馈校正中心与开口。

H1/H2 和 R1/R2 分别是人手组／机器人组的同一对物体相对目标；红色为拇指侧，紫色为无名指侧，绿线是闭合线。为了不被模型遮挡，额外按离屏相机内外参绘制透视投影标记，**忽略遮挡，表示目标而非检测到的接触**。`*_raw.png` 保留无投影标记的原始渲染。

物体固定、物体碰撞关闭，只有静态几何教学。本轮没有完整动作轨迹重定向、动态抓放或 PPO。亚毫米中心误差只反映对视觉指垫代表点的拟合，不表示真实标定精度。

## 复现与检查

在仓库根目录逐次执行，查看每一步图片后再执行下一项：

```bash
PYTHONPATH=tools/hand_tracking_toolkit /home/jiajia/miniconda3/envs/isaaclab/bin/python scripts/teach_hot3d_mapping.py hand
PYTHONPATH=tools/hand_tracking_toolkit /home/jiajia/miniconda3/envs/isaaclab/bin/python scripts/teach_hot3d_mapping.py contact
PYTHONPATH=tools/hand_tracking_toolkit /home/jiajia/miniconda3/envs/isaaclab/bin/python scripts/teach_hot3d_mapping.py mesh
PYTHONPATH=tools/hand_tracking_toolkit /home/jiajia/miniconda3/envs/isaaclab/bin/python scripts/teach_hot3d_mapping.py mapping
OMNI_KIT_ACCEPT_EULA=YES /home/jiajia/miniconda3/envs/isaaclab/bin/python -u -m franka_robotiq_env.isaac_mapping_lesson --headless --enable_cameras
```

Isaac 输出 `[CHECKPOINT]` 后等待回车；先展示人手图。输出 `[RESULT]` 表明最终图和报告写完，若关闭插件滞留可用 Ctrl-C 结束。

所有步骤固定同一第 55 帧，避免混用第 50 帧接触与第 55 帧候选。源码及教学说明纳入版本管理，数据及图像遵循现有 artifacts 忽略规则，保留本地。
