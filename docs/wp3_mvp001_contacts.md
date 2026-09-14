# MVP-001：接触几何与平行夹爪候选

## 本步完成内容

对 clip-001889 的 15–85 帧（71 帧）恢复官方 UmeTrack 左手表面，在 object 30 的局部坐标系中计算最近三角面距离，提取多指近接区域并生成两指夹爪几何候选。这里读的是手物标注；不是 RGB 模型预测，也没有力传感器真值。

## 研究依据与复用边界

[ContactGrasp](https://contactdb.cc.gatech.edu/contactgrasp.html) 使用物体中心的接触表示，将示范意图转移到不同手型；这启发我们保存物体表面的接触位置。[ContactOpt（CVPR 2021）](https://openaccess.thecvf.com/content/CVPR2021/html/Grady_ContactOpt_Optimizing_Contact_To_Improve_Grasps_CVPR_2021_paper.html) 通过优化接触改善手物姿态，提示仅有视觉姿态标注不保证正确物理接触。

本步直接复用官方 UmeTrack 前向运动学、相机鱼眼投影和 trimesh 最近三角面查询。手指分区、距离阈值、法向筛选与夹爪方向是本项目可检查的工程基线，**没有运行或复现 ContactGrasp/ContactOpt 的完整优化器，不宣称 SOTA**。

## 计算规则

1. 世界系手顶点变到物体系：`v_object = R_world_object.T @ (v_world - t_world_object)`。
2. 用 rest-pose 手指关键点分配各指表面，并限制在远端/指尖 22 mm 邻域。该分区是解剖近似，可能混入侧面，不是人工标注指腹。
3. unsigned 最近表面距离小于 5 mm、每指至少 3 个顶点时记作近接。物体网格不封闭，不能用距离符号判断穿透；零距离也不证明有正确压力。
4. 将接触区域均值重新投影到物体三角面，得到各指代表点。拇指与另一指配对，要求两端法向与闭合线对向，最小方向余弦至少 0.8。法向朝向按物体质心修正，仅适合此近凸魔方的初步检查，不能直接推广到凹物体。
5. 接触跨度加 10 mm 接近余量必须不超过 85 mm。相同对侧指持续至少 5 帧后才记为持续候选，5 帧约 0.17 秒；这是时间连续性筛选，不是力学稳定证明。
6. 候选 x 轴为闭合方向；z 轴由手腕到接触中心的方向投影到 x 的正交平面得到；y=z×x。这**尚不是已标定的 Robotiq TCP 坐标系**。
7. 从持续候选中选择中心最接近中位中心的一帧，冻结其物体系位姿。运输阶段应使用 `T_world_object(t) @ T_object_candidate`，不要让每帧接触噪声直接驱动机器人。

## 结果

- 原始几何候选：第 35–66 帧，共 32 帧。
- 同一对侧指连续达到 5 帧后的候选：第 46–65 帧，共 20 帧。
- 持续候选为拇指—无名指侧，而非预设的拇指—食指。第 50 帧拇指/中指/无名指最小表面距离分别约 0.166/0.245/0.238 mm，食指约 39.46 mm。不能把这些亚毫米数值当作标注精度或接触力精度。
- 固定参考：第 55 帧；接触跨度 57.5486 mm，预抓开口 67.5486 mm，法向方向评分 0.9921。
- 持续候选中心最大偏离均值约 1.605 mm。
- 仅按两侧最小距离计数，2/5/10 mm 阈值分别得到 29/34/36 帧；这个敏感性计数未施加顶点数、法向和持续性全部筛选，不能与候选总数混用。

初步手指分区与非封闭网格可能导致穿透/接触歧义。后续必须在实际夹爪几何中检查接触面的空间位置、手指厚度、进入路径、桌面净空、TCP 标定和 Franka IK。当前 `robot_executable=false`，未发送机器人指令、未运行抓取或 PPO。

## 本地图像与视频

- `artifacts/hot3d/MVP-001/contact/contact_overlay.mp4`：红点为 5 mm 内的表面近接；黄线为临时候选；绿线为连续 5 帧后的候选。图像中可能包含遮挡后的几何投影，不是可见像素分割。
- `contact_validation.png`：上方各手指表面距离，下方候选时间范围；曲线仅显示 0–40 mm，范围外距离未丢弃。
- `grasp_candidate.png`：绿色为接触闭合线，橙色为抽象手指中心线。没有实际夹爪体积或碰撞几何。
- `contacts.json`：逐帧近接区域和候选；`summary.json`：数值汇总；`frozen_grasp.json`：物体系固定候选。

## 验证与复现

验证了 60 mm 合成盒的解析点面距离（外部点 10 mm、中心点 30 mm、表面点 0），以及全部 32 对候选的点在面上、中心/跨度一致、旋转矩阵正交和右手性、开口上限、连续性。接近前和撤离后没有候选。MP4 重新解码通过，共 71 帧，704×704。

```bash
PYTHONPATH=tools/hand_tracking_toolkit /home/jiajia/miniconda3/envs/isaaclab/bin/python scripts/extract_hot3d_contacts.py
/home/jiajia/miniconda3/envs/isaaclab/bin/python scripts/freeze_hot3d_grasp.py
```

沿用之前固定版本的官方手模型工具与现有 Conda 依赖，无新增依赖。派生产物保留本地，代码和结果说明进入 Git。
