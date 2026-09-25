# HOT3D 官方手部实验：输入条件与公开代码审查

本轮为只读源码审查，没有运行 UmeTrack，没有读取新的数据集真值，没有修改现有主备模型或评分结果。

## 初学者解释

二维手框是图像中圈出手的矩形。真实手框来自参考标注；预测框来自图像检测器，可能偏移或漏检。
手形描述个人骨骼长度等相对固定属性；手姿态描述当前弯曲和空间位置。给定个人真实手形仍需要预测姿态，但比同时猜手形拥有更多信息。
Quest 3 是设备名称，其黑白图像不是额外答案；双视角才增加几何观察。不能将设备名称、彩色与黑白差别、多视角混为一谈。
官方条件与我们的条件不同，误差不能直接用来排名；这不否定官方实验，它回答的是其指定条件下的问题。

## 已查到的输入路径

来源为 2026-09-25 在线读取的 main 分支，未固定提交；以下为当时源码行号，不声称已复现 HOT3D 论文权重。

| 文件 | 源码证据 | 含义 |
|---|---|---|
| run_eval_known_skeleton.py:61–70 | 读取 hand_model、gt_tracking；传给 gen_crop_cameras；hand_model 还传给 track_frame | 真实手形既用于裁剪又用于预测 |
| run_eval_unknown_skeleton.py:50–59 | gt_hand_model、gt_tracking 用于生成裁剪；min_num_crops=2 | 大小校准阶段仍依赖真值裁剪和至少两路有效视图 |
| run_eval_unknown_skeleton.py:100–109 | 同样以真值生成裁剪，随后用 calibrated_hand_model 跟踪 | 未知手骨架不等于无标注图像入口 |
| lib/tracker/tracker.py:99–126 | gen_crop_cameras 将 gt_hand_pose 传给 gen_crop_cameras_from_pose | 真值参与预测前处理，不只是末尾评分 |
| lib/tracker/tracker.py:189–241 | 输入图像、相机矩阵、可选骨架参数 | 相机转换和个人骨架是显式接口 |

## 本轮决策

不直接执行上述评估脚本作为 RGB-only 推理；不给现有主线接入真实手框、个人手形或真实手姿态。该限制来自项目既定输入约束，不是运行技术上不可能。

若未来实现纯图像适配，需用预测检测框生成裁剪、披露相机假设、选择不依赖个人真值的骨架处理，再单独锁定预测与评分。那是改变输入条件的适配实验，不能称为严格复现论文。

本轮不扩大手模型选型。主线目前的物体几何失败应依据 contact_cylinder_progress_2026-09-25.md 和对应真实图检查；不能借使用官方 CAD 绕过。

## 原始来源

- https://arxiv.org/html/2411.19167v2#S4.SS1
- https://github.com/facebookresearch/UmeTrack/blob/main/run_eval_known_skeleton.py
- https://github.com/facebookresearch/UmeTrack/blob/main/run_eval_unknown_skeleton.py
- https://github.com/facebookresearch/UmeTrack/blob/main/lib/tracker/tracker.py

尚未完成：公开权重与论文训练权重一致性核验、纯图像 UmeTrack 适配、同条件模型评估。没有新增模型精度或机器人执行结论。
