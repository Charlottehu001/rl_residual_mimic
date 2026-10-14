# 连接缝修复与形状失败的区分

本记录补充并更正 `grasp_candidate_selection_2026-09-22.md`：原始预测的非封闭状态是真实测量，但不能直接解释为缺失杯壁。以下修复不代表三维准确率提升或碰撞验收。

## 已执行

1. 查看第0/15帧实际送入TripoSR的RGB抠图：外轮廓与杯口可见，未发现明显整片杯壁被分割删除。细小分割误差仍未定量验证。
2. 从原预测PLY直接测量边连接，两份网格有36/41组四顶点边界。未读取GT、CAD、尺寸或相机参数。
3. 试验按坐标小数位合并：可减小断边，但第15帧保留5位小数时出现2条多面共用边，故不采用该试验结果。
4. 采用欧氏距离不超过3e-7模型单位的近重合顶点合并。阈值由本次数值诊断选择，不是通用参数；所有合并组的最大两点距离也必须不超过阈值，拒绝连锁远距离合并、面塌缩及重复面。

|参考输入|合并顶点|断边前→后|三角面前后不变|最大对应顶点位移|
|---|---:|---:|---:|---:|
|帧0|36|144→0|18272|2.384185791015625e-7|
|帧15|41|164→0|15720|1.1920928955078125e-7|

位移是模型归一化单位，不是米。没有增加或删除三角面。两份结果均闭合、无超过两面共边；源文件摘要保持不变。未检查全部自交和物理碰撞有效性，不能据此宣称可直接仿真。

## 真实可视化

- [数值诊断](../artifacts/rgb_only/grasp_selection_v1/connectivity_audit_v1/diagnostic.jpg)
- [修复前后连接数](../artifacts/rgb_only/grasp_selection_v1/connectivity_fix_v1/repair_summary.jpg)
- [修复后双参考形状旋转视频](../artifacts/rgb_only/grasp_selection_v1/connectivity_fix_v1/repaired_shape_comparison.mp4)
- [四角度形状对照](../artifacts/rgb_only/grasp_selection_v1/connectivity_fix_v1/shape_comparison.jpg)

旋转视频只是查看预测网格，不是真实多相机证据。两个网格分别居中，等比例坐标显示、共享观察角度；未做形状配准，不能由屏幕差异计算准确率。侧面偏薄和杯内深度不可靠仍存在。

## 核验与复现

运行环境为现有 `tools/hand_mesh_env`，无安装新依赖、无重跑网络。

```bash
tools/hand_mesh_env/bin/python -m perception.grasp_mesh_connectivity
tools/hand_mesh_env/bin/python -m perception.grasp_mesh_weld --self-test
tools/hand_mesh_env/bin/python -m perception.grasp_mesh_weld
tools/hand_mesh_env/bin/python -m perception.grasp_selection_delivery
```

前述诊断和修复命令拒绝覆盖已存在的各自输出目录。四项合成安全检查通过：重复顶点立方体连接、真实三角形开口保留、面塌缩拒绝、超阈值连锁合并拒绝。新视频36帧完整解码。修复网格保存后重读，连接统计一致。

## 下一门槛

连接修复已经完成，不继续把断边作为主要形状失败原因。接下来要用原始RGB证据验证外形厚度、杯内几何和跨帧一致性，再考虑物体位姿、手物共同尺度与接触。不能用补缝、自动封口、任意拉厚或已知CAD替代这项验证。本轮没有产生夹爪目标、没有新增Isaac执行，也未解决旧控制误差。
