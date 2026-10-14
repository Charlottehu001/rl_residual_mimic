# 圆柱抓放：撤离结果与接触边界

本次核验已有仿真记录，没有重新训练网络或重跑仿真。模型仍是HaWoR主、WiLoR备，输入仍为HOT3D黄盖罐RGB示范。执行使用RGB拟合比例的假设实心圆柱，而非数据集CAD；高度0.10m、质量、摩擦及落稳后的仿真定位均是明确的仿真假设/反馈。

## 先看结果

- [逐阶段说明](../artifacts/rgb_only/contact_cylinder_v1/isaac_withdraw_v1/explained.html)
- [7秒撤离视频](../artifacts/rgb_only/contact_cylinder_v1/isaac_withdraw_v1/withdrawal_only.mp4)
- [29秒完整视频](../artifacts/rgb_only/contact_cylinder_v1/isaac_withdraw_v1/continuous.mp4)

完整执行12阶段5800物理步。原10阶段的4800条物体XYZ与旧baseline完全相同；没有比较全部机器人状态。新增上撤3秒、观察2秒中，物体最大移动0.827mm，轴向变化0.812度，最终仍独立立于桌面。最终XY位置误差2.200mm是相对仿真放置目标，不是RGB恢复精度。四项撤离检查通过；这只是单案例，不是鲁棒成功率。

## 为什么还不宣称接触正确

[保存坐标诊断图](../artifacts/rgb_only/contact_cylinder_v1/isaac_withdraw_v1/pad_reference_audit/reference_points.png)展示夹指参考点与圆柱截面关系，不是渲染的接触力。

闭合末参考点投影间距41.779mm、三维距离41.833mm，都小于圆柱直径57.888mm，不能仅归因于投影。两个参考点在径向上位于圆柱内部11.028/3.881mm。但这些点是初始化时夹指网格窄带顶点均值，并非物理引擎的实际接触点；不能把数值直接报告为穿透深度。

下一步应检查真实碰撞表面与接触记录，分辨参考点定义/坐标变换和碰撞设置问题。不要以调手模型或大规模搜索几何绕过这个检查；也不要因这项未决问题抹掉已完成的抓放撤离演示。

复现：`tools/hand_mesh_env/bin/python -m perception.withdrawal_delivery`；`tools/hand_mesh_env/bin/python -m perception.pad_reference_audit`。二者只处理保存记录，不启动仿真。
