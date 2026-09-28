# HandFlow方向接入Isaac：首次空提与中部高度修复

已实际执行两次仿真：首次在空提后停止；第二次完成12阶段、5800物理步、29秒/580帧录像，严格检查8/10通过。完整验收未通过，不能宣称鲁棒成功或HandFlow优于原HaWoR。

入口：`artifacts/rgb_only/handflow_grasp_v1/index.html`。真实对照：`lift_comparison.jpg`、`withdraw_comparison.jpg`、`withdraw_motion.png`。原失败录像和日志保留在`isaac_v1/`，第二次在`isaac_midbody_v1/`。

## 做了什么，为什么

沿用HOT3D P0002_016222d1的68–73秒RGB、黄盖罐任务和第75帧；HandFlow是从视频预测三维手网格的模型。本次将原HaWoR手替换为已锁定的HandFlow预测，用拇指/食指顶点745/317连线产生两指夹爪的夹持方向。不再搜索焦距，使用原1991.2126像素假设版本；f600只是既有敏感性试验，不进入这次执行。

相对原映射，夹持方向变化11.83度、高度增加8.40毫米。物体深度沿用“锚定预测手”的规则，没有重新拟合形状。任务目标不是手指真实接触；单目尺度不确定，物体高0.1米、实心圆柱、质量0.1千克、摩擦0.9/0.7均为仿真假设。目标位置使用仿真物体落稳反馈，不是RGB世界位姿恢复。无数据集物体GT、附着或强制跟随。

首次按原规则限幅至中心上方20毫米，抬升时空提。停止于lift，保留5阶段、2500物理步和250帧录像，不把它当完整抓放。修复只将抓取中心及两接触参考点的高度设为中心0，其余方向、物体、控制和物理参数不变。这是看过失败后的任务规则调整，不是网络训练、盲测或手部精度改进。

## 真实结果与正确解释

- 修复后物体实际抬升、保持、横移10厘米、下降、松开、撤离，并最终独立留在桌面。
- 保持阶段最低离桌101.39毫米；相对夹爪最大位移0.00349毫米（200Hz仿真记录）。机器人还在收敛，不能把相对位移当世界稳定性或实际精度。
- 原报告放置位置误差10.84毫米是在after_release结束时测量，不是最终撤离后位置误差，也不是RGB预测误差。
- 撤离相对于after_release最后一个物理步：最大位移9.003毫米、最大轴线变化9.493度，超过原5毫米/5度标准；最终参考点竖直净空108毫米。
- **轴线变化不等于绝对倾斜**：撤离前偏离竖直9.087度，最终仅0.060度。真实轨迹更接近撤离过程中重新站直；不能仅凭指标说夹爪把物体碰歪，也未确认支撑/接触原因。
- 10项中8项通过不是80%成功率。release_drop含主动下降，不是松开自由落体距离。参考点间距36.5毫米小于圆柱直径57.9毫米的解释、完整接触力/穿透及重复扰动试验仍未完成。

保留HaWoR主/WiLoR备的已有选择；不把HandFlow提升为主模型，不开始residual。下一步应针对放置/释放时实际姿态及接触检查做有界修复，而非继续调焦距或扩模型。

## 复现与核验

在本工作区及已安装环境中：

```bash
tools/hand_mesh_env/bin/python -m perception.handflow_grasp_case --midbody
tools/hand_mesh_env/bin/python -m perception.handflow_grasp_delivery
```

第一条已有文件时仅验证一致性，不覆盖；第二条独立核验只变高度、输入摘要、5800步、保持及撤离指标、19个录像全部解码和页面链接。原始映射可在输出目录尚不存在时运行`python -m perception.handflow_grasp_case`生成，现有实验不覆盖。

实际仿真命令（重跑必须使用全新输出目录）：

```bash
env OMNI_KIT_ACCEPT_EULA=YES /home/jiajia/miniconda3/envs/isaaclab/bin/python -m perception.isaac_rgb_grasp \
  --case artifacts/rgb_only/handflow_grasp_v1/case_midbody.json \
  --output artifacts/rgb_only/handflow_grasp_v1/isaac_midbody_v1 \
  --drive-stiffness 80 --drive-damping 1 --place-offset-y 0.10 \
  --withdraw-after-place --headless --enable_cameras
```

每阶段保存并展示PNG/视频后，才创建`continue_after_<阶段名>`推进。运行时入口源码保存在`isaac_midbody_v1/entry_source.py`；交付审计保存执行案例、源码、报告摘要。该提交依赖本工作区既有圆柱/仿真组件（部分仍未跟踪），不是干净检出即可独立运行的软件发行包。本次仅提交HandFlow映射/交付/说明，避免夹带其他研究修改。
