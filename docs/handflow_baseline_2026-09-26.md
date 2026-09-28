# HandFlow接入与相机对照：没有证据替换主模型

用户明确授权新增HandFlow这一项候选，服务HOT3D→Isaac基础方案。已有简化圆柱十阶段抓放已完成；本实验不替换其输入或重新执行机器人。

## 实际完成

固定此前人工选择的HOT3D官方RGB预览P0002_016222d1，68–73秒150帧右手。初始假设焦距hypot(1408,1408)=1991.21；后续独立条件采用作者demo默认600。两轮各150帧×778顶点预测保存并锁定。未训练、未读取GT或相机标定。既有五模型评分与预测锁未改。

先展示真实裁剪，再展示第75帧偏大失败、第0帧复核和作者默认焦距对照。第75帧两模型预测网格跨度接近，但HandFlow中位深度0.583、HaWoR1.110（模型坐标，非真实距离）。默认600投影缩小，仍有指尖/手腕偏差；没有三维精度改善证据。保留HaWoR主、WiLoR备，不将本次输出送给夹爪。

150/150右手检出不是准确率，末帧右手已拿另一瓶。不能把全部帧当持续抓罐。预训练交集未知。本轮不同模型采用各自作者裁剪，不是旧统一裁剪六模型排名。

## 入口与检查

教学入口 `artifacts/rgb_only/handflow_baseline_v1/index.html`。
两轮最终视频分别为 `handflow_baseline_v1/review/synchronized_30fps.mp4`、`handflow_baseline_f600_v1/review/synchronized_30fps.mp4`。
初版误用25fps的`synchronized.mp4`保留；最终依据RGB清单30fps修正，只改播放速度，不改预测。

交付脚本验证：原图/清单/权重/预测/前端缓存摘要、网格有限值与正深度、三角面索引、两轮非相机前端字段逐项完全一致、相机焦距比例、两个视频全帧解码和帧率、网页链接。通过仅表示完整性与受控对照，不是准确率。

## 版本和适配

- 官方HandFlow提交 `67fa7df536db233408fe6270ca5d2de28d5959c3`；权重revision `3ca50e4afececc8a7bc361b74954c77307bd0a5f`，文件摘要在各protocol.json。
- manopth提交 `4f1dcad1201ff1bfca6e065a85f0e3456e1aa32b`，使用用户合法MANO。依赖lmdb2.3.0、torchdiffeq0.2.5仅安装tools/handflow_deps；复用hand_mesh_env，不改Isaac环境。
- 官方检测、裁剪、图像特征、16帧/重叠2帧/3步vblend推理与解码。适配本地模型路径、旧依赖兼容。随机种子20260925，离线使用未来帧。
- HaMeR无缺失学习参数；HandFlow除作者未打包的前端骨干外无缺失/额外权重键。已加载前端单独产生真实特征缓存；推理中冗余未加载骨干替换为抛错模块，禁止使用随机特征。
- 自有网格投影替代官方PyTorch3D显示，不修改预测；蓝色不区分真实遮挡，不能用作可见区域/接触。
- 默认600为看到初始失败后固定的作者默认值，不是盲测，也不是自动相机估计；不继续扫参挑结果。
- 下一技术问题是相机假设/平移接口和公平评分，不扩大手模型集合。已有圆柱抓放仍需其自身接触/穿透/撤离检查，不能由此手模型实验代替。

## 重现顺序

在项目根目录，以 `tools/hand_mesh_env/bin/python -m` 为命令前缀：

1. `perception.handflow_baseline prepare`；先展示input_crops.jpg。
2. `perception.handflow_baseline infer`；已有预测拒绝覆盖。
3. `perception.handflow_review`；展示固定图后添加`--video`。
4. `perception.handflow_baseline camera_variant --author-camera`，再`perception.handflow_baseline infer --author-camera`。
5. `perception.handflow_review --author-camera`；展示后添加`--video`。
6. `perception.handflow_delivery`核验并生成页面。

Git分支codex/handflow-baseline，只提交本次文件，保留其他未提交工作；tools和artifacts不入Git。
官方来源：https://github.com/mxxu00/HandFlow ，https://huggingface.co/mxxu00/HandFlow 。
