# FreiHAND、DexYCB、OakInk 对本项目的适用性

核查日期：2026-09-18。此为官方资料和本地模型配置评估；没有在这三个新来源运行推理，没有开启标注评估。

## 决策

当前目标是从单路第一视角连续彩色视频预测手、物体及接触，之后才映射机器人。按这个目标：保留 HOT3D 主线，优先考察 OakInk2 第一视角作为新增来源；DexYCB 可做固定外部相机的补充对照；FreiHAND 用于静态手形专项。原版 OakInk 与 OakInk2 必须分别记录。

|来源|是什么|适合检查|不能由此证明|
|---|---|---|---|
|FreiHAND|单张彩色手图像及三维关节/表面参考标注；标准图像224×224|手形、手指弯曲；独立授权后计算关节/表面误差|第一视角完整场景找手、时间稳定性、手物完整操作|
|DexYCB|8台固定相机记录桌面抓物，提供彩色图、深度与手物标注；1000段约3秒动作|接近、抓住、抬起过程中的遮挡与跟踪；手物联合恢复的补充试验|头戴相机运动下的泛化、长任务完成；多视图数量不等于独立动作数|
|OakInk原版|OakInk-Image是手物互动视频；OakInk-Shape是三维抓握姿态集合；OakBase是物体部位与功能信息|物体种类、使用/拿起/交接等互动差异；图像部分用于预测测试|Shape里的现成手物几何不能作为RGB恢复结果；本次未确认原版头戴第一视角，不能计作第一视角主基准|
|OakInk2|包含一台第一视角、三台外部相机的双手复杂操作视频；30fps，848×480|更接近本项目的连续双手操作、遮挡、动作阶段|没有直接解决尺度、物体几何或接触准确性；标注仍需核查版本|

第一视角是相机随操作者观察动作；外部视角是相机从旁边拍摄。输入深度意味着额外读取每个像素到相机的距离，本项目禁用。多相机数据仅选定一路彩色流，禁止融合其他视角来冒称单目结果。

## 评价安排

在新来源上先冻结片段与固定取样规则，再运行已有五种模型；保存完整视频、相同时间点的局部原图/半透明轮廓、侧视图、空缺时间线。重点显示漏手、多余手、左右手混淆、指尖错位、遮挡和突跳。

现有指标仅输出比例、连续空缺、耗时及数据有效性，不是准确率。若以后独立获准使用正确答案评估，再加入找手精确率/召回率、二维关节误差、三维关节与表面误差、运动误差。不得用预测器相互一致冒充正确。三维手物网格距离只能是几何接近代理，不是传感器测得的接触或力。

FreiHAND标准图像已是小幅手部图像，不能与完整画面找手覆盖率直接混排；若预裁剪依赖标注，则不符合本项目严格从原始像素自主找手的主测试边界，应另列静态手形协议。官方给出的手尺寸也禁止输入推理。

## 预训练重叠

本地 WiLoR 权重配置 `tools/WiLoR/pretrained_models/model_config.yaml` 列出 FREIHAND-TRAIN；HaWoR权重配置 `tools/HaWoR/weights/hawor/model_config.yaml` 列出 DEXYCB_TRAIN。这些是训练来源证据，不能推定其测试片段已经泄漏，也不能宣称模型从未见过该数据集。HaMeR数据注册配置也有FreiHAND，但注册项本身不是某个权重实际训练记录。其余模型/来源精确交集待审计。零样本这里只表示不在本次示范上训练或微调。

## 下载与许可核查

- FreiHAND官网：研究用途、禁止商业使用；v2压缩包3.7GB，带标注评估包724MB。无需为了当前主线优先下载全套。
- DexYCB官网：CC BY-NC 4.0（署名、非商业）；总包119GB，可按参与者分包约12GB。固定外部视角补充价值明确，但不优先占用第一视角测试预算。
- OakInk-v1官方托管页：CC BY-NC-SA 3.0（署名、非商业、相同方式共享）；官网标注文件另有表单入口。
- OakInk2官网链接的数据托管页：CC BY-SA 4.0（署名、相同方式共享）；仓库约2.13TB，可按序列取包，应先取少量序列，不整库下载。官网仍标注预览状态，参考标注可能更新。数据许可不自动覆盖另需许可的MANO等模型资产。

## 官方来源

- [FreiHAND资料与许可](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html)
- [DexYCB资料与下载](https://dex-ycb.github.io/)
- [DexYCB采集论文](https://dex-ycb.github.io/assets/chao_cvpr2021.pdf)
- [OakInk项目](https://oakink.net/)
- [OakInk数据格式与划分](https://github.com/oakink/OakInk/blob/main/docs/datasets.md)
- [OakInk-v1许可元数据](https://huggingface.co/datasets/oakink/OakInk-v1/blob/main/README.md)
- [OakInk2项目](https://oakink.net/v2/)
- [OakInk2采集论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhan_OAKINK2_A_Dataset_of_Bimanual_Hands-Object_Manipulation_in_Complex_Task_CVPR_2024_paper.pdf)
- [OakInk2官方链接下载库](https://huggingface.co/datasets/kelvin34501/OakInk-v2/tree/main)
