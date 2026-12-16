# 论文实验记录（P2 物体感知：尺度恢复）

按时间追加。每条记录：做了什么、为什么、结果、局限、对论文的意义。GT 只在隔离评估步骤读取。

## 2026-10-19 SAM 3D 在 HOT3D 开发物体上的尺寸偏大问题

**设置**：4 个开发物体（can_soup 10、bottle_mustard 13、carton_milk 17、food_vegetables 21），每物体 1 帧 HOT3D Aria RGB。
- 选片：用 GT 物体运动自动筛"放着→单手拿→放着"片段。这是用户批准的设计期用法，章程 v1.3。
- 掩码：Grounding DINO tiny + SAM ViT-B，类别文字提示。
- 要披露的人工干预：
  - food_vegetables 的输入帧由人工选定（第 85 帧，手持中），提示看结果后改为 `a small green box.`；
  - carton_milk 的身份由人工看图确认；
  - 1921 号片段误分到留出物体 carton_oj，该结果已作废（`artifacts/sam3d_v1/dev_runs/carton_milk_1921_113/INVALID.md`）。

**评估**（隔离）：对称 Chamfer 距离，先做相似变换 ICP 对齐（24 个初始朝向）；另比较轴对齐尺寸，即单位网格 × SAM 3D 输出 scale，与 CAD 尺寸对比。

### 实验 1：鱼眼原图 vs 去畸变针孔图（只读相机内参，用户批准）

- **校正方法**：`perception/undistort_aria.py`，用 projectaria_tools 把 FISHEYE624 转为线性（针孔）模型，焦距取原焦距约 609 px，图像 1408²。
  - 掩码用最近邻随图变形，不重新分割。
  - 种子 42 不变，所以两组之间只有相机模型不同。
- **结果**：尺寸偏大倍数（三向比值几何平均）

| 物体 | 鱼眼 | 针孔 |
|---|---|---|
| 芥末瓶 | 1.48 | 1.26 |
| 罐头 | 1.58 | 1.53 |
| 牛奶盒 | 1.58 | 1.36 |
| 蔬菜盒 | 1.91 | 1.68 |
| **平均** | **1.64** | **1.46** |

  - Chamfer 基本不变：形状不受相机模型影响。
- **诊断**（GT 只用于评估）：SAM 3D 内部点云中物体表面中位深度，鱼眼 1.03–1.29 m，针孔 0.90–0.96 m；GT 物体中心深度只有 0.51–0.69 m。
  - 尺寸偏大倍数与深度偏远倍数大致对应，蔬菜盒两者都最大。
  - 点云隐含焦距：鱼眼 365–453 px，针孔 334–390 px，真值 304 px（704 px 内部分辨率下）。
- **结论**：鱼眼是次要因素。主要误差是单目深度把手持物体估远了约 1.3–1.8 倍。

### 实验 2：针孔图 + 已知水平视场角（FOV）输入 MoGe

- **做法**：`perception/sam3d_run.py --fov`，把内参算出的 fov_x≈98.2° 传给 SAM 3D 内部的深度模型 MoGe（v1，`Ruicheng/moge-vitl`），不修改 SAM 3D 源码。
- **结果**：
  - 点云隐含焦距 310–325 px，接近真值 304；物体深度 0.71–0.84 m，更近了。
  - 但输出网格的 scale 与实验 1 完全相同（相同到 4 位小数），只有 translation 的 z 变小。
- **解释**：SAM 3D 的物体尺寸预测与深度图的绝对尺度脱钩。给对焦距只改变放置距离，不改变物体大小。
  - 因此这时 scale/z 的比值不再和图像投影自洽。比如蔬菜盒 0.174 → 0.224。
- **论文意义**：单图 3D 生成模型不能直接给出米制尺寸；相机内参也解决不了。米制尺度必须来自外部、与物体无关的参照。下一步用 RGB 估出的人手当尺子（用户已批准）。

### 实验 3：人手当尺子（用户批准，2026-10-20）

- **规则 v1（事前写定，见 `perception/hand_ruler.py` 文件头）**：
  - 取 16 帧去畸变图；WiLoR 检测手，选离物体掩码最近的手。
  - HaWoR 用真实针孔焦距估出手的米制三维网格。
  - Z_hand = 投影离掩码最近的 50 个手顶点的深度中位数。
  - k = Z_hand / Z_obj，Z_obj 是 SAM 3D 点云在掩码内的深度中位数。物体尺寸 × k。
- **规则 v2（看完 v1 开发结果后新增，需披露）**：比较同一批物理点。k = 中位数[所有手顶点的 HaWoR 深度 / 该像素上 SAM 3D 点云深度]。
- **结果**（尺寸比值，几何平均；GT 仅评估）：

| 物体 | 针孔（实验 1） | 手尺 v1 | 手尺 v2 |
|---|---|---|---|
| 罐头 | 1.53 | 0.83 | 0.96 |
| 芥末瓶 | 1.26 | 0.81 | 0.83 |
| 牛奶盒 | 1.36 | 0.76 | 0.76 |
| 蔬菜盒 | 1.68 | 0.94 | 0.96 |
| **平均** | **1.46** | **0.83** | **0.88** |
| **平均 \|ln 比值\|** | **0.37** | **0.18** | **0.14** |

- **HaWoR 手腕距离 vs GT 手腕距离**：0.473/0.513、0.565/0.619、0.551/0.562、0.511/0.531 m，偏近 2–9%。HaWoR 的训练配置包含 HOT3D，不能当未见数据结论。
- **剩余误差**：
  1. 手估计略偏近；
  2. v1 用指尖深度代表物体，指尖在物体前表面，物体中心更远；
  3. 牛奶盒、芥末瓶本身形状偏胖、偏矮：长轴 ×0.58–0.63，几何平均掩盖了形状比例误差。
- **局限**：只有 4 个物体、每个 1 帧。v2 是看过开发结果后设计的。
- **冻结（2026-10-20，用户回复"ok"同意）**：v2 定为正式尺度规则，冻结说明写在 `perception/hand_ruler.py` 文件头，此后不再修改。留出物体测试只用 v2，v1 的数字作为事前规则的对照一起报告。
- **图**：`artifacts/sam3d_v1/hand_ruler/scale_fix_chart.png`、`artifacts/sam3d_v1/hand_ruler/hand_ruler_sheet.jpg`。数据在 `artifacts/sam3d_v1/hand_ruler/gt_eval_hand_ruler.json`。

### 实验 4：最小 6D 跟踪，光流 + PnP（用户批准，2026-10-20）

- **规则 v1（事前写定，见 `perception/track_object_6d.py` 文件头）**：
  - 物体用 SAM 3D 网格 × 手尺 v2 校正成米制。起始帧旋转沿用 SAM 3D 的输出；平移在真实内参下重新拟合，让网格轮廓对齐预测掩码（IoU 0.60 → 0.80）。
  - 在轮廓内取角点，用渲染深度反投影成物体上的三维点。
  - 逐帧做 LK 光流（带前后向一致性检查），再用 PnP-RANSAC 求位姿。
  - 内点太少时在当前位姿下补点；内点少于 8 个判定为丢失，丢失后不补位姿。
  - 手上的像素没有剔除（需披露）。
- **数据**：罐头 clip 2029 全部 150 帧，从第 72 帧（手持帧）向前、向后两个方向跟踪。
- **结果**（GT 仅用于隔离评估，`scripts/eval_track_6d.py`）：
  - 有位姿的帧：67/150（第 59–126 帧）。
  - 向后：第 59 帧的 HOT3D **原始图像**里罐头被隐私打码的灰块盖住，跟踪在这里中断。这是数据问题，不是算法问题。
  - 向前：第 127 帧（倒进碗里，有运动模糊）丢失。
  - 第 60–95 帧（物体在架子上、刚被拿起、运动慢）：漂移 ADD 3–40 mm，明显好于"不跟踪"（20–90 mm）。
  - 第 96 帧之后（举起，0.5 秒内离相机从 0.62 m 拉近到 0.34 m）：预测距离跟不上，ADD 增大到 200–600 mm，后期比不跟踪还差。
  - 起始帧中心误差 40 mm，主要是深度偏远约 6%。
- **诊断**：
  1. 罐头在画面里只有约 70 px，单目 PnP 对深度不敏感。
  2. 补点时用的是当前（已经错的）位姿，误差被固化。
  3. 运动模糊，加上手指上的点混进来。
- **局限**：只有 1 个物体、1 段视频；圆柱体绕自身轴的旋转有歧义。ADD 是相对起始帧的漂移，不含起始位姿误差。
- **图**：`artifacts/sam3d_v1/track_v1/can_soup_2029_072/track_error_chart.png`、`track.mp4`、`gt_convention_check.jpg`。

### 实验 5：跟踪 v2，SAM2 轮廓校正（用户授权两小时自主推进，2026-10-20）

- **规则**：各版本都写在 `perception/track_object_6d.py` 文件头，均为看过 v1 结果后、运行前写定，需披露。
  - **v2a**：用 SAM 2.1 tiny 把起始帧的预测掩码向前、向后传到每一帧（`perception/sam2_propagate.py`）。每帧在 PnP 之后，只调平移，让网格轮廓和掩码的 IoU 最大。光流失败但掩码可用时，用掩码恢复位置，朝向沿用上一帧。
  - **v2b**：v2a + 补点只取在掩码内的点。
  - **v2c**：v2a，但对齐目标改为掩码的凸包。手指挡在物体前面会在掩码上留下缺口，凸包能把外轮廓补回来。
  - **v2d**：v2c + 最多允许连续 3 帧没有位姿，这些帧标为空缺、不补位姿。原因是 SAM2 偶尔会单帧丢失掩码，蔬菜盒第 52 帧还出现过一帧画面异常。
  - **失败尝试**（保留记录）：WiLoR 手框 + SAM 生成手部掩码，结果常常盖到架子、瓶子甚至物体本身，没有使用（`perception/hand_masks.py`、`track_v1/can_soup_2029_072/hands/hand_object_sheet.jpg`）。
- **理想感知诊断**：`v2c_oracle` 用 GT 尺寸（CAD 三向尺寸的几何平均）缩放网格，其余与 v2c 完全相同。GT 只进这个标注过的诊断组。
- **结果**：4 个开发物体，各 1 段 150 帧；GT 仅用于隔离评估。完整表格见 `artifacts/sam3d_v1/track_summary/tracking_summary.md`。

| 物体 | v1 有位姿帧 / 中心误差 | v2d 有位姿帧 / 中心误差 | v2c + GT 尺寸（诊断） | 手尺 v2 尺寸比 |
|---|---|---|---|---|
| 罐头 | 67 / 164 mm | 100 / 39 mm | 90 / 36 mm | 0.96 |
| 芥末瓶 | 150 / 100 mm | 150 / 137 mm | 150 / 40 mm | 0.83 |
| 牛奶盒 | 134 / 100 mm | 136 / 167 mm | 136 / 53 mm | 0.76 |
| 蔬菜盒 | 55 / 50 mm | 106 / 68 mm | 107 / 57 mm | 0.96 |

- **主要发现**：
  - 用轮廓定深度时，网格尺寸误差会一比一地变成深度误差：网格偏小 x%，物体就被放近约 x%。芥末瓶和牛奶盒的预测距离一直比 GT 近 15–25%。
  - 换成 GT 尺寸后，芥末瓶误差 137 → 40 mm，牛奶盒 167 → 53 mm。说明 v2 跟踪本身可用，剩余的大头误差来自尺寸。
  - 罐头的尺寸几乎准确（0.96），v2 把它被快速拉近的那一段从 200–600 mm 修到 3–50 mm。
  - v1 在芥末瓶、牛奶盒上的中心误差反而较低，这不能说明 v1 更好：v1 的深度会漂移，正好部分抵消了尺寸偏小。它的相对漂移（ADD）在芥末瓶上更大（96 vs 70 mm）。
  - 手抓握的阶段（物体被手大面积遮挡），v2 仍会把物体推远约 50–100 mm（罐头第 75–93 帧、牛奶盒第 35–60 帧）。
- **候选尺度规则 v3（只做了探索，没有采用；冻结的 v2 不变）**：做法是让轮廓对齐后网格的前表面正好位于 HaWoR 指尖的深度（`scripts/explore_scale_v3.py`）。
  - 尺寸比：芥末瓶 0.98、牛奶盒 0.92、蔬菜盒 1.06，但罐头变成 0.74。
  - 平均 |ln| 0.135 → 0.117，提升有限，而且罐头明显变差。不建议采用。
- **局限**：
  - 每个物体只有 1 段视频。动作片段可能跨越多个 150 帧的 clip，这里只跟踪了单个 clip。
  - 各版本的平均值来自各自有位姿的帧，帧集合不同。
  - 旋转误差受对称性影响，罐头绕轴的旋转无法观测。
- **图**：
  - `artifacts/sam3d_v1/track_summary/tracking_summary.png`
  - `track_v2c/can_soup_2029_072/compare_variants.png`
  - `track_v2c_oracle/{bottle_mustard,carton_milk}*/compare_variants.png`
  - `track_v2d/*/track.mp4`
  - 每个物体的 SAM2 掩码总览：`track_v1/*/sam2/sam2_sheet.jpg`

### 实验 6：SAM 3D vs InstantMesh 形状对比（章程 P2 要求，2026-10-20）

- **设置**：4 个开发物体，使用与 SAM 3D 完全相同的去畸变 RGB 和预测掩码。
  - InstantMesh 输入是掩码外框加 15% 边距裁出的 RGBA 图，再按作者的预处理。物体在原图里只有约 100 px，这对 InstantMesh 不利，需要披露。
  - 使用项目原 baseline 的直接网格版（instant-mesh-large），Zero123++ 75 步，seed 42，不训练。
  - 原脚本 `perception/instantmesh_run.py` 被旧冻结协议记录了哈希，所以不改它。改为通过 `perception/instantmesh_p2.py` 只替换输入目录检查和离线权重路径。
- **评估**：隔离 GT，与实验 1 相同的相似变换对齐 + Chamfer。

| 物体 | SAM 3D Chamfer (mm) | InstantMesh Chamfer (mm) | InstantMesh 三边比例（GT） |
|---|---|---|---|
| 罐头 | 1.67 | 4.49 | 0.91:0.93:1（0.80:0.86:1） |
| 芥末瓶 | 5.28 | 8.57 | 0.69:0.89:1（0.32:0.44:1） |
| 牛奶盒 | 6.91 | 11.76 | 0.97:0.97:1（0.38:0.38:1） |
| 蔬菜盒 | 0.88 | 7.82 | 0.16:0.97:1（0.21:0.70:1） |

- **结论**：
  - SAM 3D 在 4/4 个物体上形状误差更小，Chamfer 是 InstantMesh 的 1/9 到 1/1.6。
  - 从图上看，InstantMesh 的罐头是一段没有盖子的开口筒，牛奶盒接近正方体，芥末瓶是团块。
  - InstantMesh 没有米制尺度，所以不比较尺寸。
- **局限**：每个物体只有 1 张图，未做跟踪对比。图：`artifacts/sam3d_v1/instantmesh_dev/sam3d_vs_instantmesh.jpg`。

---

# 论文实验记录（M1 名义基线 B0，GT 名义）

## 2026-10-22 M1：GT 名义动作在扰动下的开环成功率 B0

**服务**：章程 §8 M1；RQ1（名义开环 vs 残差）的对照组；RQ2 扰动维度的基线。

**设置**（`docs/m1_plan.md` §3、§6）
- 物体：罐头 10（片段 2036，左手）、牛奶盒 17（2075，右手）、BBQ 瓶 14（2349，左手）。芥末瓶 13 无单手示范改为 BBQ 瓶；蔬菜盒 21 判定夹爪不可执行（章程 v1.4）。
- 名义：`rl/m1/gt_nominal.py`，GT 物体轨迹 × 物体系固定抓取位姿（GT 拇指/食指尖），夹爪几何可行性搜索选倾斜角和高度；搬运路径等比缩放到半径 0.15 m、中点 (0.55, 0)。标注 `nominal_source=gt`，只进“理想感知”组。
- 回放：`rl/m1/b0_eval.py`，Isaac Lab 并行环境，开环、无物体反馈、无残差。物理 400 Hz，solver 64/4，夹爪 17/1/6 Nm。
- 扰动：随机组 XY 半径 5 cm、yaw ±30°、质量 ×0.5–2、摩擦 ×0.5–1.2、尺度 ×0.9–1.1 同时随机，4 种子 × 64 环境 = 256；单因素扫描各 8 档 × 8 环境（扫描范围比随机组宽，便于看崩溃点）。
- 成功 = 原 10 项 + 接触 6 项全部通过；放置误差相对**未扰动的**示范目标点。

**无扰动一致性**（16 环境）：三物体 16/16。放置误差罐头 1–2 mm、牛奶盒 27–28 mm（门槛 30，关节限幅造成，是真实的名义缺陷）、BBQ 瓶 3–4 mm。

**随机扰动 B0**（`artifacts/m1_b0/report_gt/b0_summary.json`）

| 物体 | 成功 / 256 | 成功率 | Wilson 95% | 首个失败项分布 |
|---|---|---|---|---|
| 罐头 10 | 63 | 24.6% | 20–30% | 没抬起 119、撤离时手指仍接触 34、放置 >30 mm 25、撤离碰动物体 14、保持滑动 1 |
| 牛奶盒 17 | 16 | 6.2% | 4–10% | 没抬起 214、放置 >30 mm 16、撤离手指接触 5、保持滑动 5 |
| BBQ 瓶 14 | 63 | 24.6% | 20–30% | 没抬起 135、放置 >30 mm 33、撤离手指接触 14、保持滑动 7、撤离碰动 4 |

**单因素扫描**（成功率 %，每档 8 环境）

| 因素 | 罐头 | 牛奶盒 | BBQ 瓶 |
|---|---|---|---|
| XY 偏移 0/1/2/3/4/5 cm | 100/75/62/25/0/12 | 100/38/38/12/0/0 | 100/100/100/38/12/0 |
| yaw 0/10/20/30/45/60° | 100/75/50/50/100/100 | 100/50/50/25/0/0 | 100/100/100/100/100/75 |
| 质量 ×1/2/3/4/6 | 100/100/100/100/100 | 100/100/0/0/0 | 100/100/100/100/50 |
| 摩擦 ×0.2/0.3/0.4/0.5–1.2 | 100/100/100/100 | 100/0/50/100 | 0/100/62/100 |
| 尺度 ×0.85/0.9/1.0/1.05/1.1/1.15 | 100/100/100/100/62/12 | 100/75/100/38/0/0 | 0/100/100/25/0/0 |

**观察**
- 主失败是“没抬起”（三物体合计 468/626 失败）：位置偏 ≥3 cm 或 yaw 偏大时指垫夹空或推倒物体（录像 `artifacts/m1_b0/runs_gt/b0_random_s0_zoom4.jpg`）。
- 位置是最敏感维度，1 cm 就开始掉；yaw 对罐头（圆柱）在 45–60° 反而 100%，20–30° 的失败是撤离时 0.5 N 的轻微擦碰（门槛 0.05 N），物体位置没变，属于判据边缘。
- 牛奶盒最脆弱：侧向抓取 + 示范中约 80° 的转动让关节接近限位，基线放置误差已 28 mm，质量 ×3 时下垂到 32 mm 就超门槛。
- 尺度 ×1.1 三物体都掉：侧向抓宽度 64.5/72.5 mm 放大到 71/80 mm，接近 85 mm 开口；BBQ 瓶 ×0.85 时瓶颈太细从内指节滑脱。
- 质量 ×0.5–2 与摩擦 ×0.5–1.2 在随机组范围内基本不区分，与预实验一致。

**对论文的意义**：B0 在 6–25% 之间，给残差留出空间；牛奶盒是“名义本身就差”的案例，适合展示残差能否补关节限幅带来的系统偏差。

**局限**：GT 名义，不是 RGB 名义（M3 再做）；只有 3 个开发物体；扫描每档 8 环境、参数完全相同的环境之间结果也会不同（物理非确定性），扫描曲线有锯齿。图：`artifacts/m1_b0/report_gt/{b0_sweeps.png,b0_random_xy.png}`。

---

# 论文实验记录（M3 两线配合：RGB 名义）

## 2026-10-23 M3 准备：HaWoR 手 + SAM 3D 物体 + 相机自身运动 → RGB 名义动作

**服务**：章程 v2.0 §8 M3（两线配合）；RQ-P（GT 名义 vs RGB 名义）。用户授权 5 小时自主推进。

**设置**
- 片段与 GT 组相同：罐头 10 片段 2035–2037、牛奶盒 17 片段 2075、BBQ 瓶 14 片段 2348–2349。输入帧 = GT 选片给出的运动起始帧（GT 只用于选片，章程 §6）。
- 物体线（规则均为 P2 已冻结版本）：去畸变针孔帧 → Grounding DINO + SAM 掩码 → SAM 3D（种子 42）→ 手尺尺度 v2 → SAM2 传播 → 跟踪 v2d。
  牛奶盒直接复用 P2 的同一片段结果。
- 手线：`perception/hand_track_window.py`，WiLoR 框 + HaWoR 整段，拇指尖 745 / 食指尖 317 / MANO 腕关节。三物体识别的操作手与 GT 一致（左/右/左）。
- 相机自身运动：`perception/camera_motion.py`，MoGe-2 关键帧深度（每 5 帧，已知针孔视场角）+ 背景 SIFT + PnP 链；米制尺度对齐到跟踪网格；桌面法向 = 物体下方像素 RANSAC 平面。
- 名义生成：`rl/m3/rgb_nominal.py`，机器人侧规则全部复用 `rl/m1/gt_nominal.py`（工作空间映射、可行性搜索、阶段时长）。
  仿真里的“真实物体”是 HOT3D CAD：起点位置对齐到 RGB 网格中心（机器人自己观测物体位置），朝向与形状来自 RGB。

**相机运动隔离评估**（`scripts/eval_m3_camera.py`，GT 只读评分）

| 片段 | 相机实际移动 / 转动 | 平移误差中位 / 最大 | 旋转误差中位 / 最大 | 桌面法向误差 |
|---|---|---|---|---|
| 罐头 | 77 mm / 9° | 6 / 18 mm | 0.2 / 0.4° | 4.1° |
| 牛奶盒 | 270 mm / 80° | 51 / 94 mm | 0.8 / 2.3° | 2.6° |
| BBQ 瓶 | 385 mm / 58° | 28 / 50 mm | 0.2 / 1.4° | 1.8° |

**RGB 物体运动 vs GT**（搬运期，相对起点位移误差中位）：罐头 138 mm、牛奶盒 187 mm、BBQ 瓶 204 mm；旋转变化幅度与 GT 接近（21/79/50° vs 17/93/45°）。
误差主要来自跟踪器的深度（单帧跳变、手遮挡时被估远），与实验 5 的发现一致。

**RGB 名义 vs GT 名义**（`artifacts/m3_rgb/nominal_rgb/rgb_vs_gt_nominal.png`）：牛奶盒和 BBQ 瓶的 TCP 路径形状与 GT 名义接近；罐头的水平搬运本来就小，深度误差使 RGB 路径明显偏离。

**过程中的修订（看过开发结果后，如实记录）**
1. BBQ 瓶第一次文字提示 `a bbq sauce bottle.` 框到图像角落的绿色物体；改提示为 `a sauce bottle.` 并加通用规则“忽略贴图像边 10 px 的框”（`detect_mask.py --no-border`）。罐头提示 `a soup can.`。
2. 相机模块 v1 的桌面平面拟合到物体后方的墙/架子（牛奶盒法向误差 87°，隔离 GT 评估发现）；v1.1 只用物体下方像素并要求法向朝上，误差降到 1.8–4.1°。这是用 GT 评估反馈修改规则，属开发集调试，留出物体测试前冻结。
3. 名义生成修订 1：物体世界轨迹时间平滑（7 帧中值 + 9 帧平均，旋转 9 帧弦均值），因为跟踪器单帧深度跳变 0.2–1.0 m；夹持线至少穿过物体 20 mm（牛奶盒第一次只擦过一个角，宽 1.4 mm）。
4. SAM 3D 网格 26–35 万顶点，夹爪可行性检查占用 >36 GB 内存；规划时用 3 mm 网格顶点聚类简化到约 1.2 万面（只用于规划）。
5. 操作失误：SAM2 传播的起始帧参数是列表位置，第一次传成了片段编号，罐头/BBQ 掩码与跟踪无效；已删除并用 0 起编号的帧目录重跑。

## 2026-10-23 M4 准备：留出物体的示范片段选择（只用 GT 物体运动选片）

- 规则与开发物体相同：`scripts/select_test_clips.py`（单独移动物体的候选片段 → `screen_pickplace_clips` 筛“放着→单手拿→放到别处 ≥15 cm”）
  → `scripts/choose_test_clips.py`（路径最短优先，排除搬运中另一只手碰到物体的交接片段）。没有对测试物体运行任何感知或仿真。
- 候选上限：第一次 6 个、第二次 20 个；11/12 全是交接后改为全部候选（11 共 16 个、12 共 25 个）。三次都对 6 个物体同样执行。
- 结果（`artifacts/object_selection_v1/clip_scan/test_choice.json`）：12 番茄酱罐 → 2965，15 沙拉酱瓶 → 2187，18 橙汁盒 → 2231，
  29 白板擦 → 2813，31 鼠标 → 3347。**11 芝士罐 4 段通过筛选的片段全部是双手交接，无可用单手示范**（同开发集芥末瓶的情况）。
- **决定（2026-10-23，用户授权由助手决定）**：11 记为“无有效示范”，从测试集移除，测试集为 12/15/18/29/31 共 5 个物体。
  移除依据只来自选片规则（交接片段），与任何感知或仿真结果无关；测试集筛选规则（`scripts/screen_test_objects.py`）本身不变。

## 2026-10-23 M3：RGB 名义的 B0 开环回放（RQ-P 第一组数字）

**设置**：与 M1 GT 组完全相同的 `rl/m1/b0_eval.py`、物理参数、扰动分布、成功判据与种子（无扰动 16 环境 + 随机 4×64）。仿真物体为 HOT3D CAD。
脚本 `rl/m3/run_b0_rgb_batch.sh`，汇总 `scripts/m3_b0_compare.py` → `artifacts/m3_rgb/report/b0_gt_vs_rgb.{md,png,json}`。

| 物体 | GT 名义 无扰动 | GT 名义 随机 | RGB 名义 无扰动 | RGB 名义 随机（95% 区间） |
|---|---|---|---|---|
| 罐头 10 | 16/16 | 63/256 = 25% | **16/16** | 55/256 = 21%（17–27%） |
| 牛奶盒 17 | 16/16 | 16/256 = 6% | 0/16 | 0/256 = 0%（0–1%） |
| BBQ 瓶 14 | 16/16 | 63/256 = 25% | 0/16 | 35/256 = 14%（10–18%） |

**观察**
- 罐头：RGB 名义与 GT 名义开环成功率无显著差别；完整抓放录像 `artifacts/m3_rgb/runs_rgb/can_soup_none16/{grid16.mp4,stages_env0.jpg}`。
- BBQ 瓶：无扰动时 16/16 抬起、搬运、放置误差 <30 mm 全部通过，唯一失败项是“撤离时夹爪仍接触物体”（门槛 0.05 N；实测 16 个环境撤离阶段最大接触力 3.0–3.2 N，松开后右侧连杆一直靠在瓶身上、撤离时带过瓶子，见 `report/explain/withdraw_bbq.png`；更正：此前写作“轻擦”不准确）；
  随机扰动下部分环境反而避开了这次擦碰，所以随机组 14% 高于无扰动 0%。
- 牛奶盒：RGB 网格高 108 mm（真实 192 mm），而且形状偏矮（高宽比 1.7，真实 2.6）。夹爪按矮盒规划，下降时撞到真实盒子顶部尖角，无法抬起。
  这个偏差约 8 cm，超出残差 ±2 cm 的修正范围，是感知尺寸/形状误差直接造成的失败（RQ-P）。
- 下一步诊断：同一 RGB 链只把尺寸换成 GT（`runs_rgb_oracle`），区分“尺寸”与“形状/轨迹”误差。

### 补充（同日）：尺寸诊断与“无遮挡输入帧”探索

| 物体 | RGB 名义 无扰动 / 随机 | RGB + GT 尺寸（诊断） | RGB·无遮挡输入帧（探索） |
|---|---|---|---|
| 罐头 10 | 16/16 / 21% | 11/16 / 9% | 同 RGB（规则选到同一帧 258） |
| 牛奶盒 17 | 0/16 / 0% | 0/16 / 0% | 0/16 / 0% |
| BBQ 瓶 14 | 0/16 / 14% | **16/16** / 10% | 1/16 / 9% |

- **尺寸诊断**（`runs_rgb_oracle`：同一 RGB 链，只把手尺缩放换成按 CAD 三轴尺寸几何平均算出的尺度）：BBQ 无扰动变为 16/16，说明 BBQ 的失败主要来自尺度；
  牛奶盒仍 0/16（能夹起后滑落），说明牛奶盒是**形状**问题（RGB 网格高宽比 1.7，真实 2.6），单靠尺度无法补救；罐头反而下降（RGB 尺度本来就合适）。
  这一组用 GT 尺寸，只作诊断，不进入 RGB 结果。
- **探索：SAM 3D 输入改用“手遮挡最少的帧”**（`rl/m3/pick_unoccluded.py`，在移动开始前 45 帧内选手凸包覆盖物体掩码 <2% 的最晚帧：BBQ 215、牛奶盒 12、罐头仍 258）：
  牛奶盒网格依旧偏矮、0/16；BBQ 1/16、随机 9%，没有改善。**不采用**，M3 冻结规则保持原输入帧。
  注意该探索中手尺取自新帧并识别到另一只手（BBQ k=0.54，主组 0.649），因此它同时改变了输入帧与尺度，不是单因素对照。
- 结论（RQ-P）：两条感知线在罐头上已达到 GT 名义水平；BBQ 主要差在尺度（≈15–30%），牛奶盒差在单视图形状补全。
  这正是残差要面对的“感知误差 + 身体差异”；牛奶盒 8 cm 的高度误差超出 ±2 cm 残差范围，将在论文中作为局限如实报告。

## 2026-10-23 名义规则 v1.4、B1-se2 与 ForeHOI 物体线（开发物体）

**名义 v1.4（撤离规则修正，通用、不针对物体）**：v1.3 张开后竖直上抬 12 cm；侧抓（罐头/牛奶盒接近方向与竖直夹角约 90°）时手指贴着物体上滑。
v1.4 先沿接近方向后退 10 cm 再上抬 8 cm，总时长不变（`NOMINAL_WITHDRAW=retreat`，输出 `*_v14`；只有 withdraw/observe 段不同，已逐步核对）。
发现依据：B1（仅平移）在罐头 v1.3 上 28/64 个失败全部是撤离接触。

**B1-se2**：原 B1 只平移名义；se2 再绕竖直轴按估计 yaw 旋转（旋转权重在 approach_above 内从 0 升到 1；第一版连初始待命姿态一起旋转，结果作废并归档为 `invalid_homerot_*`）。

| GT 名义，随机扰动 | B0（v1.3） | B1 仅平移（v1.4） | B1-se2（v1.4） |
|---|---|---|---|
| 罐头 10 | 63/256 = 25% | 178/256 = 70% | 215/256 = 84% |
| BBQ 瓶 14 | 63/256 = 25% | 176/256 = 69% | 178/256 = 70% |
| 牛奶盒 17 | 16/256 = 6% | 59/256 = 23% | 52/256 = 20% |

- 牛奶盒 B1 仅平移按 |yaw| 分组（种子 0）：0–5° 44%、5–10° 33%、10–20° 19%、20–30° 14%；但即使偏移 <2 cm 抬起也只有约 50%：
  盒宽 72 mm、夹爪开口 85 mm，每侧余量约 6.5 mm，而 B1 用的位置估计含每集 N(0, 5 mm) 偏差，手指常落在盒顶。se2 不能改善（19%）。
  这是夹爪余量受限的物体，在 M2 表中如实说明。

**ForeHOI 物体线**（CVPR 2026，MIT；commit 0a8d534，HF 89d7061；训练数据为 GraspXL+Objaverse 合成，不含 HOT3D）：
- 输入：SAM 3D 输入帧 + 7 帧均匀分布的视频帧（物体掩码面积 ≥ 中位数 30%），SAM2 物体掩码 + HaWoR 手顶点凸包作为手掩码。低显存分阶段运行，峰值 8.2 GB，数学不变。
- 形状（与 CAD 比，只用于评估；统一 RMS 尺度后对齐）Chamfer / F@5%：罐头 20.7/0.07 → 11.3/0.27，BBQ 15.2/0.06 → 8.3/0.41，牛奶盒 10.3/0.11 → 12.1/0.24（SAM 3D → ForeHOI）。
- 接入（`perception/forehoi_register.py`，只用 RGB）：朝向由 ICP 对齐到 SAM 3D 网格，尺度/位置由输入帧掩码 IoU 最大化决定，深度固定在手尺深度；之后 tracker v2d、相机运动、名义规则原样复用。
  米制尺寸 罐头 99×85×55（CAD 83×71×67，SAM 3D 127×57×56），BBQ 166×56×48（CAD 146×64×47，SAM 3D 77×44×44），牛奶盒 135×87×50（CAD 194×93×77，SAM 3D 110×76×68）。
- RGB 名义（ForeHOI）+ B1-se2，种子 0：罐头 41/64 = 64%，BBQ 38/64 = 59%（同一 RGB 示范 SAM 3D + B0 v1.3：21% / 14%）。
  牛奶盒（ForeHOI）B1-se2 种子 0：0/64，全部抬起失败（规划夹宽 42.5 mm、倾角 45°，网格仍偏矮，与 GT 组的夹爪余量问题叠加）。
  注意这同时改变了物体线和 B1，单因素对照 RGB(SAM 3D)+B1-se2 已排队，结果出来后补记。
- 图：`artifacts/m3_rgb/report/forehoi/{mesh_sam3d_vs_forehoi.png,b1_summary.png,b0_vs_b1_*.jpg,rgb_*_b0_vs_fh_b1.jpg}`。

**单因素对照补记：RGB(SAM 3D) 名义 + B1-se2（2026-10-23 12:50 UTC，`artifacts/m3_rgb/runs_rgb_v14/{case}_B1se2_random_s*`）**

| RGB 名义 + B1-se2，随机扰动 | SAM 3D 物体线 | ForeHOI 物体线 | 同 RGB 示范 SAM 3D + B0 v1.3（历史） |
|---|---|---|---|
| 罐头 10 | 60/64 = 94%（s0） | 41/64 = 64%（s0） | 21% |
| BBQ 瓶 14 | 0/64、1/64（s0、s1） | 38/64、37/64（s0、s1） | 14% |
| 牛奶盒 17 | 0/64（s0） | 0/64（s0） | 0% |

- 罐头：SAM 3D 网格（127×57×56）虽偏长，但抓取相对物体的位置/朝向可用，B1-se2 把到达误差修掉后 94%，**高于** ForeHOI（64%，lift 0.70：ForeHOI 罐头网格 99×85×55 比 CAD 宽 14 mm，规划夹宽偏大，30% 回合没夹起）。
  即 ForeHOI 形状指标更好（Chamfer 20.7 → 11.3）并不等于下游抓取更好；对罐头起作用的是尺度而不是形状细节。
- BBQ：SAM 3D 网格只有真实长度的一半（77 vs 146 mm），名义把抓取点放在瓶身离桌面 14 mm 处、接近倾角 45°；B1-se2 下 10 项检查里 9 项全过（放置 30 mm 内 98%），
  只有 `withdraw_no_finger_contact` 0/64——退 10 cm 的撤离沿 45° 接近方向走，手指从瓶底一路蹭到瓶身（撤离指力中位 3.5 N，最大 12.9 N）。ForeHOI 网格长度接近真实，抓在 79 mm、倾角 30°，撤离零接触 94%。
  图 `artifacts/m3_rgb/report/forehoi/rgb_bbq_sam3d_vs_fh_withdraw.jpg`（env 5：闭合 / 松开后 / 撤离 30%、60% / 撤离后）。
  所以 BBQ 上 ForeHOI 的提升（0 → 59%）**完全来自撤离一个阶段**；而 SAM 3D 的 0% 比 B0 的 14% 还低，是因为 B1-se2 把每个回合都精确送到同一个"抓得太低"的位置，B0 的随机误差反而偶尔避开。
- 牛奶盒：两条物体线都 0/64，SAM 3D 抬起 28%、ForeHOI 抬起 0%；与 GT 名义 B1-se2 19% 一样受夹爪余量限制，再叠加网格偏矮。
- **如实披露**：成功判据不含"放置后直立"。上图 ForeHOI env 5 松开后瓶子倒在桌面却仍计成功（放置 30 mm 内、撤离无接触）；SAM 3D 行瓶子直立。倒下数量没有逐环境统计（无直立指标），论文表要么补直立检查，要么在判据说明里写明。
- 结论对残差的意义：SAM 3D+BBQ 是"底座几乎全对、只差撤离一步"的典型，正是残差 RL（撤离惩罚）应当能修的失败；能否修由 M2 残差实验回答，不在感知线上继续调。

### 物体线决定（2026-10-23，助手决定）：ForeHOI 替换 SAM 3D

RGB 名义 v1.4 + B1-se2，种子 0–1（每格 128 次，同一扰动、同一判据）：

| 物体 | SAM 3D 物体线 | ForeHOI 物体线 |
|---|---|---|
| 罐头 10 | 118/128 = 92% | 83/128 = 65% |
| BBQ 瓶 14 | 1/128 = 1% | 75/128 = 59% |
| 牛奶盒 17 | 0/128 | 0/128 |
| 合计 | 119/384 = 31% | 158/384 = 41% |

- 决定依据：总成功率更高；形状指标三个物体都更好（F@5% 0.07/0.06/0.11 → 0.27/0.41/0.24）；避免了 SAM 3D 把物体大小严重估小导致的整类失败（BBQ：撤离时夹爪带倒瓶子）。
- 如实记录的退步：罐头上 ForeHOI 网格截面偏扁（99×85×55 mm，真实约 83×71×67），规划夹宽 79 mm 接近夹爪 85 mm 上限，抬起失败增加。
- 没有采用“按物体择优”：只有 3 个开发物体，任何选择规则都会拟合到这 3 个结果上；尝试过的只用 RGB 的判据（跟踪轮廓 IoU、人手拇指-食指张开距离）都不能区分两者，见下。
  - 跟踪轮廓 IoU：BBQ 上 SAM 3D 0.77 > ForeHOI 0.62，但 SAM 3D 0/128。单目下尺寸和深度可互换，IoU 对尺寸不敏感。
  - 人手张开距离：三物体都在 63–75 mm（含手指厚度），与两种规划夹宽都不对应。
- 规则自此冻结，M4 留出物体用 ForeHOI 物体线。

## 2026-10-23 M4 协议（在看任何留出物体的感知/仿真结果之前写定）

- 物体与片段：12 tomato sauce 罐 2964–2966、15 ranch 瓶 2186–2188、18 橙汁盒 2230–2232、29 白板擦 2812–2814、31 鼠标 3346–3348
  （`clip_scan/test_choice.json`，只用 GT 物体运动选片）。
- 输入帧 = 选片给出的 move_start（与开发物体相同）；处理窗口 = [move_start − 30, move_end + 60]，截到片段范围内。
  （开发物体的窗口是按片段边界手选的，这里改成写死的公式。）
- 文字提示：由 HOT3D 物体名（数据集元数据，不含几何）写成 `a <名称>.`，即
  `a tomato sauce can.` / `a ranch bottle.` / `an orange juice carton.` / `a whiteboard eraser.` / `a computer mouse.`。
- 链路全部用冻结版本：`rl/m3/run_case.sh`（去畸变 → 检测 + SAM 掩码 `--no-border` → SAM 3D 种子 42 → 手尺 v2 → SAM2 → 跟踪 v2d → HaWoR → 相机 v1.1）
  → ForeHOI（`perception/forehoi_inputs.py` spread 8 视角，种子 42，低显存）→ `forehoi_register.py` → 跟踪 v2d → 相机 v1.1
  → 名义 v1.4（`NOMINAL_WITHDRAW=retreat`）→ B1-se2。
- 评估：与开发物体完全相同的随机扰动（种子 0–3 × 64）与严格判据；仿真物体是 HOT3D CAD（只用于仿真与评分）。
- 残差：只用在开发物体上训练好的策略，冻结后直接评估，不在测试物体上训练或调参。
- 任何一步失败都如实记录并保留，不替换片段、不改提示、不改阈值。预期：18 橙汁盒（74×75 mm）与开发牛奶盒一样受夹爪余量限制。

### M4 运行记录（冻结协议）

- 第一次运行（全部物体）因 GPU 显存不足中断：原因是本会话残留的一个 B0 评估进程与另一会话训练同时占用显存，属运行环境问题；
  清理后原样重跑（同一命令，日志 `artifacts/m3_rgb/m4_attempt1_oom.log`），并在感知链前加“空闲显存 ≥10/9 GB 再开始”。
- **12 番茄酱罐：感知失败（物体识别错）**。提示 `a tomato sauce can.` 的两个检测框都不是目标：选中了架子上的牛奶盒（0.28），
  另一个是远处桌上的酱瓶（0.27）；真正的罐子在手里、几乎被手遮住，没被检测到。之后的跟踪对象是牛奶盒，手指尖离网格 0.4–0.5 m，
  名义生成在“沿拇指-食指方向找夹持线”一步失败（所有角度都不穿过网格）。按协议记为失败，不改提示、不换片段。
  事后改进（另行报告，标注为看过测试结果后加入）：候选框按“离操作手最近”选，而不是按检测分数。
- 第二次运行中 18 橙汁盒的 SAM 3D 与本会话的评估、另一会话的评估/测试同时占用显存而中断（运行环境问题）；加 GPU 文件锁
  （`artifacts/m3_rgb/.gpu.lock`，本会话的重建与评估互斥）后原样重跑。
- **15 ranch 瓶（留出）：感知正确**（检测分 0.72，手边的绿色瓶）。RGB 名义 + B1-se2：43/39/39/43 of 64 = **164/256 = 64%**。
- **18 橙汁盒：感知正确，名义规划失败**。检测正确（0.84），ForeHOI 网格 197×77×69 mm（CAD 192×75×74，SAM 3D 173×78×65），
  但夹爪可行性搜索在所有抓取高度上夹持线都不穿过网格（`no feasible tilt/raise`），推测是起始朝向估计偏差。按协议记为失败。
- **29 白板擦：感知正确，名义规划失败**。检测选中手下的板擦（0.35；分数更高的整块白板 0.37 被“贴边框忽略”规则排除）。
  夹爪可行性搜索的 7 个倾角 × 25 个抬高全部失败（高处夹持线不穿过网格，低处与桌面碰撞）；GT 名义同一片段可行（倾角 45°、抬高 20 mm），
  推测是 RGB 估计的起始姿态（平放/立放、朝向）偏差。按协议记为失败。
- **15 ranch 瓶 GT 名义对照**：B1-se2 种子 0/1 只有 1/64、2/64，远低于 RGB 名义的 64%。原因不是感知更好：两条名义描述的任务不同——
  GT 搬运距离 28 cm（RGB 因跟踪深度误差估成 14 cm）、GT 抓取点在瓶底（36 次抬起失败、22 次放置超 30 mm）。RQ-P 表中如实标注。
- **橙汁盒/白板擦规划失败的原因（诊断，只读 GT 尺寸）**：搬运开始时 RGB 估计的物体朝向错误。橙汁盒真实直立（高 192 mm），
  RGB 世界系包围盒高度 SAM 3D 95 mm / ForeHOI 83 mm，即估成接近平躺；白板擦 78 / 58 mm。ranch 瓶朝向正确（130 / 177 mm）。
  SAM 3D 的姿态已经错了，ForeHOI 通过对齐继承了这个朝向，所以问题在初始朝向估计（SAM 3D 位姿 + 跟踪），不在 ForeHOI 网格本身。
- **31 鼠标：感知（检测）正确，名义规划失败**。检测分 0.66、选中手下的鼠标；但 HaWoR 指尖到跟踪网格的距离中位 211 mm（ForeHOI）/ 114 mm（SAM 3D），
  拇指-食指连线不穿过网格（`no closing axis fits`）；ForeHOI 网格 84×27×23 mm，比真实（110×70×42）小。手-物相对位置配准失败。

**M4 冻结协议结论**：5 个留出物体中 1 个（ranch 瓶）走通全链，RGB + B1-se2 严格成功 164/256 = 64%；
其余 4 个在仿真前失败：物体识别 1（番茄酱罐）、初始朝向 2（橙汁盒、白板擦）、手-物配准 1（鼠标）。
感知前端（识别、朝向、手物配准）是未见物体上的主要瓶颈，而不是机器人执行或残差。
- 事后尝试（未采用）：夹持线不穿过网格时改为穿过网格质心。鼠标能找到夹持线，但 RGB 网格只有 24 mm 高（真实 42 mm），
  低处抓取时指垫/手掌与桌面碰撞，高处夹持线不穿过网格，仍不可行；GT 网格同片段可行（倾角 45°、抬高 15 mm）。鼠标的根本问题是尺寸被低估，
  不是夹持线位置，此改动无效，已撤回。

## 2026-10-25 M4-v2（事后改进，看过 M4 测试结果后加入，单独报告）

- 诊断：橙汁盒“被估成平躺”的根因是相机模块 v1.1 的桌面平面拟合到了架子竖直侧面（与 GT 向上方向差 84.8°，估计的相机离“桌面”只有 5 cm），
  不是物体朝向；单帧 FoundationPose（ForeHOI 自带位姿阶段，DA3 深度）也没能给出正确朝向，并把 BBQ 瓶估倒，不采用。
- 相机模块 v1.2（`CAMERA_UP_RULE=v1.2`，默认仍 v1.1）：平面法向须明显朝上（n_y < −0.5）、相机须在平面上方 ≥ 0.2 m；
  环形区没有合格平面时改用物体质心以下全部静态像素。GT 向上误差（仅评估）：
  开发 罐头/BBQ/牛奶盒 4.0/1.9/3.2° 不变；ranch 14.4° 与鼠标 5.6° 不变；**橙汁盒 84.8° → 3.4°**；白板擦 11.2° → 13.6°（略差）。
- 橙汁盒 v2 名义生成成功（夹宽 26.9 mm、倾角 30°）；白板擦仍规划失败；番茄酱罐（识别错）与鼠标（尺寸低估）未受影响。
- 橙汁盒 v2 名义（相机 v1.2）在仿真中 B1-se2 种子 0–2：0/192，全部抬起失败（规划夹宽 26.9 mm，夹持线斜穿盒角；盒宽 74 mm、夹爪 85 mm 余量很小）。
- 事后尝试（未采用）：不用文字提示，以 HaWoR 拇指-食指尖中点投影为 SAM 正点（腕部为负点、面积 ≤ 3 倍手部凸包）。
  与文字提示掩码 IoU：BBQ 0.98、白板擦 1.00、鼠标 0.98；罐头（开发物体）无合格掩码，ranch、橙汁盒、番茄酱罐选到桌面/架子/手臂
  （指尖预测偏离物体数厘米即落到相邻区域）。整体比文字提示差，删除。
- **M4-v2 结论**：相机 v1.2 修好了橙汁盒的“向上方向”，但没有新增可成功的留出物体；留出物体上仍是 1/5 走通。

## 2026-10-25 SAC-5：训练时的物体形状增强（感知误差鲁棒性）

- 设置：SAC-4 配方（三个开发物体的 ForeHOI 名义 + B1-se2 底座，单一策略），训练时仿真物体三轴各自再乘 U(0.85, 1.2)
  （`--shape_aug 0.85,1.2`，只用于训练；评估协议不变）。目的：让残差见到“物体比感知结果更高/更胖/更薄”这一类误差。
- 结果（与 B1-se2 同扰动配对，精确 McNemar）：罐头 109/128 vs 83/128（p = 4×10⁻⁵）；BBQ 83/128 vs 75/128（p = 0.37）；
  **留出 ranch 瓶 176/256 = 69% vs 164/256 = 64%（基座独有 25、残差独有 37，p = 0.16，不显著）**；对 SAC-4（169）p = 0.42。
  ranch 上的收益来自放置（首个失败为放置 17 → 10）和保持（9 → 6），抬起失败不变（58 → 59）。
- **ranch 抬起失败的根因（新发现）**：几乎全部发生在物体正向转角 > 15° 时（该区间抬起成功率 B1-se2 20%）；
  同一扰动只平移不旋转（B1-full）种子 0：49/64 = 77%，各转角区间抬起均 100%（B1-se2 43/64）。
  画面（`artifacts/m3_rgb/report/forehoi/ranch_se2_vs_b1_env10.jpg`，+28°）：按物体转角旋转抓取方向后，逆运动学解到腕部翻转、
  肘部下压的构型，接近时碰倒瓶子。这是机械臂运动学可达性问题，不是感知误差，±10° 的残差也修不了。
  对罐头则相反（B1-se2 84% vs B1-full 70%，旋转消除了撤离擦碰）。下一步：底座加机器人侧的可达性检查（只用机器人自身模型），
  在“随物体旋转”和“只平移”之间按关节余量选择，不看物体类别。
- **B1-se2r（底座 v2：旋转 + 机器人侧可达性回退）**：抓取闭合前若旋转后位姿的逆运动学关节目标超出软限位（只用本体关节读数），
  该回合放弃旋转、只平移。4 种子 × 64 与 B1-se2 同扰动配对：**留出 ranch 瓶 214/256 = 84% vs 164/256 = 64%（79 vs 29，p = 1.6×10⁻⁶）**；
  开发 罐头（RGB）177 vs 168（p = 0.31）、BBQ（RGB）164 vs 155（p = 0.42），开发物体不变差。
  该规则是在看到 ranch 失败后提出的，按事后改进（v2）单独报告；规则本身与物体无关，只用机器人自身模型。
- **SAC-6（SAC-5 配方 + 形状增强，底座换成 B1-se2r）**，与 B1-se2r 同扰动配对：
  罐头（开发）115/128 vs 91/128（p = 4×10⁻⁵，抬起失败 31 → 7）；BBQ（开发）69/128 vs 78/128（p = 0.31）；
  **留出 ranch 190/256 vs 214/256，残差更差（基座独有 53、残差独有 29，p = 0.011）**，新增失败几乎都是撤离接触（1 → 27）。
  结论：残差在训练物体上学到的修正（罐头的抓取高度、撤离动作）带到未见物体上会引入撤离擦碰；在当前 3 个训练物体下，
  残差不能泛化到未见物体，未见物体上最好的结果是不加残差的 B1-se2r（ranch 84%）。
  不再针对 ranch 继续改残差设计（任何进一步改动都是对唯一可评估的留出物体调参）。

## 2026-10-25 多物体残差训练（SAC-7 / SAC-8）

- 训练物体：69 个程序化物体（`rl/m3/proc_nominal.py`；Tobin 等 2017 的随机原语组合：盒/圆柱/瓶形/胶囊/叠块，尺寸取开发物体包围盒的
  0.6–1.3 倍、截面 30–75 mm），配开发示范（罐头/BBQ/牛奶盒的 HOT3D 手与物体运动）；名义在“规划网格 = 真实网格 × 各轴 U(0.8, 1.25)”上
  用冻结规则生成，仿真放真实网格（模拟感知误差）。人手的抓握帧/捏合方向取自示范中的真实物体，夹持线再穿过规划网格。75 个中 69 个可规划。
  另加 3 个开发物体的 ForeHOI 名义，共 72 个；底座 B1-se2r；9000 步。
- **SAC-7**（无物体几何观测），与 B1-se2r 同扰动配对：留出 ranch 213/256 vs 214/256（p = 1.0）；罐头 81/128 vs 91/128（p = 0.13）；
  BBQ 72/128 vs 78/128（p = 0.51）。多物体训练消除了 SAC-6 在未见物体上的伤害（190 → 213），但没有增益，并失去了开发物体上的增益。
  判断：残差观测里没有物体几何信息，无法区分 72 个物体各自的误差，只能学平均修正。
- **SAC-8**：SAC-7 + 物体包围盒观测（规划网格排序尺寸 + 真实物体排序尺寸的 5% 噪声估计，模拟机器人侧深度观测；依据
  "Efficient Representations of Object Geometry for RL of Interactive Grasping Policies"，2022：包围盒表示在多物体抓取 RL 中收敛快、效果好）。
  机器人侧能测物体尺寸是一个额外假设，论文中披露。
- **SAC-8**（+ 物体包围盒观测），与 B1-se2r 配对：**留出 ranch 222/256 = 87% vs 214/256（基座独有 21、残差独有 29，p = 0.32）**；
  罐头 86/128 vs 91/128（p = 0.42）；BBQ 76/128 vs 78/128（p = 0.90）。几何观测把未见物体上的结果从 SAC-7 的 213 提到 222
  （首个失败：保持 9 → 4、放置 16 → 11），第一次在未见物体上超过底座，但不显著。
- 训练曲线：SAC-7/8 训练成功率全程约 30% 不升（按十分位 0.28–0.35）。对照 Policy Decorator（ICLR 2025）关于残差幅度的消融：
  程序化物体的规划误差 0.8–1.25（15 cm 物体抓取点偏约 3 cm）超出 ±2 cm / ±10 mm 残差可修范围，训练信号学不到。
  **SAC-9**：同样的 76 个物体形状（同随机种子），规划误差缩到 U(0.92, 1.08)，其余同 SAC-8。
- **SAC-9**（规划误差 0.92–1.08）：留出 ranch 207/256（底座 214）；罐头 90/128（底座 91）；BBQ 71/128（底座 78）。缩小误差没有帮助；
  各次训练只跑了一个训练种子，结果在 207–222 之间波动，需要多训练种子才能下结论。
- **底座逐物体诊断**（`rl/m2/diag_base_cases.py`，零残差，v9 集每物体约 3 次）：叠块 72%、瓶形 70%、圆柱 47%、盒 43%、
  **胶囊 8%**（44/46 次失败于抬起，圆面滑脱）；76 个物体中 24 个从未成功——这些物体上残差拿不到正信号，训练成功率因此平坦。
  依据 Policy Decorator（底座需有一定成功率）与 GOID（Florensa 等 2018，"Automatic Goal Generation"：只在中等难度目标上训练）
  / Prioritized Level Replay（Jiang 等 2021），下一轮只用底座成功率在 10–90% 的物体训练（SAC-10）。

## 2026-10-26 SAC-10 (GOID-filtered cases) and SAC-8b (training-seed replicate), paired vs B1-se2r base
| run | ranch held-out s0-3 (base 214/256) | can dev s0-1 (base 91/128) | bbq dev s0-1 (base 78/128) |
|---|---|---|---|
| SAC-8 (72 obj + geom, seed 0) | 222 (+29/-21, p=0.32) | 86 (p=0.42) | 76 (p=0.90) |
| SAC-8b (same, train seed 1) | 218 (+35/-31, p=0.71) | 96 (p=0.41) | 80 (p=0.89) |
| SAC-10 (30 GOID cases + geom) | 224 (+36/-26, p=0.25) | 89 (p=0.85) | 76 (p=0.89) |
All three many-object residuals are at or slightly above the base on the held-out ranch (+4..+10 episodes), none significant; on dev objects they are equal. Training success stays flat (~0.3-0.38). Next: SAC-11 = SAC-10 with weaker BC pull (bc_alpha 10, then 0), since TD3+BC alpha 2.5 is an offline-RL setting and online residual fine-tuning (Policy Decorator) uses no BC term.

## 2026-10-26 SAC-11 alpha=10 (weaker BC), paired vs B1-se2r base
- Training success plateau 0.43 vs SAC-10 0.35 (same 30 GOID cases) -- weaker BC lets the residual fit the training objects better.
- Held-out ranch 213/256 vs base 214 (+35/-36, p=1.0); can 94/128 vs 91 (p=0.73); bbq 79/128 vs 78 (p=1.0). Better training fit did NOT transfer.
- Ranch failure breakdown (failed checks among failed episodes, 4 seeds): base 42 fails -> withdraw_no_finger_contact 24, withdraw_axis_still 20,
  placed_within_30mm 19, withdraw_object_still 18, hold 10. SAC-10 32 fails, SAC-11 43 fails, same pattern. ~60% of ranch failures are in the
  release/withdraw phase (fingers touch the bottle after opening, bottle tips), not in the grasp the residual was designed to fix.
- DISCLOSURE (geom_obs): the "true extents" half of the geometry observation is the simulator object's hull extents x (1 + 5% noise), i.e. a
  robot-side size measurement assumption, not RGB-only; the planning half comes from the RGB mesh. SAC-8/8b/10/11 results therefore belong to a
  "RGB nominal + robot-side size sensor" arm, not the pure RGB arm. No result with geom_obs was claimed significant, so no headline changes.

## 2026-10-26 SAC-11 alpha=0 (no BC, plain SAC on the bounded residual) -- negative control
- can 63/128 (base 91), bbq 47/128 (base 78), held-out ranch 4/256 (1/64 on every seed; base 214). Removing the BC pull lets the residual
  wreck the base; alpha=10 (213) and 2.5 (SAC-10, 224) keep it near the base. BC regularisation is required; it is not the reason for no gain.
- Next: close-up paired video (seed 1, envs 0/10/15 = base withdraw-contact failures) to see how the fingers hit the bottle after release
  (hypothesis: 10 mm hover release tips the tall ranch bottle onto the open finger; not yet verified).

## 2026-10-27 Simulator run-to-run nondeterminism (measurement validity)
- B1-se2r base, ranch seed 1, identical command and identical per-env perturbations (checked), repeated: frozen run 47/64, rep1 55/64,
  rep2 57/64, close-up (video) 49/64. Per-episode agreement rep1 vs rep2 = 50/64 (14 discordant). GPU PhysX is not run-to-run deterministic.
- Consequence: the paired McNemar tests above treat the base outcome per episode as fixed; part of the discordant pairs is simulator
  noise. No result in this log was claimed significant on ranch, so no headline changes; the significant dev result (SAC-3 can 66->86%,
  p=3e-8) must be re-checked under a deterministic or repeated-run protocol before the paper.
- Fix under test: Isaac Lab PhysxCfg.enable_enhanced_determinism (PhysX "enhanced determinism"), opt-in env PHYSX_DET=1.
- PhysX enhanced determinism alone did NOT fix it (rep1 53/64 vs rep2 55/64, 48/64 episodes agree).
- Root cause found in our code: the simulated object-pose estimate (per-episode bias + per-step jitter, which the se2r base and the
  residual both act on) was drawn from the unseeded global torch RNG, so every eval run had a different "perception error" per episode
  although the logged physical perturbations were identical. Base vs residual comparisons were therefore not truly paired on that noise.
  Fix (commit 91808ff): dedicated torch.Generator seeded by the eval seed. Pipeline m5 re-tests run-to-run agreement with it
  (default PhysX first, then enhanced determinism) before any new comparison.

## 2026-10-27 M5 / SAC-12: 97 human demos (26 non-held-out objects, 213 training cases) + planning-mesh shape code; seeded obs noise
- Correction (2026-11-13, recount of artifacts/m2/train_cases_v12): the 97 demos cover **24** HOT3D objects, not 26 (210 cases = 97 demos x {real CAD v00, procedural v01/v02}, plus 3 dev RGB nominals). Not used: the 6 held-out objects and 3 objects without a passing clip (plate, birdhouse, keyboard). Training nominals use GT motion + simulated perception error (training data only, never on held-out objects).
Protocol now reproducible (seeded obs-noise RNG; base repeat agreement 64/64). Base re-evaluated under the same code (eval_m5/base_det0_*).
| object | SAC-12 | base B1-se2r | wins/losses | exact McNemar p |
|---|---|---|---|---|
| ranch (held-out, s0-3) | 227/256 | 223/256 | 25/21 | 0.66 |
| can (dev, s0-1) | 87/128 | 86/128 | 3/2 | 1.0 |
| bbq (dev, s0-1) | 66/128 | 79/128 | 10/23 | 0.035 (worse) |
- Training success plateau ~0.30-0.33 (much harder set). On can the generalist residual barely acts (5 discordant episodes; base still fails
  lift in 33 episodes) while the single-object SAC-3 specialist fixed exactly this (66->86%, lower grasp 1-3 mm). On bbq it worsened placement
  (placed_within_30mm fails 39 -> 51).
- Reading: one generalist residual averages object-specific corrections away (near-zero on can, wrong on bbq). Literature for exactly this:
  UniDexGrasp++ (ICCV 2023) generalist-specialist learning; ResDex (ICLR 2025) mixture of experts. Next: shape-clustered specialists with
  nearest-centroid selection by the RGB shape code at test time (same rule for every test object).
- M5b shape-clustered specialist k3 (64 cases, ranch's nearest cluster): ranch 212/256 vs base 223 (15/26, p=0.12) -- not better, trend worse.
  Paused the remaining specialists to first re-verify the RQ1 headline (SAC-3, can) under the seeded protocol (queue_verify_sac3.sh);
  specialists k2/k1/k0 resume after it.

## 2026-10-27 M5b shape-clustered specialist k3 (ranch's nearest cluster, 64 cases)
- Training success 0.45 (generalist SAC-12: 0.31) but held-out ranch 212/256 vs base 223 (wins 15 / losses 26, p=0.12, worse direction).
- Failures: withdraw_no_finger_contact base 14 -> 25. Note ranch's RGB code fell in the "small objects" cluster (mean 11 cm long) although
  ranch is a 15-17 cm bottle: the standardised code weighs the 16 slice widths over the length.
- Every residual so far adds withdraw-contact failures on ranch (base 14, SAC-12 21, k3 25). Next (M5c): residual masked to zero from
  release on (scripted release/withdraw, as the fixed release transition in arXiv 2609.19962): a) SAC-12 with the mask at test time,
  b) SAC-13 trained with the mask.

## 2026-10-27 RQ1 headline re-verified under the reproducible protocol (seeded obs noise, PHYSX_DET=0)
- SAC-3 (single-object residual, RGB can, B1-se2 base) vs base, can s0-3, identical seeds: 210/256 (82.0%) vs 171/256 (66.8%),
  wins 43 / losses 4, exact McNemar p = 2.8e-9. Per seed 54/53/55/48 vs 43/43/46/39. The 66% -> 86% result holds (now 67% -> 82%).
  Files: artifacts/m2/eval_m5/{basese2,sac3se2}_det0_can_soup__fh_s*. Verify queue run by the peer session (queue_verify_sac3.sh).
- M5b specialist k2 (77 cases, can's cluster): can 79/128 vs base B1-se2r 86/128 (4/11, p=0.12). Shape-cluster specialists (k3 ranch 212 vs 223,
  k2 can 79 vs 86) do not reproduce the single-object gain (SAC-3, can 210 vs 171, p=2.8e-9). k1/k0 stopped by pipeline_m5c (peer session).
  Pattern over SAC-7..12 and M5b: the residual gain exists only when trained on the object it is evaluated on; any pooling of objects
  (3, 30, 64, 77, 213 cases) gives ~0 on the evaluated object.
- Specialist k2 (can's cluster, 77 cases) on dev can s0-1: 79/128 vs base B1-se2r 86/128 (wins 4 / losses 11, p=0.12). The
  single-object SAC-3 (210/256 vs 171/256 on can) is not reproduced by a 77-case cluster specialist: shape clusters are too coarse
  for the object-specific correction. Specialists k1/k0 stopped (deprioritised) to run M5c.

## 2026-10-27 M5c-a: SAC-12 with the residual masked from release on (test-time only)
- ranch s0-3: 219/256 vs base 223 (wins 19 / losses 23, p=0.64); unmasked SAC-12 227. withdraw_no_finger_contact fails 22 (unmasked 21,
  base 14). Zeroing the residual during release/withdraw does NOT remove the extra withdraw contacts: they are caused by the state the
  residual leaves at release (bottle pose in the hand / tilted placement; cf. close-up env 4), not by residual motion while withdrawing.
- M5c-b: SAC-13 = SAC-12 recipe trained with --post_mask (213 cases, 12000 steps). ranch 210/256 vs base 223 (wins 18 / losses 31,
  p=0.085, worse direction); can 84/128 vs 86; bbq 69/128 vs 79. Training with the mask does not help either.
- Summary of M5 (all paired, reproducible protocol): no residual variant beats the B1-se2r base on held-out ranch (223/256, 87%):
  SAC-12 227, k3 specialist 212, SAC-12+mask 219, SAC-13 210. The single-object SAC-3 gain on its own object stands (p=2.8e-9).
  The held-out test has one usable object with a strong base (33 failures left); more held-out objects that pass perception are needed.

## 2026-10-27 Held-out perception repair attempts (post-hoc, none adopted) and M6 plan
- OJ carton (camera v1.2 nominal, 0/192): planner rejected every side approach (tilt 90/75/60/45 x 19 raises: gripper-object collision
  at the grasp pose; 73.8 mm span vs 85 mm open gripper) and settled on 30 deg tilt, 9 cm raise: pads on the gable fin (true span
  15.9 mm, 174 mm above the bottom of a 194 mm carton). RGB mesh and CAD agree in the sim world (centroids < 1 cm).
- Tried, reverted: (a) antipodal closing-line rule (friction cone mu=0.5): OJ width unchanged (26.9 -> 28.7 mm), can lost every axis;
  (b) joint tilt x rotation x raise search: identical grasps on all cases (only one rotation fits the width), eraser/mouse/tomato still
  miss. OJ is at the 85 mm gripper's limit; not fixable by planning rules.
- M6 (next): RQ-U under ideal perception (labelled GT arm, charter RQ-P axis): GT nominals of the 5 held-out objects, base vs frozen
  SAC-12 vs SAC-14 (97 demos, no planning error), 4 seeds x 64 each.
- LABEL: every M6 result is the IDEAL-PERCEPTION (ORACLE) ARM: GT nominals, and the shape code on those cases is computed from the
  true object mesh (USD fallback, active only when meta.nominal_source == 'gt'; RGB cases without a planning mesh still raise).
  M6 numbers are never mixed into RGB-arm results.

## 2026-10-27 M5d real-to-sim on dev can (RGB mesh as the simulated object; eval on the true can, se2 base, seeded, s0-3)
| arm | can success | vs base 171/256 (wins/losses, p) |
|---|---|---|
| SAC-3 (trained on the true can, reference) | 210 | 43/4, p=2.8e-9 |
| R2S no augmentation | 98 | 13/86, p=2.3e-14 (much worse) |
| R2S + per-axis scale aug U(0.65,1.1) (dev true/RGB ratio range) | 168 | 10/13, p=0.68 |
- The RGB can mesh is 34-43% too large; a residual trained on it learns corrections for the wrong object. Scale randomisation removes
  the damage but gives no gain. => The SAC-3 gain needs the true geometry during training: the residual corrects the perception error
  feed-forward, which it cannot do for an object whose true shape it never experienced, from observations that do not reveal the error.
- Next (M5e): give the actor an observation that reveals the true object at execution time -- coarse per-finger contact force
  (--contact_obs; touch is what makes single policies generalise to unseen objects in Yin et al. 2023, Qi et al. 2023).
- OJ close-up (artifacts/m2/closeup/oj_fh12_base_s0, base B1-se2r, 16 envs): 0/16, all fail lift/hold. Video: the pads pinch the gable
  fin, the carton is lifted hanging from the fin, then slips out during transport and falls flat (hold_min_bottom ~0, drift 0.3-0.9 m).
  Confirms the planning diagnosis (gripper-limit side grasp rejected -> fin grasp).

## 2026-10-27 M6 (IDEAL-PERCEPTION / ORACLE ARM): 5 held-out objects, GT nominals, se2r, s0-3 x 64
- Base B1-se2r: ranch 7/256, OJ 0, tomato 0, eraser 0, mouse 0 (7/1280). First failed check is almost always lift: replaying the human
  grasp on a parallel gripper fails on unseen objects even with perfect perception (embodiment gap).
- SAC-12 (trained with simulated perception error) frozen: ranch 2, OJ 1, others 0 (3/1280): no transfer.
- SAC-14 (same recipe, 228 cases from 97 demos WITHOUT planning error + 3 dev GT nominals) training started 18:04 UTC.
- SAC-14 (oracle arm, no-error training set) frozen on the 5 held-out GT nominals: ranch 6/256, OJ/tomato/eraser/mouse 0 (6/1280) vs
  base 7/1280 (wins 2 / losses 3, p=1). No transfer even with perfect perception and matched training conditions.
- Reading: on unseen objects the replayed human grasp fails at lift in almost every episode; the bounded residual (small corrections
  around the nominal, Policy Decorator) cannot turn a base that never lifts into one that does. A residual needs a base with a reasonable
  success rate (Policy Decorator, ICLR 2025) -- true on the dev objects (SAC-3: 67% -> 82%) and on RGB ranch (87%, little room), false
  on the oracle held-out set (0.5%).

## 2026-10-28 M5e / SAC-15 = SAC-12 + actor contact_obs (per-finger force, noisy), seeded, paired vs eval_m5/base_det0_*
| object | SAC-15 | SAC-12 | base | SAC-15 wins/losses, p |
|---|---|---|---|---|
| ranch (held-out, s0-3) | 223/256 | 227 | 223 | 25/25, p=1 |
| can (dev, s0-1) | 87/128 | 87 | 86 | 5/4, p=1 |
| bbq (dev, s0-1) | 64/128 | 66 | 79 | 14/29, p=0.03 (worse) |
- Touch feedback changes nothing measurable; the pooled residual stays at the base on can/ranch and below it on bbq.

## 2026-10-28 Train-case diagnostic (peer queue_traindiag.sh): fit vs generalisation
Same seeded episodes on the residual's OWN training cases (rl/m2/diag_base_cases.py, s0-1, 256 envs each):
- SAC-12 on train_cases_v12 (213 cases): 198/512 vs base 200/512.  SAC-14 on train_cases_v14gt: 221/512 vs base 225/512.
=> The pooled residual does not beat the base even on the objects it was trained on: a FITTING failure, not a generalisation gap.
Data budget per object explains it: SAC-3 (one case) saw 256 envs x 4500 steps ~ 1.15M transitions of its object and gained +15 pts;
SAC-12 saw 256 x 12000 ~ 3.1M transitions over 213 cases ~ 14k per case (~80x less). ResDex reaches its multi-object result with
~11k envs x 20k iterations per stage. Next: measure how far parallel envs can scale on this GPU (256 -> 1024/2048) and whether a pooled
residual then fits a moderate number of cases (fit first, generalise second).

## 2026-10-28 M7 plan (follows the train-case diagnostic above)
- M7 (UniDexGrasp++ generalist-specialist, step 1): SAC-3 recipe specialists on 7 real-object demos of 4 objects (05, 10, 14, 25),
  paired base vs specialist on each, s0-1 x 64. If specialists replicate SAC-3, step 2 distils them into one shape-conditioned policy.

## 2026-10-28 M7 result (peer pipeline_m7.sh): SAC-3-recipe specialists on 7 real-object demos, se2r, seeded, s0-1
| case | specialist | base | wins/losses |
|---|---|---|---|
| o10_c2029__v00 | 42/128 | 39/128 | 4/1 |
| o14_c2030__v00 | 80/128 | 81/128 | 1/2 |
| o05_c2124__v00 | 33/128 | 28/128 | 6/1 |
| o25_c2723__v00 | 42/128 | 44/128 | 3/5 |
| o14_c2619__v00 | 34/128 | 35/128 | 5/6 |
| o25_c2936__v00 | 115/128 | 114/128 | 1/0 |
| o10_c2171__v00 | 94/128 | 95/128 | 8/9 |
- Pooled over the 7 cases: wins 28 / losses 24, exact McNemar p=0.68. The SAC-3 gain (can_fh) does NOT replicate per object
  with the same recipe/budget: the first bottleneck is RL optimisation itself, not pooling.
- Env-count probe (rl/m2/scale_probe.sh, 30 cases, 300 steps): 1024 envs 164 s / 6.7 GB, 2048 envs 188 s / 9.5 GB (incl. ~75 s Kit
  start-up) -> ~10-12x the transitions per hour of 256 envs. M8: the same specialists at 2048 envs, 9000 steps (16x data per case).
- M8 stopped at step 2530 of case o14_c2030 (2048 envs): training success plateau 0.55 and residual |a| 0.037 -- identical to the
  256-env M7 run (0.55, 0.038). 8-16x more data per case converges to the same near-zero residual: the limit is not data but the
  objective (TD3+BC pull towards zero dominates). Next M9: same case, bc_alpha 10 and 0 (plain SAC on the bounded residual).
- "M9" (exploration series, not a charter milestone): case o14_c2030 (base 81/128), SAC-3 recipe with bc_alpha 10 -> 82/128 (3/2, p=1);
  bc_alpha 0 -> 63/128 (20/38, p=0.025, worse). With M7 (2.5 -> 80) this is the third same-direction variant without a gain:
  STOP-LOSS per AGENTS.md first principle. The exploration series ("M5".."M9" labels in this log are exploration-series names, not
  charter milestones M0-M5) is closed. All held-out ranch evaluations in this series are post-hoc and not part of the RQ-U conclusion.

## 2026-10-28 Audit: ideal-perception ranch B1-se2r 7/256 vs RGB ranch 223/256 (CPU only; peer session; RQ-P validity check, no tuning)
- Same object.usda / physics / acceptance; both nominals self-consistent (implied place pose vs init+displacement: GT 0.0 mm, RGB 3.9 mm);
  both grasps on the true bottle (GT centred chord +-19.7 mm; RGB off-centre -24.5/+13.5 mm).
- Differences: (a) start pose -- GT bottle upright, RGB arm applies the RGB rest pose to the CAD (~18 deg tilt); (b) approach direction --
  GT diagonal (0.72,0.69,0) at (0.630,0.157) with ~45 deg wrist yaw, RGB ~+y at (0.544,0.079); (c) carry -- GT (-0.102,-0.262) m vs
  RGB (-0.046,-0.135) m.
- GT failures (eval_m6): first fail lift 161 / placed 83 / hold 4; hold_min_bottom median 1.7 cm; one-finger holds common -> off-axis
  closure in execution while the plan is centred. Hypothesis: far diagonal reach with ~45 deg yaw -> IK soft limits / se2r rot_off /
  TCP tracking error. Until checked, the M6 "embodiment gap even with perfect perception" reading is NOT established.
- Check queued after the charter batch: B0 and B1-se2 (no rot fallback) on GT ranch s0-1, close-up video s0 (rl/m2/queue_gt_ranch_check.sh).

## 2026-10-28 Charter batch v1 (rl/m2/charter_batch.sh; dev objects only; seeded, s0-3 x 64, paired McNemar vs B1-se2)

### RGB 名义（两条感知线）

| 物体 | B0 开环 | B1-se2 刚性重定向 | B1-se2 + 残差（vs B1：赢/输，p） |
|---|---|---|---|
| 汤罐 can | 63/256 (25%) | 171/256 (67%) | 210/256 (82%) · 43/4, p=2.8e-09 |
| BBQ 瓶 | 42/256 (16%) | 158/256 (62%) | 148/256 (58%) · 31/41, p=0.29 |
| 牛奶盒 | 0/256 (0%) | 0/256 (0%) | 0/256 (0%) · 0/0, p=1 |

### GT 名义（理想感知对照组）

| 物体 | B0 开环 | B1-se2 刚性重定向 | B1-se2 + 残差（vs B1：赢/输，p） |
|---|---|---|---|
| 汤罐 can | 66/256 (26%) | 204/256 (80%) | 221/256 (86%) · 19/2, p=0.00022 |
| BBQ 瓶 | 61/256 (24%) | 178/256 (70%) | 179/256 (70%) · 14/13, p=1 |
| 牛奶盒 | 19/256 (7%) | 57/256 (22%) | 125/256 (49%) · 70/2, p=1.1e-18 |

### 章程 M5 消融（汤罐，RGB 名义）

| 变体 | 成功（vs B1：赢/输，p） |
|---|---|
| 残差（主方案：无 mimic 项，有幅度惩罚） | 210/256 (82%) · 43/4, p=2.8e-09 |
| + mimic 奖励 | 183/256 (71%) · 20/8, p=0.036 |
| 去掉幅度惩罚 | 201/256 (79%) · 37/7, p=5.3e-06 |

### 失败出在哪项检查（RGB 名义，256 回合中未通过的回合数）

- 汤罐 can B1: withdraw_no_finger_contact 67, hold 65, lift 62, placed_within_30mm 62, carry_two_finger_95 62
- 汤罐 can B1+残差: withdraw_no_finger_contact 33, hold 29, lift 25, placed_within_30mm 25, carry_two_finger_95 25
- BBQ 瓶 B1: placed_within_30mm 83, withdraw_no_finger_contact 13, withdraw_axis_still 7, hold 7, withdraw_object_still 6
- BBQ 瓶 B1+残差: placed_within_30mm 96, hold 12, withdraw_no_finger_contact 11, withdraw_object_still 7, withdraw_axis_still 7
- 牛奶盒 B1: lift 256, placed_within_30mm 203, hold 202, release_drop 202, carry_two_finger_95 202
- 牛奶盒 B1+残差: lift 256, placed_within_30mm 144, hold 142, release_drop 142, carry_two_finger_95 142

图：artifacts/m2/charter_v1/fig_rq1.png
- Videos: charter_v1/pair_rgb_can/can_rgb_base_vs_res.mp4, charter_v1/pair_gt_carton_milk/milk_gt_base_vs_res.mp4 (s0, same episodes).
- GT-ranch check result (gt_ranch_check/, s0-1): B0 2/128, B1-se2 (no rot fallback) 2/128, same first failures (lift 68-75,
  placed 44-55). So it is NOT se2r's rot_off. Close-up video s0 (gt_ranch_check/B1se2_s0/grid16.mp4, story2.png): the gripper never
  reaches the bottle -- the arm moves to a different place and the bottle stays untouched. The GT held-out nominal's grasp (horizontal
  approach along (0.72,0.69,0) with ~45 deg wrist yaw at the far-left reach) is not executed by the arm: a kinematic-reachability
  failure of the nominal, not a perception or residual result. The M6 "embodiment gap even with perfect perception" reading is
  WITHDRAWN; M6 numbers stand only as "GT held-out nominals are mostly unreachable as planned".
- Literature fix direction (not done; would change the frozen planner): reachability-aware grasp selection (Vahrenkamp et al. 2013,
  reachability maps; standard IK-feasibility filtering of grasp candidates). Stop-loss: no further digging on the held-out GT arm.

## 2026-11-01 RQ-U FINAL (charter M4): U-PIPELINE-v1, frozen (tag u-pipeline-v1, docs/freeze/U-PIPELINE-v1.md), run once
Held-out objects, B1-se2, seeds 0-3 x 64, paired episodes (U-pipeline vs the human-rule nominal on the same motion):
| arm | object | human-rule grasp | U-pipeline | wins/losses | exact McNemar p |
|---|---|---|---|---|---|
| RGB | ranch bottle | 172/256 (67%) | 107/256 (42%) | 12/77 | 9e-13 (worse) |
| RGB | OJ carton | 0/256 | 33/256 (13%) | 33/0 | 2.3e-10 |
| oracle (GT motion) | ranch bottle | 6/256 (2%) | 164/256 (64%) | 162/4 | 6.7e-43 |
| oracle | tomato can | 0/256 | 246/256 (96%) | 246/0 | 1.8e-74 |
| oracle | mouse | 0/256 | 256/256 (100%) | 256/0 | 1.7e-77 |
| oracle | OJ carton | 0/256 | 0/256 | 0/0 | - |
| oracle | eraser | 0/256 | 0/256 | 0/0 | - |
- Unseen objects with a non-zero, significant success under the frozen pipeline: 4 of 7 object-arms (RGB: OJ; oracle: ranch,
  tomato, mouse). Worse than the human rule on 1 (RGB ranch: proxy picked k4 at 53% vs the human grasp at 53%, tie broken
  toward the earlier candidate; on the real object the human grasp was better -- a tie-break weakness of the frozen picker).
- Zero for OJ (oracle) and eraser: no GraspGenX candidate passed feasibility + IK on these GT motions; only the human grasp
  was rehearsed and it failed (0% proxy and real).
- Infrastructure note: the first launch created no output directories and ran no simulation (log kept as
  artifacts/rqu_final_launch1_nodirs.log); fixed in 5cdb3fe without touching the pipeline, then run once.
- Figures: artifacts/rqu_final/fig_rqu.png, artifacts/rqu_final/story_unseen.png; videos artifacts/rqu_final/eval/U_*_s0/grid16.mp4.

## 2026-11-01 RQ-U EXTENDED (oracle arm): frozen U-pipeline (unchanged since tag u-pipeline-v1) on 10 more never-used objects
Every non-dev HOT3D object with a real-object single-hand demo (first v00 case each; no selection by shape/outcome), GT motion,
B1-se2, seeds 0-1 x 64, paired with the human-rule grasp on the same motion (rl/m2/rqu_extended.sh):
| object | human-rule | U-pipeline | wins/losses | p |
|---|---|---|---|---|
| holder_black | 127/128 | 127/128 | 0/0 | 1 |
| spoon_wooden | 0 | 0 | - | - |
| potato_masher | 22/128 (17%) | 120/128 (94%) | 99/1 | 1.6e-28 |
| coffee_pot | 0 | 0 | - | - |
| mug_patterned | 0 | 1/128 | 1/0 | 1 |
| mug_white | 24/128 (19%) | 107/128 (84%) | 86/3 | 3.8e-22 |
| vase | 16/128 | 14/128 | 0/2 | 0.5 |
| holder_gray | 108/128 | 107/128 | 2/3 | 1 |
| dino_toy | 0 | 0 | - | - |
| puzzle_toy | 127/128 | 126/128 | 0/1 | 1 |
Total 602/1280 vs 424/1280. The proxy picker kept the human grasp where it was already good (holders, 'kh') and replaced it
where a model grasp rehearsed better (masher, white mug). Zero on objects wider than the 85 mm gripper without a graspable part
(spoon 18 mm thin/309 mm long, coffee pot, dino, patterned mug).
Across all 15 unseen objects of the oracle arm (5 held-out + 10 extended): mean 22% -> 49%; >= 50% success on 8/15 objects;
no object significantly worse. Figures artifacts/rqu_extended/fig_rqu15.png, story_ext.png.

## 2026-11-04 RQ-U EXTENDED, RGB arm -- protocol (written before any perception result of these objects)
- Objects/clips: the 10 extended objects and demos of rl/m2/rqu_extended.sh (first real-object single-hand demo each).
- Input frame = screened move_start; window [move_start-30, move_end+60] (M4 rule); prompt "a <HOT3D object name>." written
  in plain English (a black holder / a wooden spoon / a potato masher / a coffee pot / a patterned mug / a white mug / a vase /
  a gray holder / a dino toy / a puzzle toy) -- dataset metadata, no geometry.
- Chain: artifacts/m3_rgb/m4_chain.sh unchanged (SAM 3D line, hand ruler v2, SAM2, HaWoR, ForeHOI, register, tracker v2d) with
  camera CAMERA_UP_RULE=v1.2 (the version used for the OJ carton) -> RGB nominal v1.4 (rl/m3/ext_nominals.py).
- Then the frozen U-pipeline (u-pipeline-v1) vs the human-rule RGB nominal, B1-se2, seeds 0-1 x 64 (rl/m3/rgb_ext_eval.sh).
- Every failure (perception, nominal planning, execution) is recorded; no clip, prompt, rule or threshold is changed.

### RQ-U extended RGB arm -- perception stage result (frozen chain, rl/m3/rgb_ext.sh)
- Infrastructure bug: commands inside the `while read` loop read the loop's stdin and ate 2 characters of some object names
  (oon_wooden, o_masher, older_gray, zzle_toy). Data per case are correct (OID, clip, window, prompt were read intact);
  only directory names are truncated. spoon_wooden__fh is a symlink to oon_wooden__fh. Fixed in later scripts (`< /dev/null`).
- GT (human-rule) nominal infeasible for coffee_pot and mug_patterned (no feasible tilt/raise) -> not run.
- Frozen chain completed perception for the other 8; RGB nominal v1.4 built for spoon_wooden and vase only. The other 6 failed
  at the human-rule grasp step ("no closing axis fits" x5, "no feasible tilt/raise" x1): the HaWoR fingertips' closing line
  misses the RGB mesh (hand-object registration), as for mouse/eraser in M4.
- POST-HOC U-pipeline v1.1 (labelled, not part of the frozen RQ-U conclusion): rl/m3/rgb_nominal.py U_PLACEHOLDER_GRASP=1
  keeps the demo's RGB object motion with a placeholder grasp at the mesh box centre when the human grasp cannot be planned;
  the frozen U-pipeline then chooses the grasp. Applied to the 6 objects above + held-out whiteboard_eraser and mouse
  (artifacts/m3_rgb/nominal_rgb_v14_u11, rl/m3/rgb_u11_eval.sh).

### RQ-U extended RGB arm -- results (seeds 0-1 x 64, B1-se2)
Formal (frozen chain + frozen U-pipeline): vase 29/128 (23%) vs human-rule 0/128; spoon_wooden 0 vs 0.
Pure-RGB formal total so far (4 unseen objects): ranch 42% (human 67%), OJ 13% (0), vase 23% (0), spoon 0 (0).
POST-HOC U-pipeline v1.1 (placeholder grasp where the human-rule grasp could not be planned; human-rule = not plannable):
| object | U v1.1 | proxy pick (proxy success) |
|---|---|---|
| puzzle_toy | 113/128 (88%) | k1 (0.97) |
| holder_black | 109/128 (85%) | k0 (0.00: all proxies 0, real 85% -- the hull proxy can be pessimistic) |
| holder_gray | 55/128 (43%) | k0 (0.81) |
| mouse (held-out) | 9/128 (7%) | k1 (0.44) |
| potato_masher, mug_white, dino_toy, whiteboard_eraser (held-out) | 0 | all proxies 0 |
potato_masher/mug_white reach 94%/84% with GT motion: their RGB failure is the perceived object motion/start pose, not the grasp.
Figures: artifacts/rqu_rgb_u11/fig_rgb12.png, story_rgb.png.

## 2026-11-13 模块优化阶段启动：二级测试集 HO-Cap 冻结；残差算法换 PPO 的文献对齐
- 用户同意：HOT3D 18 个已评估物体转为开发池；模块划分与优先级见 `docs/module_optimization_plan.md`（模块 A–H）。
- 二级测试集：HO-Cap（CC BY 4.0，HoloLens 第一视角）。64 物体中 15 个过尺寸规则，13 个有合格单手片段 → 测试集 13 物体。
  只用 GT 网格尺寸、元数据（远程只读 meta.yaml）和 GT 运动选片，未打开任何图像。冻结记录 `docs/freeze/LEVEL2-HOCAP-v1.md`，
  结果 `artifacts/level2_hocap/test_choice.json`。章程升 v2.1。
- 用户决定残差算法由 SAC + TD3+BC 换为 PPO。旧 PPO 失败主因（价值噪声大、样本少、γ 0.95 下稀疏撤离信号传不回）与文献对策、
  推荐配方、止损（汤罐 RGB 上最多 3 个变体，不胜 SAC-3 则 SAC 保持主方案）见 `docs/ppo_switch_plan.md`。未开始训练。

## 2026-11-13 PPO-1：残差 PPO（配方 V1，docs/ppo_switch_plan.md）在汤罐 RGB 名义上（开发物体）
- 训练：skrl PPO，2048 env × 32 步/更新，200 次更新（6400 时步，约 1 h 30 min），γ 0.995、价值归一化、前 10 次只训评论家，
  奖励 = SAC-3 同一组 + 新事件项 wd_clean（撤离结束全程无指接触 +5）。B1-se2 底座，训练种子 0。`rl/m2/chain_ppo1.sh`。
- 评估（与 charter batch v1 同口径：固定种子观测噪声、PHYSX_DET=0、s0–3 × 64，逐回合扰动一致已核对）：

| 方法 | 成功 | vs B1-se2（赢/输，p） | vs SAC-3（赢/输，p） |
|---|---|---|---|
| B1-se2 | 171/256（67%） | — | — |
| SAC-3 残差 | 210/256（82%） | 43/4，2.8e-9 | — |
| **PPO-1 残差** | **245/256（96%）** | 74/0，1.1e-22 | 39/4，3.1e-8 |

- 失败项（回合可同时挂多项）：PPO 抬起失败 7、撤离蹭物 6；SAC-3 撤离蹭物 33、抬起 25。成功回合放置误差中位 9.6 mm（B1 8.4、SAC 8.1）。
- 注意：(1) 只有 1 个训练种子；(2) PPO-1 同时改了算法和奖励（多了 wd_clean），提升不能全归于算法，需要拆分对照；
  (3) 训练末期残差位置幅值仍在上升（0.045 → 0.096，tanh 前单位），未见平台。

## 2026-11-27 PPO-1 对照实验（汤罐，纯 RGB 名义动作，B1-se2 底座，s0–3×64 配对）

- PPO-1 换训练种子 1：169/256，与只用底座（本次读取 168/256）无差别（赢 34 输 33）；动作噪声标准差没有下降（0.105），学习率被调到 1e-5。PPO-1 的 245/256 **没有复现**。
- PPO-1 去掉 wd_clean 奖励：训练在第 992 步出现 NaN（KL 自适应学习率此前升到 5.8e-3，是设定值 1e-4 的 58 倍），评估 0/256。**无效运行**，不能用来判断 wd_clean 的作用。
- SAC-3 配方加 wd_clean：203/256，与 SAC-3 的 210/256 相近；奖励本身没有让 SAC 变好。
- 结论：PPO-1 的好结果对训练种子敏感，不能写成“PPO 优于 SAC”。下一步 PPO-2：学习率上限 1e-3，训练种子 0/1/2（`rl/m2/chain_ppo2.sh`）。止损：这是 PPO 的最后一个变体，三个种子不一致就回到 SAC。
- 未核对：底座 B1-se2 上次报告 171/256，本次从 `artifacts/m3_rgb/runs_rgb_v14` 读到 168/256。

## 2026-11-27 PPO-2（学习率上限 1e-3，其余同 PPO-1），汤罐纯 RGB，训练种子 0/1/2

- 成功：246/256、247/256、247/256（底座 168/256）。对底座配对：赢 83–84、输 4–6，p ≤ 1e-18。三条训练曲线一致：学习率停在上限 1e-3，动作标准差 0.10→0.062–0.065。
- 与 PPO-1（245/256）无差别（赢 5–7、输 3–6）。PPO-1 种子敏感的原因确认为学习率上限过高（当时升到 5.8e-3）。
- 未解决：残差幅度训练结束时仍在上升（位置分量 0.085–0.10，归一化单位）；“去掉 wd_clean”的对照还没有有效结果；只在一个物体上验证。
- 未核对：SAC-3 的对比数字，上次报告 210/256，`artifacts/m2/eval_v14/can_soup_fh_sac3_se2_random_s*` 读到 219/256（可能是评估协议不同的两批）；PPO-2 对后者赢 35–36、输 8。

## 2026-11-30 PPO-2 在章程 6 个格子上（每物体一个残差，训练种子 0；s0–3×64，与 charter_v1 的 B1-se2、SAC-3 配方逐回合配对）

| 格子 | B1-se2 | SAC 残差 | PPO-2 残差 | PPO-2 对 SAC（赢/输，p） |
|---|---|---|---|---|
| RGB 汤罐 | 171 | 210 | 246 | 39/3，6e-9 |
| RGB BBQ 瓶 | 158 | 148 | 176 | 69/41，0.01 |
| RGB 牛奶盒 | 0 | 0 | 0 | — |
| GT 汤罐 | 204 | 221 | 234 | 18/5，0.01 |
| GT BBQ 瓶 | 178 | 179 | 204 | 44/19，0.002 |
| GT 牛奶盒 | 57 | 125 | 150 | 35/10，2e-4 |
| RGB 合计 /768 | 329 | 358 | 422 | |
| GT 合计 /768 | 439 | 525 | 588 | |

- wd_clean 对照（RGB 汤罐）：PPO-2 去掉 wd_clean = 203/256（对 PPO-2 赢 1 输 44；与 SAC 210 无差别 26/33）；SAC 加 wd_clean = 203/256。
  即算法或奖励单独换都没有提升，PPO 与 wd_clean 合用才有。去掉后“撤离时手指未碰物体”通过率 0.84（s0）。
- 失败/局限：RGB 牛奶盒三种方法都是 0（抬起检查 0，名义动作本身不可行，残差救不了）；RGB BBQ 瓶 PPO-2 对底座不显著（61/43，p=0.1），放置 30 mm 内只有 0.70；
  除 RGB 汤罐外都只有一个训练种子。
- 更正：先前“SAC 219、B1 168”来自较早一批评估（eval_v14 / runs_rgb_v14），正式比较一律用 charter_v1（210、171）。

## 2026-11-30 模块 D：contact-scale v1（变体 V1，沿视线缩放 λ）——未达门槛

- 规则 `perception/contact_scale.py`（RGB-only）；GT 打分 `artifacts/module_d/cs1/registration_d.json`；HOT3D 开发池 16 物体（post-hoc）。
- 模块指标：预测指尖→预测物体表面 中位 87→55 mm（−37%，达标）；物体深度误差 103→82 mm。9 个物体求出 λ，6 个无握持候选帧，白板擦按 50 mm 规则拒绝。
- 出口指标：可规划物体 6→6（门槛 +2，**未达**）。橙汁盒 λ=1.23 后网格变为真实的 1.24 倍，超出夹爪开口；鼠标仍无可行抓取；灰色支架闭合线不穿过网格。
- 端到端回归（只用底座 B1-se2，s0–1×64，配对）：汤罐 86→87，BBQ 瓶 79→62（赢 24 输 41，p=0.046，**变差**），牧场酱瓶 84→89，牛奶盒/木勺/花瓶前后都是 0。合计 249→238。
- 更正：基线可规划物体是 6 个（先前写 7）。
- 结论：V1 改善了贴合但没有带来可规划物体或成功率；止损计数 1/3。

## 2026-11-30 RQ1 “从零 RL”基线（scratch-1x / scratch-4x / scratch-pg-1x）——完成，止损定稿

- 服务：章程 RQ1（残差 mimic vs 从零 RL）；这是章程里唯一还没跑的对照。出处：Human2Sim2Robot（CoRL 2025，arXiv 2504.12609）与
  X-Sim（arXiv 2505.07096）的配方——从抓前位姿开始、以物体轨迹为奖励、PPO 从零训练。没有移植它们的代码（IsaacGym/ManiSkill、灵巧手）。
- 实现：`ResidualEnv(scratch=True)`（`rl/m2/residual_env.py`）。名义动作（含 B1-se2 变换）只执行到 `approach_above` 结束，即把夹爪送到
  估计物体上方的抓前位姿；从 `descend` 第一步起策略自己积分 TCP/夹爪指令（每 20 Hz 步最多 1 cm、5°、10 mm；零动作 = 不动），
  观测里的机器人名义换成自己的指令和“0.5 s 后参考物体位姿”。奖励：track（搬运期物体贴近参考轨迹）、place、contact、lift_bonus、
  wd_contact、wd_clean、fell + 成功 20；dense 用绝对值。探索标准差 0.5（上限 1.0）。
- 与 PPO-2 相比只改一个变量：策略输出不再是名义动作上的有界残差。环境、扰动、观测噪声、成功判据、PPO 超参与学习率上限 1e-3 相同；
  奖励为从零学习补了稠密项（PPO-2 不需要，因为名义已提供动作）。
- 两个预算：scratch-1x = 6400 时步 × 2048 环境（与 PPO-2 相同）；scratch-4x = 25600 时步。评估 s0–3 × 64，与 charter_v1 逐回合配对。
  脚本 `rl/m2/chain_scratch.sh`，输出 `artifacts/m2/scratch_v1/`。
- 文献核对：Human2Sim2Robot §4.5 自己做过“残差策略”消融，结论是残差“substantially worse”，理由是手姿估计不准导致底座动作差；
  只有奖励曲线、无数字、仿真单任务 3 种子。与我们不矛盾：他们的底座是重定向的灵巧手关节轨迹，我们的底座 B1-se2 在汤罐 RGB 上已有 67% 成功。
- **scratch-1x 结果（同预算 6400 时步 × 2048 环境，训练 69 分钟，单训练种子 0）**：汤罐 RGB 名义，s0–3 × 64 = **0/256**
  （同一批扰动：B1-se2 171/256，残差 PPO-2 246/256）。检查项：lift 0%、carry_two_finger 0%、placed_within_30mm 0%。
  训练曲线（tensorboard）：/rew/contact 末值 1e-3，/check/lift 全程 0，抓前到位误差从 22 mm 涨到约 130 mm，探索标准差 0.5→0.31；
  录像 `artifacts/m2/scratch_v1/scratch_1x_s0/grid16.mp4`（三帧拼图 `scratch_1x_s0_frames.jpg`）显示夹爪接管后漂离罐子，从未形成抓取。
- 解读的限制：0/256 说明“同预算下从零学不出抓取”，但这一档接管点在下降之前，且没有“靠近物体”的奖励，比 Human2Sim2Robot 的
  “手已在物体周围的抓前位姿”更难，不能当成对该论文配方的忠实复现。单训练种子。
- 补一个更忠实的变体 **scratch-pg-1x**（`--scratch_from close`，`rl/m2/chain_scratch_pg.sh`）：名义动作执行到下降结束，夹爪张开
  套在物体两侧时才交给策略，其余与 scratch-1x 相同、同预算。排在 scratch-4x 之后自动运行。按止损规则这是从零基线的最后一个变体。

## 2026-12-01 模块 D：contact-depth v1（变体 V2，只改搬运期间逐帧深度，尺寸不变）；PPO-2 池内两物体

- 诊断：物体深度误差出现在搬运段（手遮挡 → 跟踪器重定位 → 深度漂移），不是整段的固定尺度。橙汁盒跟踪深度：搬运前 0.51 m，搬运中 0.20 m。
- 规则 `perception/contact_depth.py`（RGB-only）。GT 打分 `artifacts/module_d/cs2/registration_d.json`（开发池 16 物体，post-hoc）：
  预测指尖→预测物体表面 中位 87→26 mm；GT 指尖→预测物体表面 91→37 mm；物体深度误差 103→51 mm。
  10 个被修正的物体：61→17 mm、61→35 mm、83→48 mm。6 个无握持候选帧（跟踪丢失 4、选错手 1、白杯 1），未修改。
- 可规划物体（人类抓法规则）仍为 6：橙汁盒、鼠标、灰色支架、白板擦现在失败在夹爪可行性检查（指垫/手掌与人手位置或桌面碰撞），
  不再是“闭合线不穿过网格”。下一步用已冻结的 U 流程 v1.1（GraspGenX 重规划抓取）接这 4 个物体：`rl/m3/cs2_u11.sh`。
- PPO-2 池内物体（纯 RGB，训练种子 0，s0–3×64）：牧场酱瓶 178/256（底座 s0–1 为 84/128）；花瓶 0/256
  （抬起 0.69→0.95，但放置 30 mm 内 0.17、撤离时物体不动 0.16：放下后倒）。

## 2026-12-01 模块 D：contact-depth v1 的端到端回归——对原本可规划的物体有害

- 只用底座 B1-se2，s0–1×64，与 `__fh` 配对：汤罐 86→0（抬起 0；规划夹宽 79→54 mm，小于真实罐径），牧场酱瓶 84→4（放置 30 mm 内 0.02），
  BBQ 瓶 79→83（无差别），牛奶盒/木勺/花瓶前后都是 0。合计 249→87。
- 原因：(1) 物体沿视线滑动总能让指尖贴上表面，所以“最优深度下指尖 ≤ 50 mm”的保留规则形同虚设；(2) 搬运窗口前段手尚未握住物体的帧也被修正
  （汤罐 μ 先 1.2–1.74 后 0.8，双峰）；(3) 抓取点对 1–2 cm 的改动很敏感。配准指标变好不等于端到端变好。
- 决定：contact-depth v1 不替换冻结链路。只在“冻结链路给不出可规划名义”的物体上作为后备使用（与 U 流程 v1.1 合用，`rl/m3/cs2_u11.sh` 正在评估）。
  止损计数 2/3；后备方案若无收益，模块 D 停止，转模块 C（搬运段遮挡下的跟踪）。
- **scratch-4x（4 倍预算，25600 时步，训练 4 h 53 min）**：**0/256**，lift 0/256。曲线：/rew/track 0.12→0.17、抓前到位误差 120–150 mm、
  探索标准差 0.5→0.18，即收敛到“不碰罐子”的局部最优（碰倒被罚，不碰还能拿前半段轨迹奖励）。
- **scratch-pg-1x（接管点改为 close 起点，同预算，训练 72 min）**：最终存档 **8/256**。lift 229、placed_within_30mm 227，但
  gripper_reopened 29、withdraw_no_finger_contact 115 —— 抓/抬/搬/放学会了，输在松开与撤离。训练成功率（随机策略，tensorboard
  /success/episode_rate）在 3200 步到 0.68 后退化到 ≈0。
- **scratch-pg-1x 的 3200 步存档（只按训练曲线选，未看评估）**：**158/256**（61/69/59/58%）。失败主要在撤离：withdraw_no_finger_contact 182、
  withdraw_object_still 200。与残差 PPO-2 seed0（246/256）逐回合配对：仅 PPO-2 成功 90、仅从零成功 2，精确 McNemar p≈1.7e-24；
  与 B1-se2（171/256）配对：63 vs 50，p=0.26，无显著差别。脚本 `rl/m2/eval_scratch_pg_peak.sh`，录像
  `artifacts/m2/scratch_v1/scratch_pg_1x_ck3200_s0/grid16.mp4`。
- **RQ1 结论（汤罐 RGB，开发物体，各 1 个训练种子）**：从零 RL 在最有利条件下（抓取位接管 + 稠密奖励 + 挑训练峰值存档）≈ B1-se2 水平
  （158 vs 171），显著低于残差 PPO-2（246）；不给抓取位则 0/256，4 倍预算也无效；且训练后期退化，最终存档 8/256。
  限制：单训练种子；峰值存档的选择是 PPO-2 不需要的额外优待（PPO-2 用最终存档）；只在一个开发物体上。按止损规则不再加变体。

## 2026-12-01 模块 D 止损：contact-depth v1 作为后备 + U 流程 v1.1，无收益

- 做法：只对冻结链路给不出可规划名义的 4 个开发池物体（橙汁盒、鼠标、灰色支架、白板擦）使用 contact-depth v1 修正后的轨迹
  （`__cs2`），占位抓取 → GraspGenX 候选 → 凸包预演（seed 100×32）选 1 个 → B1-se2 报告评估 s0–1×64。脚本 `rl/m3/cs2_u11.sh`，
  结果 `artifacts/module_d/cs2/u11/`。
- 结果（成功/128；括号内为同流程在 `__fh` 上的旧值）：灰色支架 51/128 = 40%（≈43%）；橙汁盒 0（≈13%）；鼠标 0（≈7%）；白板擦 0（0%）。
  没有一个物体变好。
- 决定：按止损规则（V1 contact-scale、V2 contact-depth、V2 后备，共 3 次同方向尝试）模块 D 的“用手修正物体深度”方向停止；
  冻结链路不变。可保留的结论：误差拆解（手 ≈3 cm、物体 ≈10 cm）、深度在搬运段遮挡下漂移这一原因定位、以及
  “配准指标改善 ≠ 端到端改善”这一条方法学观察。下一步转模块 C：从源头处理搬运段的深度漂移。

## 2026-12-01 模块 C 基线测量（物体 6D 跟踪 v2d，HOT3D 开发池 16 物体，真值只用于打分，事后）

- 脚本 `scripts/eval_tracking_c.py --gt`，结果 `artifacts/module_c/baseline/tracking_c.json`。没有重跑感知。阶段按真值名义的
  move_start/move_end 划分：搬运前 / 搬运中。4 个图像里就跟丢的物体（番茄罐、恐龙、压泥器、拼图，图像偏差 200–400 px）单列，以下为其余 12 个的中位数。
- 覆盖率：搬运段有位姿的帧 96–100%。
- 图像平面中心偏差：搬运前 8 px，搬运中 13 px（图像宽 1408 px）。
- 深度误差绝对值：参考帧 57 mm；搬运前 116 mm；搬运中 107 mm；12 个物体搬运前全部偏近。搬运段相对搬运前的深度变化（漂移）绝对值中位 83 mm。
- 旋转变化误差（相对首个跟踪帧的转动，预测 vs 真值）：搬运前 5°，搬运中 53°（对称物体绕对称轴的部分不可观测，数值偏悲观）。
- 深度相对误差与网格尺寸误差的相关系数：搬运前 0.40，搬运中 −0.07 → “网格大小错”不是深度错的主因。
- MoGe-2 自带米制深度（未用手尺缩放）在参考帧：中位 47 mm（跟踪器 57 mm），12 个里 7 个更好；MoGe 普遍偏远（+0–19%），跟踪器偏近（−5–27%）。
  单帧上没有决定性优势。
- 结论：图像平面跟踪可用；要修的是两件事——搬运段的转动（53°）和深度（≈11 cm）。下一步先查文献确认可运行的“基于网格的渲染比对式跟踪”方案。

## 2026-12-07 模块 C 上限诊断（事后，开发池，诊断中故意使用真值跟踪，不计入 RGB 成绩）

服务 RQ-U。问题：换物体跟踪器之前，先量"跟踪完全正确时成功率最多提高多少"。
做法：`scripts/oracle_c_cases.py` 生成两种对照案例——`__oz`（只把每帧深度换成真值）、`__om`（起始帧深度换成真值，之后的运动全部用真值）；
物体网格、手、抓取规划都不变。

1. 人手抓法（rule v1.4）可规划物体数（16 个开发池物体）：现有跟踪 6，`__oz` 5，`__om` 6。抓取由"手相对物体"算出，只修物体不修手并不增加可规划数。
2. 抓取重新规划流程 U v1.1（占位抓取 → GraspGenX 候选 → 凸包彩排 seed 100×32 → 正式评估 seeds 0–1 × 64，B1-se2 随机扰动），`__om`（`scripts/module_c/oracle_om_u11.sh`）：

| 物体 | RGB 跟踪（事后 v1.1） | 真值运动 `__om` | 理想感知臂 |
|---|---|---|---|
| 白杯 | 0/128 | 123/128 (96%) | 107/128 |
| 鼠标 | 9/128 (7%) | 126/128 (98%) | 256/256 |
| 灰色收纳架 | 55/128 (43%) | 64/128 (50%) | 107/128 |
| 橙汁盒 | 33/256 (13%) | 0/128 | 0/256 |

结论：对 U 流程，物体跟踪是白杯、鼠标的决定性瓶颈（+96、+91 个百分点）；灰色架只 +7（剩余差距来自网格/抓取）；橙汁盒理想感知也为 0（夹爪宽度限制，不是感知问题）。
附带发现：白杯 6 个候选彩排全部 0/32，正式评估 96% → 凸包彩排过于悲观的又一例（F 模块待办）。
另：番茄罐、恐龙、压泥器、拼图在起始帧就定位错误（像素误差 190–700），属 A/B 模块。
决定：C 模块值得投入。下一步先用 `__oz`+U 区分"深度"与"转动"哪个是主因，再选跟踪器（候选 RGBTrack arXiv 2506.17119，仓库 GreatenAnoymous/RGBTrack 存在，许可为自定义/沿用 FoundationPose，学术使用）。

### 2026-12-07 补充：只修深度（`__oz`）+ U v1.1（事后，开发池，诊断用真值）
`scripts/module_c/oracle_oz_u11.sh`：白杯 0/128，鼠标 5/128（4%）；对比真值运动 `__om` 白杯 123/128、鼠标 126/128，现有 RGB 跟踪 0/128、9/128。
结论：只把深度换成真值没有收益；收益来自运动（主要是转动）正确。跟踪器必须解决搬运段的转动误差（基线中位 53°），单修深度/尺度不够。
备注：白杯候选 k3 的彩排因上一会话中断留下残缺目录而报错，未重跑（其余 5 个候选均为 0，不影响结论）。

## 2026-12-07 模块 C：RGBTrack 接入 + 放置姿态先验（开发池，事后；跟踪不读真值，真值只用于打分）

服务 RQ-U。RGBTrack（arXiv 2506.17119，无深度的 FoundationPose 渲染-比对；`tools/RGBTrack`，环境 `tools/rgbtrack_env`，安装记录 `tools/rgbtrack_install.md`）。
接入脚本 `perception/track_rgbtrack.py`：起始位姿、网格、内参沿用现有 RGB 链，只替换逐帧跟踪。

跟踪打分（搬运段中位数；转动误差 / 位置误差）：
| 版本 | 白杯 | 鼠标 |
|---|---|---|
| v2d 原跟踪器 | 78° / 258 mm | 77° / 321 mm |
| `__rt` 灰色网格 | 48° / 86 mm | 88° / 78 mm |
| `__rtm` + 上游掩码恢复 | 105° / 105 mm | 162° / 126 mm |
| `__rtt` + 起始帧贴图 | 39° / 95 mm | 81° / 79 mm |
| `__rttm` 贴图 + 掩码恢复 | 166° / 97 mm | 130° / 131 mm |
4 个变体到止损线，不再试 RGBTrack 变体；保留 `__rtt`。

仿真（U v1.1，seeds 0–1 × 64，B1-se2 随机扰动）：
- `__rtt`：白杯 0/128，但抓起/搬运/放到 30 mm 内均为 100%（v2d 为 0%/23%/6%），只在松手后倒下（放置时倾斜 36°）；鼠标 0/128（616 个候选无一通过全轨迹可达性，放置倾斜 127°）。
- `__rtt` + 放置姿态先验（`PLACE_UPRIGHT=1`，rl/m3/rgb_nominal.py：开始时朝下的面放置时仍朝下，保留水平转向，倾斜 ≤ 60° 时去除并在搬运段线性过渡）：
  - 冻结的彩排选择规则：白杯 0/128——凸包彩排里 5 个生成候选全 0/32，占位人手抓法 1/32 被选中（失败记录；F 模块彩排过于悲观的第三例）。
  - 强制使用排名第一的候选 k0（与无先验那次同一候选 cand 7，隔离先验的作用）：**白杯 127/128（99%）**。注意：这不是冻结流程的结果，是"彩排不误杀"条件下的结果。
  - 鼠标 0/128：倾斜 127° > 60°，先验未生效；转动跟踪仍是瓶颈。
结论：RGBTrack + 放置先验把白杯从"抓不起来"推进到"除抓法选择外全通"；下一步 F 模块（彩排形状/选择规则）是白杯的最后一道门，鼠标需要更好的搬运段转动来源（候选：手腕转动，ZeroMimic arXiv 2503.23877）。

### 2026-12-07 诊断：搬运段用手的转动代替物体转动（开发池，事后，真值只用于打分）
`scripts/diag_hand_rotation.py`：搬运段内"相对搬运起点的转动变化"误差（相机系，中位数），16 个开发池物体的中位：
手（HaWoR 手网格 778 顶点刚性拟合）19.6°；原跟踪器 v2d 41.2°；"假设不转"（= 真值转动量本身）约 28°。
手更准的物体：BBQ 8° vs 28°、番茄罐 19° vs 58°、橙汁盒 25° vs 60°、恐龙 7° vs 133°、鼠标 19° vs 71°、白杯 20° vs 54°、板擦 33° vs 92°；
手更差的：黑色收纳架 106° vs 45°、木勺 158° vs 92°、牛奶盒 26° vs 11°。
接入名义动作（`HAND_ROT=1`，rl/m3/rgb_nominal.py，默认关闭）：鼠标放置倾斜 127° → 72°，仍 > 60°，未做仿真。逐帧看，鼠标的手转动误差在松手前后升到 36–43°
（手指张开、手离开，刚性假设失效；RGB 搬运窗口 229–361 比真值 229–302 长）。
结论：手的转动在搬运中段是更好的来源，但放置时刻不可靠；鼠标到此止损（跟踪器变体、放置先验、手转动三种思路），不再为单个物体深挖。HAND_ROT 保留为可选项，未采用。

## 2026-12-07 模块 F：U 流程 v1.2 首测（视线点云 + 挖空彩排形状；开发池，事后）

服务 RQ-U。v1.2 = v1.1 同时改两处：(a) 机器人侧点云改为真实视线判断（U_CLOUD=raycast），(b) 彩排形状由凸包改为自由空间挖空（U_PROXY_SHAPE=carve）。
正式评估 seeds 0–1 × 64，`scripts/module_f/u12.sh`，输出 `artifacts/module_f/u12`。

| 物体 | v1.1 | v1.2 | 彩排最高分 (v1.2) | 选中 |
|---|---|---|---|---|
| mug_white__rtt（+放置竖直先验） | 0/128（冻结选择）；127/128（强制 k0） | **120/128** | 19/32 | k0 |
| holder_black | 109/128 | **40/128（退步）** | 3/32 | k0 |
| holder_gray | 55/128 | 53/128 | 21/32 | kh |
| puzzle_toy | 113/128 | 105/128 | 32/32 | k0 |

结论：白杯的彩排误杀被修好（冻结流程自动选出 k0）。黑色收纳架严重退步；(a) 改点云同时改变了 GraspGenX 的候选集合，两个变量混在一起。
已启动消融 v1.2b（`artifacts/module_f/u12b`）：候选沿用 v1.1 的点云，只把彩排形状换成挖空，用来分离两个变量。v1.2 现状不采用。

### 消融 v1.2b：候选沿用 v1.1 点云，只换彩排形状（采用）

`artifacts/module_f/u12b`；开发池，事后；seeds 0–1 × 64。

| 物体 | v1.1（凸包彩排） | v1.2（新点云+挖空） | **v1.2b（旧候选+挖空）** | v1.2b 彩排：选中/分数 |
|---|---|---|---|---|
| mug_white__rtt（+放置竖直先验） | 0/128 | 120/128 | **127/128** | k0 32/32 |
| holder_black | 109/128 | 40/128 | **106/128** | k1 6/32 |
| holder_gray | 55/128 | 53/128 | **58/128** | k3 23/32 |
| puzzle_toy | 113/128 | 105/128 | **107/128** | k0 32/32 |

结论：彩排形状（挖空）是有效改动；视线点云作为 GraspGenX 的输入会让候选变差（黑色收纳架 109→40），只用于挖空。
采用 v1.2b 作为 U 流程 v1.2 的定义（`U12_CANDS=<v1.1 grasps>` 模式）。F 模块彩排形状到此为止（2 个变体）。
剩余 4 个开发池物体（potato_masher、dino_toy、whiteboard_eraser、mouse；v1.1 均≈0，瓶颈在 A/C 模块）回归检查运行中（run2.log）。

### v1.2 回归检查：其余 4 个开发池物体（事后）

`artifacts/module_f/u12b/run2.log`。potato_masher 0/128、dino_toy 0/128、whiteboard_eraser 0/128、mouse 9/128 —— 与 v1.1 完全相同（0/0/0/9）。
挖空体积占凸包：potato_masher 44%、dino_toy 76%、eraser 98%、mouse 98%。这 4 个物体的瓶颈在上游（起始帧 / 跟踪），彩排形状不是限制因素。
U 流程 v1.2 在 8 个 RGB-U 物体上：1 个大幅提升（白杯，需配合 RGBTrack + 放置竖直先验），7 个不变。

## 2026-12-07 模块 E：cuRobo 已安装验证，接入暂缓（先量上限）

服务 RQ-U。cuRobo v0.7.8（arXiv 2310.17274，v1 API；上游 main 已是 V2 重写版，未用）装在独立环境 `tools/curobo_env`，冒烟测试通过
（Franka 绕障规划成功，规划 46 ms，批量 IK 100/100；`tools/curobo_install.md`，`artifacts/curobo_install/smoke.json`）。项目没有现成的 Franka+Robotiq 2F-85 cuRobo 配置，需自建碰撞球。

接入前先量收益上限（U 流程 v1.2，8 个 RGB-U 开发池物体，1024 回合，事后）：前面所有检查都通过、只败在撤离检查的回合 = **13/1024（1.3%）**，全部在 holder_black。
其余失败都发生在撤离之前（抓不起来 / 放置偏差）。另外名义撤离路径在生成时已做过沿接近方向 0–10 cm 的间隙检查（`GripperClearance.check`），
离线规划器在名义几何上看不到执行时的偏差（尺寸 ±10%、物体在手里滑动），所以真实收益还会低于这个上限。
决定：不接入 cuRobo 撤离规划（预期 ≤1.3 个百分点，不值得自建机器人配置）；环境保留。优先级转到失败占比最大的上游：3 个物体 0/128（potato_masher、dino_toy、whiteboard_eraser）。

## 2026-12-07 范围调整：只做规则形状物体（用户决定）

用户决定不再为不规则物体投入。判据：实心度（体积/凸包体积）≥ 0.80，只看 GT 网格几何；两组之间 0.62–0.84 无物体。
开发池 18 → 规则 11 / 不规则 7；HO-Cap 13 → 规则 11（主要结论）/ 不规则 2（dish_brush、dog_toy_bone，单独报告）。
测试集划分发生在测试运行之前；开发池划分是事后的，只用于安排开发精力。详见 `docs/freeze/SCOPE-REGULAR-v1.md`，章程升 v2.2。
注意：白杯、黑/灰收纳架按判据属于不规则组（它们的现有结果保留，但不再优化）；鼠标、白板擦属于规则组，如实保留为失败。

## 2026-12-07 方向调整：深度 + 标定相机 + 准确模型；只模仿结果（用户决定，章程 v2.3）

数据集调研（来源：各数据集论文/官网/README；标“未核实”的没有一手来源）：
- HO-Cap：8 台固定 RealSense D455 有深度（640×480，内外参齐全）；HoloLens 只有彩色。64 个带纹理网格（BundleSDF 重建，不是扫描）。单手抓放录制 28 段。CC BY 4.0。
  单台相机单段录制 87–154 MB，可用 HTTP 范围请求单独取。GT 位姿是其流水线估计的（重投影约 3–5 px）。
- 非测试物体放宽尺寸规则（最短边 ≥25、次短边 <85 mm）后 11 个过尺寸、6 个有单手片段，其中 4 个与测试物体同一录制（3 段就是冻结的测试录制）→ 只有 2 个干净：G01_3、G21_2。
- H2O：4 台固定 + 1 台头戴 Azure Kinect，8 个扫描物体（书、咖啡、乳液、喷雾、牛奶、可可、薯片…），有 grab/place 标签；57.8% 帧为双手；物体尺寸、下载量未核实；需申请账号。
- HOI4D：头戴 RGB-D（相机在动），800 个扫描物体，有 pick-and-place 任务；位姿每 10 帧标注后传播。
- DexYCB / HO-3D / OakInk / ContactPose：没有“放回桌面”，不适用。Human2Sim2Robot 自己公开的示范是推盒子和盘子任务，不是抓放。
决定：测试 = HO-Cap 冻结 13 物体 + 固定 RealSense 机位；开发 = HOT3D 规则物体（仿真侧）+ 2 个干净 HO-Cap 物体（深度感知基础设施）。
风险：深度感知只在 2 个物体上调试；HO-Cap 网格是重建不是扫描；机位规则必须在不看测试图像的前提下定死。

## 2026-12-07 撤销当日的两次方向调整（用户要求）

章程 v2.2（只做规则物体）与 v2.3（固定深度相机 + 只模仿结果）撤销，章程回到 v2.1。
原因：`research_egocentric_residual_rl.md` 是导师给的项目要求书（用户确认），其定义为“第一人称人类视频作为唯一演示来源 + 名义动作上的残差修正，奖励贴近演示的物体轨迹”。
v2.3 改掉了这两条前提，而我提出建议前没有读要求书。这是流程错误：任何涉及课题前提的建议，必须先对照要求书。
未受影响：当日的实验结果（模块 C/F、cuRobo 上限测量）、数据集调研记录、实心度数值，均作为记录保留。未下载任何新数据，未改流程代码。

## 2026-12-08 按要求书补齐：WP1 验收测试；WP5 物体轨迹跟踪奖励（代码）

- 依据：要求书 WP1 验收、WP5 / Phase 5 奖励与验收。用户 2026-12-08 确认要求书为导师任务书，严格照此执行。
- WP1 验收（`scripts/req_wp1_acceptance.py`，`artifacts/req_wp1/v1/`；场景与实验相同：400 Hz、夹爪驱动 17/1/6、差分 IK λ=0.001、TCP = panda_hand +Z 0.165 m）：
  - 静态目标：48 个随机位姿（x 0.35–0.65，y ±0.20，z 0.10–0.40 m；倾斜 ±20°、偏航 ±69°），保持 3 s，取最后 1 s 平均误差。47/48 满足 < 2 mm 且 < 1°；中位数 0.058 mm / 0.009°。
    1 个不达标：目标 (0.494, 0.172, 0.343)、偏航 49.6°，误差 38.7 mm / 4.3°，原因未查（推测关节限位）。
  - 5 cm 方块（0.10 kg，摩擦 0.9/0.7）：16 个环境，夹取时 TCP 指令高度从 5 mm 扫到 50 mm。14/16 抬起 100 mm 并保持 5 s（保持期最低 97.5 mm，下滑 2.2–2.4 mm）；
    TCP 高度 47、50 mm 的两个没夹到（指垫高过方块）。可用高度范围 5–44 mm。图：`cube_1..5_*.png`，录像 `cube_env0.mp4`。
  - 话题频率 ≥ 50 Hz 为旧结果（50.003 Hz，`docs/wp1_b_ros2_validation.md`），本次未重测。
- WP5 代码：`rl/m2/residual_env.py` 新增奖励项 `track_obj = 0.1·exp(-‖p−p_ref‖²/0.03²)·exp(-angle/0.3)`（要求书公式；0.03 m 取自项目 30 mm 放置判据，0.3 rad 沿用旧 track 项，权重 0.1 为首次取值）。
  参考 = 演示物体轨迹（名义 TCP∘抓取变换的逆；经名义生成时的半径缩放与重定时），随真实初始位姿扰动按 B1-se2 相同的混合权重平移/转动。全程计入，仅用于奖励。
  评估新增搬运段跟踪误差统计（`summary.json: track`）。训练链 `scripts/req_wp5_chain.sh`（汤罐，仅作代码验证：圆柱对称，朝向项对它无意义）。
- 首个无扰动数（RGB 汤罐，64 回合，观测噪声保留）：B1-se2 底座 56/64，PPO-2 残差 seed0 63/64（要求书 > 90%）。单物体、事后。
- 会话记录核实：要求书于 2026-10-14 读过一次，之后未重读（AGENTS.md 已更正）。

## 2026-12-08 夜 WP4：按要求书写法的手→夹爪映射（`rl/m1/req_nominal.py`），三个主要物体，数据集真实模型

- 依据：要求书 WP4“我们的版本”与验收（接触时夹爪到表面 < 1 cm；无扰动至少抓起一次）。输入用 HOT3D 真值（物体模型 + 位姿、手位姿 + 手网格），要求书 WP3 允许先用真值。
- 做法：TCP = 拇指/食指指尖中点 → 按接触修正到两侧接触区域在表面上的中点；闭合轴 = 拇指→食指；接近轴 = 手掌法线（腕、食指根、小指根）；
  宽度 = 指尖距离 − 手指厚度补偿（补偿 = 演示里指尖距离 − 该处物体宽度，6–10 mm），闭合指令 = 物体宽度 − 10 mm（位置驱动产生夹持力，10 mm 为首次取值）；
  接触 = 手网格末节顶点距物体 < 5 mm，按手指分组，5 帧中值平滑，取接触开始/结束帧；输出 `reference.npz`（TCP、宽度、参考物体位姿、相位、逐帧逐指接触点、不可达标记）。
- 可行性过滤三层：(1) 静态：夹爪零件与物体/桌面间隙；不通过时按“先保接触位置”的顺序找最小修正（闭合轴对齐两接触面法线 ≤ 30° → 接近轴绕闭合轴转向竖直 → 才上移）；
  (2) 运动学：`rl/m1/req_kin.py` 从 URDF 做前向运动学 + 与仿真相同的阻尼最小二乘差分 IK，离线滚一遍；(3) 仿真回放实测（`rl.m2.eval --feas`）写回。
  运动学检查器与仿真一致：v2 牛奶盒搬运段顶限位比例 0.36（仿真 0.38），放置段 1.0（仿真 1.0）；烧烤酱瓶两者都为 0。
- 三个版本（开环回放、无扰动、16 回合；止损在第三版）：
  - v1（修正只会上移）：牛奶盒 0/16——抓取点被上移 25 mm 到盒顶斜面，物体在手里转动（保持漂移 125 mm），放置段 82% 步顶限位；烧烤酱瓶 16/16；橙汁盒 0/16（未形成双指接触）。
  - v2（先保接触位置：牛奶盒闭合轴对齐 19°、烧烤酱瓶 10°、橙汁盒接近轴转 10°，均不再上移）：牛奶盒抬起/保持 16/16，但放置段 100% 顶限位，放置误差 > 30 mm；烧烤酱瓶 11/16；橙汁盒 0/16。夹爪翻转 180° 的等价抓法不改善。
  - v3（再对“演示相对机器人的朝向”和“夹爪翻转”做运动学搜索，24 个朝向 × 2）：牛奶盒朝向 +60°，不可达步 541 → 23（离线）、仿真回放 0 步顶限位；
    除“撤离时手指不碰物体”外全部检查通过（0/16 完整成功；搬运段跟踪误差均值 8 mm、朝向 0.05 rad）。烧烤酱瓶朝向 0°，11/16（失败同为撤离碰物体）。
    橙汁盒朝向 −60° + 翻转，不可达 226 → 66（离线）、仿真搬运段 25% 顶限位；接近时把盒子碰倒，0/16。换另一段合格演示（18:1915）更差（140 步不可达），未采用。
- WP4 验收对照（v3）：接触时 TCP 相对计划抓取点误差——牛奶盒 2.9 mm、烧烤酱瓶 2.2 mm（< 1 cm，达到）；无扰动至少抓起一次——牛奶盒 16/16 抬起、烧烤酱瓶 16/16 抬起（达到）；橙汁盒两项都未达到。
- 与旧映射的差别（同物体同片段）：接近轴与“腕→指尖中点”旧规则相差 8°/11°/24°；旧映射强制闭合轴水平、接近轴吸附 15° 档并把抓取线移到质心高度，新映射不做这些。
- 限制：单段演示、无扰动、16 回合；“接触距离”用的是首次双指接触时 TCP 相对计划抓取点的误差，不是指垫到表面的直接测距；速度检查只在离线运动学里做（> 1 倍关节速度上限计为不可达），仿真里记录到的关节速度比上限被执行器限幅在 1.0，无信息量。
- 下一步：在 v3 名义上训练残差（PPO-2 配方 + 物体轨迹跟踪奖励），看残差能否修掉“撤离碰物体”（`scripts/req_wp5_chain3.sh`，已排队）。

## 2026-12-08 凌晨 WP4 续：v3 上训练残差的结果，以及放置/手掌间隙两处可行性修正（v4）

- v3 名义 + 残差（PPO-2 配方 + 物体轨迹跟踪奖励，训练种子 0，60 分钟）在牛奶盒上：完整成功 0/64（无扰动）与 0/256（随机扰动 4 个评估种子）。
  残差有作用但不够：随机扰动下抬起率 28–45% → 59–70%，搬运段跟踪误差 104–128 mm → 60–75 mm；无扰动抬起 80% → 91%。
  完整成功为 0 的原因单一：凡是抓起来的回合，“撤离时手指不碰物体”都不通过（残余力 0.13–0.26 N，物体只动 0.5 mm）。
  不带残差的 B1-se2（名义按估计的物体位置平移/转动，不学习）同样 0。
- 原因一（牛奶盒）：放置姿态直接取演示最后一帧，盒子倾斜约 5°，松开后靠一条棱回正，顶到还没撤走的指垫。
  修正：放置姿态取最近的“稳定静止朝向”（凸包上法线在竖直 15° 内、面积最大的支撑面调平）。开环回放 0/16 → 16/16，撤离残余力全部 0。
- 原因二（烧烤酱瓶）：新增的逐连杆接触记录显示，松开后碰瓶子的是夹爪基座（手掌），不是指垫；静态检查里手掌离瓶子只有 6 mm。
  修正：沿接近轴后退直到手掌离物体 ≥ 15 mm（最多 12 mm，指垫半长 19 mm，接触线仍在指垫上）；烧烤酱瓶后退 10 mm，牛奶盒/橙汁盒 0。开环回放 0/16（只加稳定放置时）→ 16/16。
- v4 = v3 + 上述两条。开环回放、无扰动、16 回合、使用了真实物体模型：牛奶盒 16/16（接触误差 2.9 mm，搬运跟踪 8 mm），烧烤酱瓶 16/16（3.3 mm，6 mm），
  两者全程无关节限位。橙汁盒仍 0/16（接近时碰倒），不再修，记为 WP4 未通过的物体。
- 说明：v3 时我写过“三版止损”。之后又做的两处不是继续调映射规则，而是各有一个实测原因的可行性修正，各用一次回放验证；到此停止改名义。
- 作废：`req3_track_bottle_bbq_seed0`（v3 上的烧烤酱瓶训练）中途停止，未产出结果。v3 烧烤酱瓶 B1-se2：无扰动 14/64，随机 8–12/64。
- 进行中：`scripts/req_wp5_chain4.sh`——v4 名义上牛奶盒、烧烤酱瓶的 B1-se2 与残差（带跟踪奖励）训练和评估。

## 2026-12-08 早 要求书配置（WP4 映射 v4 + WP5 跟踪奖励残差）首批结果，事后（post-hoc），使用了真实物体模型

- 设置：名义 `artifacts/req_wp4/nominal_req_v4`；B1-se2 = 名义按估计的物体 xy/yaw 偏移整体平移转动，不学习；残差 = PPO-2 配方 + `track_obj`，训练种子 0，6400 步 × 2048 环境（60 分钟）。
  评估每格 64 回合：无扰动种子 0；随机扰动（±5 cm、±30°、质量/摩擦/尺寸）种子 0–3。
- 牛奶盒：B1-se2 无扰动 45/64，随机 76/256（15,17,22,22）；残差 无扰动 58/64（90.6%），随机 168/256（39,40,47,42 = 65.6%）。
  搬运段位置跟踪误差（随机）104–131 mm → 45–68 mm。剩余失败 = 未抓起（抬起率 66–78%）。
- 烧烤酱瓶：B1-se2 无扰动 46/64，随机 159/256（39,37,43,40）；残差 无扰动 50/64（78%），随机 170/256（46,46,35,43 = 66.4%）。
  搬运段位置跟踪误差（随机）32–45 mm → 10–14 mm；抬起已不再失败，剩余失败全部是“撤离时手指不碰物体”（通过率 59–78%）。
- 对照要求书 WP5 验收（无扰动 > 90%，扰动 > 70%）：牛奶盒无扰动达到、扰动未达到（差 4.4 个百分点）；烧烤酱瓶两项都未达到。单训练种子，不能下结论。
- 图/视频：`artifacts/req_wp5/viz4_{carton_milk,bottle_bbq}/track_compare.png` 及同目录 mp4（16 回合、随机扰动种子 0）。
  图中松开后参考高度比物体高约 10 mm：环境里的参考物体轨迹由夹爪指令推出，名义在 10 mm 高处松手，参考没有包含最后这段下落；跟踪统计只取搬运段，不受影响。
- 排队：v4 上去掉跟踪奖励的对照（同种子）→ 训练种子 1、2 → 旧映射开/关对比 → 汤罐（`scripts/req_night_queue.sh`）。

## 2026-12-08 09:30 — WP5 ablation on the v4 mapping: tracking reward on vs off (seed 0, post-hoc, uses the true object model)

Same recipe, same training seed, only `track_obj` removed from `--reward_terms` (`req4_notrack_<case>_seed0`). 64 envs per cell; random = ±5 cm / ±30° plus mass/friction/size, 4 eval seeds.

| object | arm | unperturbed | random (4×64) | lift (random) | withdraw without finger contact (random) | carry tracking error (random) |
|---|---|---|---|---|---|---|
| milk carton | B1-se2 (no residual) | 45/64 | 76/256 (30 %) | 96/256 | 247/256 | 104–131 mm |
| milk carton | residual, no tracking reward | 60/64 | 133/256 (52 %) | 171/256 | 234/256 | 52–70 mm |
| milk carton | residual + tracking reward | 58/64 | 168/256 (66 %) | 189/256 | 246/256 | 45–68 mm |
| BBQ bottle | B1-se2 (no residual) | 46/64 | 159/256 (62 %) | 206/256 | 210/256 | 32–44 mm |
| BBQ bottle | residual, no tracking reward | 24/64 | 93/256 (36 %) | 252/256 | 100/256 | 11–15 mm |
| BBQ bottle | residual + tracking reward | 50/64 | 170/256 (66 %) | 249/256 | 179/256 | 10–14 mm |

- Tracking reward helps under perturbation on both objects (milk +14 pts, BBQ +30 pts), single training seed. Unperturbed milk: no difference (60 vs 58).
- BBQ: the residual fixes lifting with or without the tracking reward (206 → ~250/256), but increases finger contact during withdraw; without the tracking reward it is worse than no residual at all. The remaining BBQ failures are this one check in every arm. Even B1-se2 unperturbed fails it 17/64 while open-loop replay with the true pose passes 16/16 -> the contact comes from the noisy pose estimate / residual shifting the gripper at release, and the current `wd_clean` reward does not teach the residual to avoid it.
- WP5 acceptance still not met under perturbation (66 % < 70 %) on either object; BBQ unperturbed 78 % < 90 %.
- Next: seeds 1 and 2 (running); look at where in the withdraw the BBQ contact happens (per-link contact trace) before changing anything.

## 2026-12-08 11:40 — training seed 1 on the v4 mapping (with tracking reward): large seed variance, earlier ablation reading weakened

`req4_track_<case>_seed1`, same recipe as seed 0. Random = 4×64 episodes.

| object | training seed | unperturbed | random | lift (random) | withdraw without finger contact (random) |
|---|---|---|---|---|---|
| milk carton | 0 | 58/64 | 168/256 (66 %) | 189 | 246 |
| milk carton | 1 | 53/64 | 127/256 (50 %) | 158 | 244 |
| BBQ bottle | 0 | 50/64 | 170/256 (66 %) | 249 | 179 |
| BBQ bottle | 1 | 12/64 | 86/256 (34 %) | 255 | 94 |

- Seed-to-seed spread (16 pts milk, 33 pts BBQ) is as large as the tracking on/off difference measured at seed 0 (14 / 30 pts). The statement "tracking reward helps under perturbation" from the 09:30 entry is therefore NOT supported yet; it needs the off-arm at more seeds.
- BBQ seed 1 with tracking reward (34 %) is below no residual (62 %). Lift is solved in every residual run (≥249/256); the whole spread is the withdraw finger-contact check. This is the one failure mode to solve on this object.
- Milk: spread is in lifting under perturbation.

## 2026-12-08 11:55 — BBQ bottle withdraw contact: it is the gripper base, and it starts during transport

Diagnostic `artifacts/req_wp5/diag_bbq_wd/{b1,track,tracksd1}` (unperturbed, 16 envs, per-link contact force, mean over envs): success 12/16, 14/16, 4/16.
- The only gripper link besides the two pads that touches the bottle is `base_link` (the palm). It already touches during transport / lower_place (mean 0.1–0.8 N) and stays on the bottle through release, after_release and withdraw. Finger pads are clean after release.
- Seed-1 residual: base contact in withdraw 0.74 N (mean over 16 envs) vs 0.03–0.05 N for no residual and seed 0 -> this policy carries the bottle pressed against the base.
- Open-loop replay with the true pose has no base contact (16/16); with observation noise (5 mm position bias s.d., 3° yaw) the 15 mm static base clearance of the v4 nominal is partly used up.
- The existing penalty acts only in the withdraw phase, after the cause. Change (one reward term, opt-in `palm`): graded penalty on base_link–object contact in every phase, weight 0.3, same form as `wd_contact`; analogous to Isaac Lab's `undesired_contacts` term. Nominal unchanged.
- Runs queued after training seed 2: `req4_palm_bottle_bbq_seed{1,0}` (scripts/req_wp5_chain6.sh), evaluated like the others. Stop-loss: if this does not raise the withdraw check on both seeds, the alternative is the nominal clearance, not further reward variants.

## 2026-12-08 12:15 — third regular object: three candidates checked once each, none passes WP4 (uses the true object model)

Goal: replace the OJ carton by a regular-shaped HOT3D object whose demonstration is grasped from above. One build + at most one open-loop replay per candidate (v4 mapping, no changes).
- `bottle_mustard` (13): no single-hand demonstration (other hand touches the bottle in all 3 clips) -> no nominal.
- `bottle_ranch` (15, clip 2187): approach 76° from down, 27 unreachable steps in the best of 48 heading/flip candidates (0 fully reachable) -> same situation as the OJ carton, not replayed.
- `can_tomato_sauce` (12, clip 2965): approach 11° from down, 0 unreachable steps. Replay `artifacts/req_wp4/replay_v4/can_tomato_sauce_b0_none`: 0/16. Lifted and held in 16/16 (contact error 2.4 mm), but the human pinches the can at the top rim; with two pads across the rim the can swings in the grip (orientation error up to 50–58° in carry), is set down 43–46 mm off and is touched during withdraw (2–5.6 N).
- No further candidates or fixes tried (stop-loss on nominal changes). Main objects with WP4 passed remain milk carton and BBQ bottle.

## 2026-12-08 14:05 — three training seeds on the v4 mapping, residual with tracking reward (post-hoc, true object model)

| object | arm | unperturbed | random (4×64 per seed) |
|---|---|---|---|
| milk carton | B1-se2 (no residual) | 45/64 (70 %) | 76/256 (30 %) |
| milk carton | residual + tracking, seeds 0/1/2 | 58, 53, 56 /64 (mean 87 %) | 168, 127, 130 /256 (66, 50, 51 %; mean 55 %) |
| BBQ bottle | B1-se2 (no residual) | 46/64 (72 %) | 159/256 (62 %) |
| BBQ bottle | residual + tracking, seeds 0/1/2 | 50, 12, 30 /64 (mean 48 %) | 170, 86, 94 /256 (66, 34, 37 %; mean 46 %) |

- Milk carton: the residual improves on no residual in all three seeds (+20 to +36 pts random), but WP5 acceptance is not met (87 % < 90 %, 55 % < 70 %). Seed 0 was the best of three, not typical.
- BBQ bottle: the residual is on average WORSE than no residual (46 % vs 62 % random, 48 % vs 72 % unperturbed). Lift ≥246/256 in every seed; all loss is the withdraw contact check (gripper base on the bottle, see 11:55 entry). Palm-penalty runs started 14:02.

## 2026-12-08 16:10 — palm-contact penalty on the BBQ bottle: withdraw contact largely removed on both seeds (post-hoc, true object model)

One reward term added to the tracking recipe (`palm`, weight 0.3, all phases); nominal unchanged. `req4_palm_bottle_bbq_seed{0,1}`.

| BBQ bottle | unperturbed | random (4×64) | lift (random) | withdraw without contact (random) |
|---|---|---|---|---|
| B1-se2 (no residual) | 46/64 (72 %) | 159/256 (62 %) | 206 | 210 |
| residual + tracking, seed 0 / 1 | 50, 12 /64 | 170, 86 /256 (66, 34 %) | 249, 255 | 179, 94 |
| residual + tracking + palm, seed 0 / 1 | 50, 57 /64 (78, 89 %) | 199, 229 /256 (78, 89 %) | 255, 253 | 205, 244 |

- Same seeds, one variable: random success +12 pts (seed 0) and +56 pts (seed 1); the seed that pressed the bottle against the base no longer does.
- WP5 acceptance on the BBQ bottle: perturbed > 70 % met on both seeds; unperturbed > 90 % not met (78 %, 89 %). Remaining failures are still the withdraw contact check.
- Queued: third seed on BBQ; the same recipe on the milk carton (3 seeds) so both objects use one reward recipe.

## 2026-12-08 17:15 — palm-contact penalty on the BBQ bottle, three training seeds (post-hoc, true object model)

| BBQ bottle | unperturbed (64) | random (4×64) |
|---|---|---|
| B1-se2 (no residual) | 46 (72 %) | 159 (62 %) |
| residual + tracking, seeds 0/1/2 | 50, 12, 30 (mean 48 %) | 170, 86, 94 (mean 46 %) |
| residual + tracking + palm, seeds 0/1/2 | 50, 57, 57 (mean 85 %) | 199, 229, 218 (78, 89, 85 %; mean 84 %) |

- WP5 acceptance, BBQ bottle: perturbed > 70 % met in all three seeds (min 78 %); unperturbed > 90 % not met (78, 89, 89 %).
- Figure/videos: artifacts/req_wp5/viz4_bottle_bbq/palm_compare/ (seed 1). The palm policy carries the bottle ~5° more tilted than the reference (orientation error ~10° vs ~5° in hold): it trades some tracking for clearance from the base.
- Milk carton with the same recipe: 3 seeds running from 17:11.

## 2026-12-08 20:55 — milk carton with the palm recipe (3 seeds); failure pockets = start yaw > +19° (joint limits) and size < 0.94

`req4_palm_carton_milk_seed{0,1,2}` (v4 mapping; post-hoc, true object model).

| milk carton | unperturbed (64) | random (4×64) |
|---|---|---|
| B1-se2 (no residual) | 45 (70 %) | 76 (30 %) |
| residual + tracking, seeds 0/1/2 | 58, 53, 56 (87 %) | 66, 50, 51 % (mean 55 %) |
| residual + tracking + palm, seeds 0/1/2 | 60, 59, 57 (92 %) | 55, 64, 64 % (mean 61 %) |

- Unperturbed > 90 % met on average (94, 92, 89 %); perturbed 61 % < 70 %.
- Breakdown of the 768 perturbed palm-recipe episodes by perturbation quintile: start yaw > +19°: success 26 % (lift 29 %) vs 73–75 % in the three lower quintiles; size scale < 0.94: success 18 %; mass, friction, xy offset: no strong dependence (48–72 %).
- Cause of the yaw pocket (offline kinematics, rl/m1/req_kin.py, whole path turned about the object start): unreachable steps 24–57 of 1170 for yaw −30…+10°, but 1014 at +20° and 1032 at +30°. The v3/v4 heading search scored only the unperturbed pose and picked a heading with no margin on one side. BBQ bottle: ≤31 steps at any yaw, and no yaw pocket in its results.
- Protocol note: the "random" protocol scales the object by ±10 %, mass 0.5–2, friction 0.5–1.2. The requirement doc's WP5 acceptance names ±5 cm / ±30°, and its simulation section randomises scale ±5 %. Restricted post hoc to |size−1| ≤ 5 % (n=366): milk carton palm recipe 75 %, BBQ bottle 85 %; no residual 39 % / 76 %. Not used as the headline number; protocol unchanged, to be decided by the user.
- Change (WP4 feasibility filter, one cause): heading search now also counts unreachable steps at start yaw ±30° (`REQ_YAW_ROBUST=1`, output `nominal_req_v5`). Milk carton: heading +60° flipped, unreachable 24 / 29 / 44 steps at 0 / −30 / +30° (was 24 / 57 / 1032). BBQ bottle: heading −30°, 0 / 0 / 0. This is a further nominal change after I had said nominal changes were stopped; reason: new measured cause affecting a fifth of the perturbed episodes.
- 21:20: open-loop replay of the v5 nominals (`artifacts/req_wp4/replay_v5`): milk carton 16/16, BBQ bottle 16/16 (contact error 2.9 / 3.1 mm, carry tracking 8 / 6 mm). Queued on v5: B1-se2 baseline + palm recipe × 3 seeds, milk carton first, then BBQ bottle.

## 2026-12-08 23:50 — supervisor's staged priority; perturbed runs stopped; stage 1 started

Supervisor (relayed by the user): do not spread out. Stage 1 = one simple object, no random perturbation, residual reward terms, until the residual reliably overfits this one trajectory. Stage 2 = more objects. Stage 3 = random variables + noise on the GT input.
- Stopped: v5 perturbed queue (milk seed 1 training killed, BBQ v5 seeds and the tracking-off arm not run). Available v5 result: milk carton palm recipe seed 0, unperturbed 58/64, random 48, 58, 59, 52 % (mean 54 %) -> the yaw-robust heading did not improve on v4 (55–64 %) in this one seed.
- Stage 1 (`scripts/req_stage1.sh`, `artifacts/req_stage1/`): BBQ bottle, v5 nominal, `--perturb none --no_obs_noise` in training and evaluation (new train_ppo options), full reward (tracking + palm), seeds 0–2, 16-env eval with video, trajectories and contact trace; baseline = nominal alone in the same condition.

## 2026-12-09 01:55 — stage 1, BBQ bottle, first result: success yes, trajectory overfit NO

Condition: v5 nominal, fixed start pose, no perturbation, no observation noise, 16-env eval (post-hoc, true object model).
- Nominal alone: 16/16; carry-phase object position error mean 5.6 mm (max 22.6 mm, in transport), orientation 2.9°.
- Residual, full reward (track_obj weight 0.1 with 3 cm / 0.3 rad kernel, palm 0.3), seeds 0/1/2: 16/16 each, all ten checks 100 %, but carry position error 9.0 / 10.1 / 10.3 mm and orientation 4.6 / 4.5 / 3.5° -> WORSE than the nominal. My pass criterion (success and tracking not worse than nominal) is NOT met.
- Where: lift / hold / lower_place (hold 3.4 mm -> 6.1 / 9.4 / 12.1 mm); the transport peak (~21 mm, arm lags the fast demonstration) is unchanged. Figure and videos: `artifacts/req_stage1/viz_bottle_bbq_full/`.
- Cause read from the training curves (same on all seeds): residual magnitude grows monotonically through training (position 0.045 -> 0.13, rotation 0.045 -> 0.17 of the bound), tracking error grows 4.5 -> 8.6 mm, total return peaks mid-training (182) and then falls (176). The palm penalty is ~0 from the first update, so it is not the driver. Signed offsets differ per seed (y −1.2 / +2.4 / −3.9 mm) = undirected drift. Reading: around the nominal the reward is flat; track_obj changes by 0.008 per step between 5 and 9 mm while the contact term is 0.5 per step, so nothing holds the policy mean at the trajectory.
- Next, one change each, seed 0 (`TAG=sharp`: track_obj kernel 1 cm / 0.1 rad via new `--track_pos_scale/--track_rot_scale`; `TAG=w1`: track_obj weight 1.0, kernel unchanged). Stop-loss: 3 variants.
- 03:25: single-change variants, seed 0, same condition (nominal alone: position 5.6 mm, orientation 2.9°, max 22.6 mm). Sharper kernel only (1 cm / 0.1 rad): 16/16, 7.8 mm, 3.2°, max 23.7 mm -> small gain over 9.0 mm, still worse than nominal. Weight only (track_obj 0.1 -> 1.0): 16/16, 5.9 mm, 1.5°, max 15.4 mm -> orientation and transport peak (8.7 vs 11.0 mm) better than nominal, hold (5.7 vs 3.4 mm) and lower_place (4.6 vs 1.5 mm) still worse; return still rising at the end of training. Running the two side by side doubled the wall time (88 min each), no throughput gain.
- Next: weight 1.0 seeds 1, 2 (is it stable across seeds); third and last variant in this direction: weight 1.0 + sharper kernel, seed 0.
- 05:45: weight 1.0, seeds 0/1/2: 16/16 each; carry position 5.9 / 7.0 / 5.1 mm (nominal 5.6), orientation 1.5 / 1.2 / 1.3° (nominal 2.9°), max 15.4 / 16.5 / 14.1 mm (nominal 22.6). Hold still worse than nominal on all seeds (5.7 / 4.5 / 4.3 vs 3.4 mm).
- Weight 1.0 + sharper kernel (1 cm / 0.1 rad), seed 0: 16/16; 3.6 mm, 1.0°; lift 1.4, hold 1.1, transport 9.3, lower_place 1.9 mm (nominal 5.7 / 3.4 / 11.0 / 1.5) -> better than the nominal in lift, hold, transport; the transport peak stays (max 25.7 vs 22.6 mm). Selected recipe; tuning in this direction stops here (third variant).
- Queue (`scripts/req_stage1_queue.sh`): selected recipe, BBQ bottle seeds 1, 2, then milk carton seeds 0–2 unchanged.
- 07:15: STAGE 1 PASSED on the BBQ bottle. Selected recipe (track_obj weight 1.0, kernel 1 cm / 0.1 rad, other terms unchanged), seeds 0/1/2: 16/16 each, all ten checks 100 %; carry position error 3.6 / 4.9 / 3.7 mm (nominal alone 5.6), orientation 1.0 / 1.1 / 0.9° (2.9°), max 25.7 / 25.1 / 20.9 mm (22.6). Per phase (mm, seeds 0/1/2 vs nominal): lift 1.4 / 2.5 / 1.8 vs 5.7; hold 1.1 / 2.1 / 1.4 vs 3.4; transport 9.3 / 10.1 / 8.4 vs 11.0; lower_place 1.9 / 4.0 / 2.4 vs 1.5 (slightly worse). Mean residual use 5–21 % of the bounds. Figure and videos: `artifacts/req_stage1/viz_bottle_bbq_w1sharp/`. Post-hoc, true object model, 16 identical-start episodes per seed.
- 09:35: STAGE 1 PASSED on the milk carton with the unchanged recipe. Nominal alone: 16/16, carry position 7.9 mm, orientation 3.0°, max 53.8 mm. Residual seeds 0/1/2: 16/16 each, all ten checks 100 %; 4.3 / 4.3 / 4.5 mm, 2.4 / 2.4 / 2.2°, max 56.5 / 51.4 / 50.2 mm. Per phase (mm, vs nominal): lift 1.0 / 1.1 / 1.1 vs 5.6; hold 0.7 / 1.1 / 0.7 vs 3.2; transport 12.2 / 11.4 / 12.3 vs 16.5; lower_place 1.8 / 2.0 / 2.3 vs 4.2. Transport peak unchanged (arm lags the demonstration). Figure and videos: `artifacts/req_stage1/viz_carton_milk_w1sharp/`.
- Started stage 3 step 1 (`scripts/req_stage3_queue_xy.sh`): start position offset only (`rand:xy`, ≤ 5 cm), no observation noise, same recipe, both objects, 3 training seeds, 4 × 64 evaluation episodes, baseline = re-targeted nominal without learning. Output `artifacts/req_stage3/`.
- 12:26: stage 3 step 1 (position offset ≤ 5 cm only, true pose), BBQ bottle, 4 × 64 episodes per arm: re-targeted nominal 256/256, carry 5.9 mm / 3.3°; residual seeds 0/1/2 256/256 each, carry 3.5 / 4.2 / 3.9 mm, 0.9 / 1.1 / 1.0°. No drop -> step 2 (position + yaw ≤ 30°) queued for both objects behind the milk-carton step-1 run (`scripts/req_stage3_queue_yaw.sh`). Table tool: `scripts/req_stage3_table.py`.
- 15:18: stage 3 step 1, milk carton: re-targeted nominal 256/256, carry 7.8 mm / 3.2°; residual seeds 0/1/2: 256, 255, 255 of 256; carry 6.8 / 4.0 / 5.2 mm, 2.9 / 2.2 / 2.5°. No clear drop (two single failed episodes; seed 0 tracks less tightly than in stage 1). Step 2 (position + yaw) running.

## 2026-12-09 16:30 — user decisions: real perception next; multi-camera headset input allowed; zero-shot = per-demonstration training without object-specific setup

- After stage 1 passed on both objects with dataset ground truth, no further ground-truth perturbation steps are queued (the running position + yaw step finishes). Next: replace the inputs of the WP4 mapping one at a time with our own extraction (pose first, then mesh).
- Input restriction lifted: all headset streams may be used (HOT3D Aria RGB 214-1, monochrome 1201-1 / 1201-2, 640×480 fisheye, per-frame calibration present in the local clips). Replaces the 2026-09-16 RGB-only rule. Perception to follow Human2Sim2Robot (arXiv 2504.12609) / EgoEngine (arXiv 2606.12604): object pose trajectory from a depth-aware tracker; tracker choice open.
- Known monocular baseline (2026-12-01 / 12-07 entries): depth error ≈ 11 cm (RGBTrack 8–9 cm position), carry rotation 39–81°, milk carton mesh height 56 % of true.
- 17:00: user: no further monocular work (no new monocular baseline measurement; the logged numbers stand as the "before"). View-coverage diagnostic (`perception/mv/coverage_check.py`, ground truth used only to check visibility), demonstration clips of both objects, 300 frames each: baselines RGB–left monochrome 14 mm, RGB–right monochrome 126 mm, left–right 139 mm. Object centre inside the image: BBQ bottle RGB 100 %, right 100 %, left 42 %; milk carton RGB 77 %, right 100 %, left 19 %. -> usable pair = RGB + right monochrome (126 mm). Expected depth resolution at 0.6 m with 0.5 px matching error at the monochrome focal length (~240 px): about 6 mm (z² / (f·b) · 0.5 px), to be measured.
- 17:40: user: hands also from our own extraction (HaWoR) from now on; object model = dataset model ("known model" setting, as Human2Sim2Robot), own mesh reconstruction not on the main line (to be confirmed with the supervisor, the requirement doc lists it). Ground truth only for scoring each component.
- Stereo depth, first attempt (`perception/mv/stereo_depth.py`): rectified virtual pair RGB + right monochrome (baseline 126.4 mm, f = 400 px, 800 × 800) from the device calibration, OpenCV semi-global matching. Rectification is correct (rows align in the check image; per-frame signed error on the object is within a few mm in the good frames), but the matcher is not good enough: on 10 BBQ-bottle frames only 48 % of object pixels get a depth, per-frame median abs error 33 mm (median over frames), outliers of 15–35 cm in 2 frames, p90 265 mm. Object covers only ~1300–1900 px; monochrome image is 640 × 480 and partly saturated. Not usable as tracker input. Next: learned stereo matcher on the same rectified pair.
- ~17:30 (earlier entries of this afternoon carry guessed clock times): learned stereo matcher (FoundationStereo, arXiv 2501.09898, ViT-L weights 23-51-11; `perception/mv/stereo_learned.py`, left-right consistency 1 px) on the same 10 BBQ-bottle pairs, ground truth for scoring only: object pixels with valid depth 73 % (SGBM 48 %), per-frame median abs depth error 8.3 mm (SGBM 32.7 mm), signed per-frame median −0.2 mm. The two frames with errors of 33 cm / 83 cm are frames where the arm is in front of the bottle (the scoring mask ignores occlusion; measured depth is the arm), not matcher errors; in the 8 unoccluded frames the per-frame median abs error is 6–16 mm and the p90 (47–129 mm) comes from mask-boundary pixels. Install: `tools/foundationstereo_install.md`.
- ~18:20: stereo depth on all 300 frames per object (FoundationStereo): during the carry the object is in both views in 100 % of frames; per-frame median abs depth error on the object, median over carry frames: BBQ bottle 13.6 mm, milk carton 9.3 mm (hand-occluded pixels included in the scoring mask).
- Registration mask without ground truth: Grounding DINO tiny + SAM (`perception/detect_mask.py`, prompts "a sauce bottle." / "a milk carton.") on one rectified frame per object; both masks on the right object (`artifacts/mv/reg_masks.jpg`).
- FoundationPose (arXiv 2312.08344; estimator and weights inside tools/RGBTrack) with the stereo depth and the dataset object model (`perception/mv/track_fp.py`, scoring `perception/mv/score_track.py`, ground truth for scoring only):
  - Milk carton: carry (frames 16–113) centre error median 5.1 mm (p90 6.6), ADD 5.2 mm, rotation 1.1° (p90 2.2), ADD < 2 cm in 100 % of frames -> requirement-doc WP3 line (ADD < 2 cm) met on this demonstration. After the carry the carton leaves the rectified view and the track is lost (not needed).
  - BBQ bottle: registered at frame 180; frames 180–228 ADD 7–15 mm, rotation 1–9°; lost at frames 234–240, i.e. when the hand closes on the bottle and the carry starts (ADD ≈ 21 cm afterwards). Backwards lost at frame 174 where the arm passes in front. FAILED on the carry. Next: per-frame object masks (SAM2 propagation) so that hand pixels are excluded, and re-registration when the track is lost.
- ~19:30: BBQ bottle track loss at the grasp, three variants (`perception/mv/track_fp.py`; SAM2 masks propagated from the registration mask, `artifacts/mv/<case>/sam2`), ground truth for scoring only:
  1. `--masks` (depth outside the dilated object mask dropped; global re-registration when the pose disagrees with the mask): carry centre error 6.6 mm (p90 12.2), ADD-S 4.0 mm (100 % < 2 cm), but rotation 160° -> re-registration picks the pose turned ~180° about the bottle's long axis.
  2. `--recover local` (keep the last rotation, re-centre on the masked stereo points, refine): carry centre 6.7 mm (p90 11.6), ADD-S 4.1 mm, long-axis direction error median 4.7° (p90 10.2°); roll about the long axis drifts from 5° to 175° over frames 238–250 while the hand covers the label. ADD 42 mm. Milk carton unchanged: carry ADD 4.8 mm, rotation 1.2°.
  3. `--roll_lock 0.6` (carry the roll over in heavily occluded frames): REJECTED — milk carton carry rotation 1.2° -> 47.8° (the carton really turns about its axis; the occlusion test fires in 178 frames), BBQ run produced NaN. Option left in the code, default off.
  State: milk carton meets ADD < 2 cm on the whole carry. BBQ bottle: position and axis direction meet it, roll about its own axis (cross-section 47 × 64 mm, 180°-ambiguous shape, label hidden by the hand) does not. Stop-loss on tracker-only variants (3). Next: take the unobservable roll from the hand motion while the object is held (literature: hand pose as complementary cue under occlusion, ComPose arXiv 2605.23523; our 2026-12-07 measurement: hand rotation error on this bottle 8°).
- Stage 3 step 2 (position ≤ 5 cm + yaw ≤ 30°, true pose, dataset model), BBQ bottle, 4 × 64 episodes: see `scripts/req_stage3_table.py xyyaw`.
xyyaw          bottle_bbq   nominal  256/256 = 100.0 %  per-seed [100, 100, 100, 100]  carry pos  5.8 mm rot  3.3 deg  checks<97%: {}
xyyaw          bottle_bbq   res0     256/256 = 100.0 %  per-seed [100, 100, 100, 100]  carry pos  4.0 mm rot  1.3 deg  checks<97%: {}
xyyaw          bottle_bbq   res1     255/256 =  99.6 %  per-seed [98, 100, 100, 100]  carry pos  3.7 mm rot  1.4 deg  checks<97%: {}
xyyaw          bottle_bbq   res2     256/256 = 100.0 %  per-seed [100, 100, 100, 100]  carry pos  3.5 mm rot  1.3 deg  checks<97%: {}
- 2026-12-09 ~21:00: user asked why GT-input runs still occupy the GPU -> stopped `req_stage3_queue_yaw.sh` (PIDs killed explicitly) during milk carton seed 2. Milk carton, position <= 5 cm + yaw <= 30 deg, true pose, dataset model, post-hoc, 4 x 64 episodes: nominal 198/256 (77.3 %, carry 47.3 mm / 26.0 deg), residual seed 0 215/256 (84.0 %, 31.1 mm / 17.5 deg), seed 1 214/256 (83.6 %, 32.4 mm / 18.4 deg); seed 2 not run. Failures are lift failures (lift check 0.78/0.86/0.84). No further GT-input runs.
- 2026-12-09 evening, hands in the multi-view frame (`perception/mv/hands_mv.py`, HaWoR on the rectified left view, no GT in inference): active hand chosen correctly on both demos only after the vote was restricted to the demonstration window (v1/v2 over all frames picked the wrong hand on the BBQ bottle; the 300-frame recording contains earlier manipulations by the other hand). The demonstration window is taken from the selected clip segment (meta.json, +-30 frames) = pipeline input, disclosed. Scored against the dataset hand annotation (`score_hands.py`, scoring only): carry-phase median error thumb tip / index tip / wrist = 30.6 / 43.2 / 27.3 mm (BBQ), 22.1 / 25.7 / 25.2 mm (milk); thumb-index opening under-estimated by 8-10 mm. FAILED: stereo depth fix by translating the hand along the ray (z-buffered projected vertices) did not reduce the error (BBQ carry wrist 27.3 -> 42.7 mm, milk 25.2 -> 28.0 mm) -> not adopted, raw HaWoR output is used. Landmark definitions (MANO vertex vs UmeTrack landmark) differ by a few mm; not corrected.
- Roll about the long axis from the hand (`perception/mv/roll_from_hand.py`, tag `track_fp_mlh`): axis + position from the tracker, roll from the rigid hand rotation while held, trust test 30 deg. BBQ bottle carry: rotation 149.4 -> 9.8 deg (p90 20.1), ADD 42.0 -> 9.3 mm, ADD < 2 cm 37 -> 95 %, centre 6.8 mm unchanged; after release rotation 173.8 -> 22.2 deg, ADD 43.9 -> 12.4 mm. Milk carton: disagreement max 13.2 deg < 30 deg -> tracker kept, unchanged (ADD 4.8 mm, 1.2 deg). First version rotated about the model origin and moved the centre (6.7 -> 17.2 mm); fixed by rotating about the model centre. Threshold 30 deg set once, not tuned. Figure `artifacts/mv/bottle_bbq/track_fp_mlh/explain_roll.png`. Uses the dataset object model; post-hoc.
- 2026-12-09 night, chain with own perception (user: align with Human2Sim2Robot, residual only, no from-scratch arm, only necessary controls; chain end-to-end first). `rl/m1/req_nominal.py` with `REQ_PERCEPTION=track_fp_mlh`: same WP4 mapping, inputs = own object track + own HaWoR hand; held interval = object-motion interval; contacts = tips snapped to the object surface. Open-loop replay (16 episodes, no perturbation, dataset object model, post-hoc):
  - v1 (raw HaWoR hand): BBQ 0/16 (grasp point 2.6 cm too high, on the cap); milk 0/16 (9 of 10 checks pass; finger touches at withdraw, grasp 1.5 cm too high on the gable).
  - FAILED hand depth fix no. 2: ICP of the MANO mesh onto SAM-masked stereo points (paper's method, `perception/mv/hands_icp.py`): carry tips error unchanged or worse (BBQ thumb 30.6 -> 41.0 mm, milk 22.1 -> 22.1 mm); SAM box mask covers only 9-77 % of the hand. Not adopted.
  - v2: contact prior (hand scaled about the camera centre so that thumb + index tips touch the tracked object while held; median scale 1.095 BBQ, 1.040 milk; consistent with HaWoR hand ~10 % smaller than the annotation): BBQ 16/16; milk 0/16 (index contact 2 mm from an edge -> diagonal normal -> no antipodal alignment -> filter raised the grasp 35 mm onto the gable, object dropped).
  - v3: antipodal test over {ni - nt, -nt, ni} in the alignment step (own-perception path only; GT path unchanged): BBQ 16/16 (place error 11 mm, carry tracking 16.9 mm / 8.9 deg vs own reference), milk 16/16 (9.5 mm, 7.9 mm / 4.1 deg). `artifacts/req_wp4/nominal_own_v3`, `replay_own_v3`.
- 2026-12-09 23:34, level 4 of the chain: residual trained on the own-perception nominals (`scripts/req_own_queue.sh`, selected stage-1 recipe, 1 seed per object, no perturbation, 16 episodes, dataset object model, post-hoc; tracking error is against our OWN extracted object trajectory, not ground truth; `artifacts/req_own/`):
  - BBQ bottle: nominal 16/16, carry 16.9 mm / 8.9 deg, place 11.5 mm -> residual 16/16, carry 3.7 mm / 2.3 deg, place 2.1 mm.
  - Milk carton: nominal 16/16, carry 8.1 mm / 4.1 deg, place 9.0 mm -> residual 16/16, carry 4.6 mm / 2.3 deg, place 2.4 mm.
  - Same recipe with true-pose input (stage 1): BBQ nominal 5.6 mm / 2.9 deg -> residual 3.6-4.9 mm / 1.0-1.1 deg; milk nominal 7.9 mm / 3.0 deg -> residual 4.3-4.5 mm / 2.2-2.4 deg.
  - Not measured: simulated object path against the true demonstration path (own and true-input nominals use different scene placements, so the two reference trajectories are not in one frame). Perception error of the reference itself was scored separately (carry ADD 9.3 mm BBQ, 4.8 mm milk). One seed only.
- 2026-12-10 01:15, user: nominal already 16/16 leaves the residual nothing to show in success rate -> residual trained on the UNCORRECTED own-perception nominal (`nominal_own_v1`: raw HaWoR hand, no contact prior, no antipodal alignment; `REQ_HAND_CONTACT=0 REQ_ANTIPODAL=0` reproduces it bit-exactly), same recipe, seed 0, no perturbation, 16 episodes, dataset object model, post-hoc (`artifacts/req_ownraw/`). Milk carton: nominal 0/16 (finger touches the carton at withdraw in 16/16; carry 12.3 mm / 7.6 deg, place 12.5 mm) -> residual 13/16 = 81 % (3 episodes still touch at withdraw, 4-8 N; carry 6.7 mm / 3.0 deg, place 7.1 mm). Queued training on the corrected nominals with randomisation was cancelled by the user before it started (no training on corrected nominals).
- 2026-12-10 ~01:40, third object through the frozen chain (orange juice carton, HOT3D object 18, clips 2230-2232, 450 frames, picked from a shelf and placed on the table; per-demonstration inputs: clip, registration frame 150, prompt "an orange juice carton."; `scripts/mv_case.sh`). Object track with unchanged settings (`track_fp_ml`, dataset model, scored post-hoc): carry ADD 3.7 mm (100 % < 2 cm), centre 3.3 mm, rotation 1.4 deg; roll from the hand not triggered (disagreement 9-20 deg < 30). Hand: right, chosen correctly (80 vs 26 votes).
  - FAILED at the first run, rule changed after seeing this object (disclosed; the carton is therefore not an untouched test of the whole chain): the held interval ("longest run of object motion", gaps <= 4 frames) was cut to frames 206-256 because the person holds the carton still in the air for 10 frames (true carry 163-258). Tried and rejected as criteria for "still held": hand box touching the object mask (also true after set-down), fingertip-to-surface distance (hand rests on the BBQ bottle 17 frames after set-down). Adopted: two motion runs are one carry unless the object stays within 2 cm for the next 0.5 s. Held intervals: OJ 171-256; BBQ 231-266 and milk 22-111 unchanged (poses bit-identical).
- 2026-12-10 02:15, residual on the uncorrected own-perception nominal, BBQ bottle (`artifacts/req_ownraw/`, seed 0, 16 episodes, post-hoc): nominal 0/16 -> residual 0/16 (lift 0 in both; the gripper closes on the cap). FAILED. The grasp point is 2.6 cm too high and the residual position bound is +-2 cm (`RES_POS_M`), so the body is out of reach by construction. One-variable test queued: bound +-4 cm (`scripts/req_ownraw_bound.sh`, `artifacts/req_ownraw4`).
- Orange juice carton, corrected nominal (contact prior + antipodal alignment, unchanged): open-loop replay 16/16 (`artifacts/req_wp4/replay_own_v3/carton_oj_b0_none`).
- 2026-12-10 04:34, residual on the uncorrected own-perception nominal, orange juice carton (`artifacts/req_ownraw/carton_oj_*`, seed 0, 16 episodes, no perturbation, post-hoc, dataset object model): nominal 16/16 already (carry 28.3 mm / 11.5 deg, place 5.6 mm) -> residual 16/16 (23.5 mm / 12.1 deg, place 2.4 mm). No success-rate headroom on this object without perturbation; carry tracking barely improves (not investigated yet).
- 2026-12-10 03:50, milk carton, uncorrected nominal + position (+-5 cm) / yaw (+-30 deg) randomisation, 4 x 64 episodes (`artifacts/req_ownraw_stage3/`): nominal 50/256 = 20 % -> residual (seed 0, 6400 steps) 33/256 = 13 %. FAILED (residual lower than nominal). Breakdown: lift failures 66 -> 44 (residual helps the grasp), withdraw-finger-contact failures 131 -> 177 (worse; median contact force about 1.3 N). Queued: one variant with 2x training steps (`scripts/req_ownraw_night2.sh`), and the same randomisation on the orange juice carton.
- 2026-12-10 05:28, BBQ bottle bound test (`artifacts/req_ownraw4/`, residual position bound +-4 cm instead of +-2 cm, everything else unchanged, seed 0, 16 episodes): nominal 0/16 -> residual 0/16, lift 0. FAILED. Widening the bound alone does not let the residual find the grasp; the explanation "bound 2 cm < offset 2.6 cm" is therefore not sufficient (a necessary condition at most). Not pursued further (stop-loss); BBQ on the uncorrected nominal is reported as a failure case.
- 2026-12-10 06:50, milk carton, uncorrected nominal, no perturbation, three training seeds (`artifacts/req_ownraw/carton_milk_ownraw_seed{0,1,2}`, 16 episodes each, post-hoc): nominal 0/16 -> residual 13/16, 15/16, 12/16 = 40/48 = 83 %. All 8 remaining failures are finger contact at withdraw. Carry tracking 12.3 mm / 7.6 deg -> 6.7 / 8.2 / 6.5 mm.
- 2026-12-10 09:43, uncorrected nominal + position (+-5 cm) / yaw (+-30 deg) randomisation, 4 x 64 episodes (`artifacts/req_ownraw_stage3/`, post-hoc, seed 0):
  - milk carton, residual trained 12800 steps (2x): nominal 50/256 = 20 % -> residual 168/256 = 66 % (the 6400-step run gave 13 %). Withdraw-contact failures 131 -> 46, lift failures 66 -> 37.
  - orange juice carton, residual trained 6400 steps: nominal 205/256 = 80 % -> residual 77/256 = 30 %. FAILED: the residual removes part of the lift failures (51 -> 29) but adds finger contact at withdraw (2 -> 150). Queued with 12800 steps (`scripts/req_ownraw_day3.sh`), plus milk seeds 1, 2 at 12800 steps.
- 2026-12-10 ~11:30, experiment protocol frozen by the user (`docs/freeze/PROTOCOL-2026-12-10.md`): 4 objects (milk carton, BBQ bottle, whiteboard eraser; OJ carton as a duplicate shape), uncorrected nominal vs + residual, main metric = success under position/yaw randomisation (256 episodes, 3 seeds, 12800 steps). HO-Cap not run (single RGB egocentric camera, no depth calibration for the HoloLens in the released files; incompatible with the stereo chain). No GT hand record in clip selection from now on.
- Whiteboard eraser (object 29): demonstration chosen from GT object motion only -> clip 1926, run 1925-1927, motion 179-300, 0.92 m. Registration frame: 149 (motion start - 1 s) FAILED, the eraser is outside the image (detector masked a ceiling strip); frame 165 chosen by looking (detector score 0.45, mask on the eraser). The contact sheet shows both hands on the eraser around frame 195 (possible hand-over); by the protocol the clip is kept. Chain started (`artifacts/mv/whiteboard_eraser/chain.log`).
- 2026-12-10 afternoon, protocol amendment 1 (user): symmetry exclusion dropped -> soup can, parmesan can, puzzle toy added (clips 10:2014, 11:1972, 30:1859 from GT object motion only). Preparation started (`scripts/mv_prep.sh`).
- 2026-12-10 11:26, whiteboard eraser chain: tracker crashed with CUDA out of memory (GPU shared with learned stereo of the next object and a training run) - infrastructure fault of the queueing, not a perception result. Chain restarted from the SAM2 step after the preparation queue (`scripts/mv_cases_serial.sh`). SAM2 report before the crash: 167 of 450 frames with an empty mask.
- 2026-12-10 12:10, registration inputs of the three added objects (frames chosen by looking, prompts): soup can frame 152 "a soup can." (score 0.76); parmesan can frame 159 "a parmesan cheese can." (0.53; a second box 0.43 on the neighbouring bottle, both objects are picked up at the same time by two hands); puzzle toy frame 62 "a rubik's cube." (0.76). Chains queued one after another (`scripts/mv_cases_serial2.sh`).
- 2026-12-10 12:45, whiteboard eraser, FAILED at the nominal step (recorded as a failure case; no rule change, stop-loss as agreed with the user): object track in the carry is good (FoundationPose + mask + local recovery: ADD 6.3 mm, rotation 2.0 deg, 100 % < 2 cm; 51 recovered frames), but (a) the roll-from-hand rule fired (disagreement 132 deg > 30 deg) and made the rotation WORSE, 2.0 -> 117.8 deg (ADD 38.5 mm): the eraser is handed from the right to the left hand in the demonstration, so "the hand turns with the object" does not hold; (b) the nominal builder finds no feasible grasp ("width inf") in both the uncorrected and the corrected version. Active hand voted Right (94 vs 25). First case in which the roll rule hurts.
- 2026-12-10 12:33, orange juice carton, uncorrected nominal + position/yaw randomisation, residual trained 12800 steps (seed 0): 2/256 = 1 % (nominal 205/256 = 80 %; 6400 steps gave 30 %). FAILED, worse with longer training. Lift failures 51 -> 23 (grasp improves) but finger contact at withdraw in 232/256 episodes (check threshold 0.05 N). The longer budget that helped the milk carton (20 % -> 66 %) does not transfer. Seeds 1, 2 queued as the protocol requires; no recipe change.
- 2026-12-10 15:47, milk carton, uncorrected nominal + position/yaw randomisation, residual 12800 steps, three training seeds (256 episodes each): 168/256 = 66 %, 230/256 = 90 %, 216/256 = 84 %; pooled 614/768 = 80 % (nominal replay 50/256 = 20 %). Main-metric result for the milk carton is complete. Failures of seeds 1, 2 are mostly failed lifts (20, 21) and holds; withdraw contact is no longer the main cause.
- 2026-12-10 15:58, soup can, FAILED at the nominal step (failure case, no rule change): object track good in the carry (ADD 5.1 mm, rotation 2.0 deg, 97 % < 2 cm; 15 recovered frames); roll-from-hand rule fired (max disagreement 56 deg) and made rotation worse, 2.0 -> 22.1 deg (second case after the eraser). Uncorrected nominal: "no feasible grasp pose ... width inf" = the closing line through the estimated thumb/index midpoint does not cross the object (object diameter 66 mm), so there is no nominal to replay or to train a residual on. Corrected nominal (reference only) builds (width 59 mm) but replays 0/16 (no lift). Same builder error as the eraser: on the small objects the raw hand estimate misses the object entirely.
- 2026-12-10 19:52, orange juice carton, uncorrected nominal + position/yaw randomisation, residual 12800 steps, three training seeds (256 episodes each): 2/256 = 1 %, 210/256 = 82 %, 221/256 = 86 %; pooled 433/768 = 56 % (nominal replay 205/256 = 80 %). No gain over the nominal: two seeds are at the nominal's level, one seed (0) collapses through finger contact at withdraw (232/256). Reported as it is; training-seed variance is large.
- 2026-12-10 ~17:00, parmesan can: object track in the carry ADD 6.0 mm, rotation 2.1 deg, 100 % < 2 cm (29 recovered frames); roll rule did not fire (disagreement 11 deg). Both nominals build (uncorrected and corrected, width 58 mm); corrected nominal replay 16/16 (reference only). My forecast that it would fail like the soup can was wrong. Residual on the uncorrected nominal running.
- 2026-12-10 21:47, no perturbation, 16 episodes, uncorrected nominal -> + residual (6400 steps, seed 0): parmesan can 16/16 -> 16/16 (track ADD 6.0 mm); puzzle toy 12/16 -> 16/16 (4 hold failures removed). Puzzle toy track: centre 4.0 mm, ADD-S 3.0 mm, but rotation 179.5 deg / ADD 56.8 mm = the cube's symmetric pose (tracker cannot tell the faces apart from geometry; colours differ); roll rule fired (37 deg median) -> 154 deg. Corrected nominal of the puzzle toy (reference only) replays 0/16, i.e. worse than the uncorrected one (12/16). Randomisation runs queued for parmesan can, puzzle toy, BBQ bottle (`scripts/req_ownraw_day5.sh`).
- 2026-12-11 03:20, parmesan can, uncorrected nominal + position/yaw randomisation, 12800 steps, three seeds (256 episodes each): nominal replay 256/256 = 100 %; residual 256, 254, 256 (766/768 = 99.7 %). Randomisation verified applied (per-episode dx/dy/yaw logged). Nominal is saturated on this object; the residual keeps it (no harm), no room for a gain.
- 2026-12-11 07:30, puzzle toy. No perturbation (16 episodes, 6400 steps), residual seeds 0/1/2: 16/16, 0/16, 16/16 (nominal 12/16); seed 1 fails every episode at the lift (object not lifted; no withdraw contact). Randomisation (256 episodes, 12800 steps): nominal 231/256 = 90 %; residual seed 0: 35/256 = 14 % (191 withdraw-contact failures, 33 lift failures). 184 of the 256 fail ONLY that check (object lifted and placed within 30 mm; finger force at withdraw median 1.7 N, threshold 0.05 N). Same collapse mode as OJ seed 0. Seeds 1, 2 running.
- 2026-12-11 09:05, checkpoint probe on the two collapsed randomisation runs (validation seed 100, 64 episodes, test seeds untouched; `scripts/val_ckpt_probe.sh`). OJ seed 0: nominal 56/64; checkpoints 2560/5120/7680/10240/12800 = 56, 3, 22, 5, 1 /64. Puzzle toy seed 0: nominal 59/64; checkpoints = 20, 0, 9, 17, 7 /64 (intermediate ones fail at the lift, the last at withdraw contact). No checkpoint beats the nominal; selection by validation would only fall back to "no residual". NEGATIVE: early stopping does not rescue these runs; stopped as agreed (stop-loss), protocol unchanged.
- 2026-12-11 09:40, post-hoc breakdown of the randomisation runs (same data, no new runs): success with all ten checks vs success ignoring only "no finger contact at withdraw" (threshold 0.05 N). Milk: nominal 50 vs 174 /256; residual seeds 168/199, 230/230, 216/234. OJ: nominal 205/205; residual 2/227, 210/228, 221/222. Parmesan: 256/256 everywhere (seed 1: 254/256). Puzzle toy: nominal 231/231; residual seed 0 35/219, seed 1 237/237. Reading: the milk carton's NOMINAL fails mainly through that check (131/256; 16/16 without perturbation) and the residual removes it in two seeds - this is most of the milk gain; the same check is what collapses OJ seed 0 and puzzle seed 0. The object is rarely moved by these touches (object-still check fails in 0-13 episodes). Lift failures: milk 66 -> 37/20/21, OJ 51 -> 23/23/28, puzzle 10 -> 33/19. Puzzle toy seed 1 (strict): 237/256 = 93 % vs nominal 90 %. Main metric unchanged; breakdown is a secondary, post-hoc analysis.
- 2026-12-11 10:40, puzzle toy, uncorrected nominal + position/yaw randomisation, 12800 steps, three seeds (256 episodes each): nominal 231/256 = 90 %; residual 35, 237, 14 /256 (14 %, 93 %, 5 %; pooled 286/768 = 37 %). Seeds 0 and 2 collapse through finger contact at withdraw (191, 228 episodes); ignoring only that check: 219, 237, 242 /256. FAILED on the main metric (below nominal). BBQ bottle running next.
- 2026-12-11 (user decision, changes the protocol of 2026-12-10): task = object from A to B. Episode ends before the scripted withdraw (`TASK_AB=1` in `rl/m2/residual_env.py`, default off); success = 7 checks (lift, hold, release_drop, released_near_table, gripper_reopened, placed_within_30mm, carry_two_finger_95); withdraw reward terms removed; the requirement doc's progress terms "approach" (`reach`) and "arrive" (`place`) enabled; ONE training seed per object. Reason given by the user: the withdraw is a script added on 2026-10-10, not part of the human demonstration. Decided after seeing the ten-check results (disclosed). Earlier ten-check numbers stay as the earlier definition. Next: augmentation experiments (A/B point variation incl. goal, per-axis size, same-category transfer, primitives). Smoke test: `scripts/ab_smoke.sh` (milk carton, randomisation, 6400 steps).
- 2026-12-11, ERROR FOUND (mine): all fifteen 12800-step randomisation trainings (milk, OJ, parmesan, puzzle toy, BBQ; `req_ownraw_night2/day3/day4/day5.sh`) and the puzzle toy no-perturbation seeds 1, 2 were started without `--track_w 1.0 --track_pos_scale 0.01 --track_rot_scale 0.1`, i.e. with the default tracking term (weight 0.1, kernel 3 cm / 0.3 rad) instead of the selected recipe; the OJ 6400-step randomisation run too. Consequences: (a) the residual numbers of those runs are from a different recipe than stated; nominal numbers are unaffected; (b) "milk 13 % (6400 steps) -> 66 % (12800 steps)" changed two things at once (steps and tracking weight), so "longer training helped" is not established; (c) the correction earlier today that a success bonus of 20 exists stands. All runs are superseded by the A-to-B retraining with the selected recipe.
- 2026-12-11 17:54, A-to-B smoke test (milk carton, start randomisation, 7 checks, 6400 steps, seed 0, 64 episodes, same episodes for both): nominal 41/64 = 64 % -> residual 48/64 = 75 %. Hold failures 23 -> 16, placement 21 -> 16; lift failures unchanged (17 -> 16). Runs end to end, no collapse; gain is modest at this length. Main run queued (`scripts/ab_main.sh`: five objects, one seed, 12800 steps, 256 episodes).
- 2026-12-11 18:40, BBQ bottle, uncorrected nominal + position/yaw randomisation, earlier ten-check definition, 12800 steps, three seeds (256 episodes each): nominal 0/256 (never lifted); residual 165, 124, 248 /256 = 64 %, 48 %, 97 % (pooled 537/768 = 70 %). Largest gain so far. NOTE: these runs used the weak tracking term (weight 0.1, 3 cm / 0.3 rad; see the error entry above); with the selected recipe (weight 1.0) and 6400 steps the BBQ bottle was 0/16 without perturbation. Steps and tracking weight differ, so the cause is not separated.
- 2026-12-11 19:10, plumbing check of the augmentation switches (milk carton, nominal only, 16 episodes, A-to-B task, start randomisation in all rows; `scripts/ab_aug_smoke.sh`, ran beside the queue): fixed replay without re-targeting 2/16; fixed replay + goal offset <= 5 cm 0/16; re-targeted nominal + goal offset 12/16 (place error 10-13 mm to the SHIFTED goal in the 12 lifted episodes -> goal blend works); re-targeted nominal + per-axis size 0.9-1.1: 3/16. Size variation is where the nominal breaks (headroom for the residual); A/B variation alone is handled by the re-targeting.
- 2026-12-11 20:04, A-to-B main run, milk carton (start randomisation, 7 checks, 12800 steps, selected tracking recipe, seed 0, 256 episodes): nominal 174/256 = 68 % -> residual 235/256 = 92 %; lift failures 66 -> 21; carry tracking error (object vs demonstration) 57.0 -> 27.9 mm. Augmentation run queued behind it (`scripts/ab_aug.sh`).
- 2026-12-12 04:10, A-to-B main run complete (start randomisation +-5 cm / +-30 deg, 7 checks, selected tracking recipe weight 1.0, one seed, 12800 steps, 256 episodes; nominal -> residual; carry tracking error position / rotation):
  milk carton 174 -> 235 (68 % -> 92 %), 57.0 mm / 32.6 deg -> 27.9 mm / 12.5 deg; orange juice carton 205 -> 235 (80 % -> 92 %), 56.6 / 33.4 -> 35.6 / 20.2; parmesan can 256 -> 256, 11.8 / 10.4 -> 2.2 / 0.9; puzzle toy 231 -> 2 (90 % -> 1 %, 252 lift failures: FAILED, residual destroys the grasp); BBQ bottle 0 -> 0 (never lifted: FAILED).
  Three of five improve or hold; two fail. The BBQ bottle reached 48-97 % yesterday with the weak tracking term (ten-check runs), so a side comparison with the weak term on BBQ bottle and puzzle toy is started (`scripts/ab_weak.sh`); the recipe of record is unchanged until the user decides.
- 2026-12-12 11:50, side comparison, weak tracking term (weight 0.1, kernel 3 cm / 0.3 rad), otherwise identical to the A-to-B main run (seed 0, 256 episodes): BBQ bottle 0 -> 214/256 = 84 % (selected recipe: 0 %); puzzle toy 231 -> 256/256 = 100 % (selected recipe: 1 %). The strong tracking term is what breaks these two objects. Weak-term runs for milk carton, OJ carton, parmesan can started (`scripts/ab_weak2.sh`) to complete the five-object comparison.
- 2026-12-12 07:50, augmentation run, milk carton (trained with start +-5 cm / +-30 deg, goal offset <= 5 cm, per-axis size 0.9-1.1; selected recipe; seed 0). In range, unseen draws: fixed replay 2/64 = 3 %; re-targeted nominal 45/256 = 18 %; + residual 172/256 = 67 % (carry tracking 111 -> 33 mm). Wider range (goal <= 8 cm, size 0.85-1.15): nominal 10/128 = 8 %; residual 47/128 = 37 %.
- 2026-12-12 21:55, weak tracking term, A-to-B main condition (seed 0, 256 episodes), residual: milk carton 235/256 = 92 % (selected recipe 235); OJ carton 232/256 = 91 % (selected 235); BBQ bottle 214 = 84 % (selected 0); puzzle toy 256 = 100 % (selected 2). Carry tracking with the weak term: milk 27.4 mm / 17.7 deg (selected 27.9 / 12.5), OJ 34.9 / 19.1 (35.6 / 20.2). Parmesan can running.
- 2026-12-12 21:55, augmentation run (selected recipe; start + goal <= 5 cm + per-axis size 0.9-1.1; in range 256 episodes, wider range 128): BBQ bottle nominal 3/256 -> residual 12/256 (5 %; lifted in 255 episodes but not placed within 30 mm in 240), wider 0 -> 8/128; puzzle toy nominal 87/256 = 34 % -> 162/256 = 63 %, wider 32 -> 51 /128 (25 % -> 40 %); fixed replay 3/64, 0/64. OJ carton nominal 81/256 = 32 %, residual evaluating.
- 2026-12-12 22:46, weak tracking term, parmesan can: 256/256 (selected recipe 256/256); carry tracking 10.2 mm / 4.9 deg (selected 2.2 mm / 0.9 deg; nominal 11.8 / 10.4). Five-object comparison complete, residual success weak vs selected: milk 92 / 92, OJ 91 / 92, parmesan 100 / 100, BBQ 84 / 0, puzzle 100 / 1 (%). The selected (strong) term tracks better only on the parmesan can.
- 2026-12-12 22:46, augmentation run (selected recipe), OJ carton: fixed replay 0/64; nominal 81/256 = 32 % -> residual 208/256 = 81 % (carry tracking 128.7 -> 40.8 mm); wider range 26/128 = 20 % -> 85/128 = 66 %.
- 2026-12-12 23:00, user decision: one consistent recipe for all objects -> the weak tracking term (weight 0.1, kernel 3 cm / 0.3 rad) is the recipe of record; the strong term is reported as an ablation. Augmentation run with the weak term queued (`scripts/ab_augw.sh`), nominal rows reused from artifacts/ab_aug.
- 2026-12-13 10:50, augmentation experiment complete, both recipes (start +-5 cm / +-30 deg, goal <= 5 cm, per-axis size 0.9-1.1; one seed; in range 256 episodes / wider range 128 with goal <= 8 cm, size 0.85-1.15). Success fixed replay / nominal / residual strong / residual weak, then wider nominal / strong / weak:
  milk 3 / 18 / 67 / 66 %, 8 / 37 / 51 %; OJ 0 / 32 / 81 / 80 %, 20 / 66 / 61 %; parmesan 8 / 98 / 98 / 99 %, 97 / 95 / 100 %; BBQ 5 / 1 / 5 / 39 %, 0 / 6 / 34 %; puzzle toy 0 / 34 / 63 / 93 %, 25 / 40 / 63 %.
  Weak >= strong on every object in range (within 1 point on milk, OJ, parmesan; +34 on BBQ, +30 on puzzle). Carry tracking: strong is tighter on the parmesan can (2.8 vs 12.7 mm) and milk (33.0 vs 43.7 mm), equal elsewhere. BBQ with the weak term: lifted in 254/256 but placed within 30 mm in only half.
- 2026-12-13 11:50, same-category transfer, evaluation only (residual of X from the weak-term augmentation run on Y's own nominal, Y's in-range augmentation condition, 128 episodes; success transfer / Y nominal / Y's own residual): carton_milk->carton_oj 31/37/109; carton_oj->carton_milk 19/18/82; can_parmesan->bottle_bbq 1/3/43; bottle_bbq->can_parmesan 82/126/127; puzzle_toy->carton_milk 16/18/82; carton_milk->puzzle_toy 2/44/119.
- 2026-12-13 12:20, BBQ bottle placement offset, diagnosis from the saved trajectories (weak-term main run, seed 0 evaluation, lifted episodes; no rule changed): object-vs-reference xy error is 0 mm until the gripper closes, 22.5 mm at the end of 'close' (rotation 12.6 deg), 39 mm after lift, 30 mm at the end of lowering, 25 mm at rest. The final offset is the same vector in every episode (+3.7, +24.4 mm; std 2-3 mm). So the bottle is shoved about 2 cm while the gripper closes and the offset is carried to the goal; nothing happens at release. Consistent with the 2.6 cm grasp offset of the uncorrected hand estimate measured on 2026-12-10; the residual (bound 2 cm) removes only part of it. Mechanism (one pad arriving first) is inferred from these numbers, not seen in a video. Also noted: the reference's final height is 12 mm above the table (object rests at 0), a height error of the own-perception place pose.

- 2026-12-13 ~15:15, primitive-shape test (`scripts/ab_prim.sh`, `artifacts/ab_prim`). Simulated object replaced by a box (milk, OJ, puzzle toy) or cylinder (parmesan, BBQ) with the same bounding box; own-perception nominal and the weak-tracking augmentation residual used unchanged, no retraining; in-range augmentation condition (start ±5 cm/±30°, goal ≤5 cm, size 0.9–1.1), seeds 0,1 × 64 = 128 episodes. Nominal / residual on primitive (same seeds on the true model): parmesan 128/128 (126/127); puzzle toy 38/115 (44/119); milk 17/71 (18/82); OJ 2/1 (37/109); BBQ 3/6 (3/43).
  - Holds on parmesan, puzzle toy, milk (−9 points).
  - OJ box: 127/128 fail only the lift-height check (hold_min_bottom median 24 mm vs 51 mm on the true model, threshold 40 mm); the object is carried and placed (place error median 4.7 mm, carry tracking 30 mm, same as true model). Hypothesis, not verified on video: carton is carried tilted and the box corner hangs lower than the true carton.
  - BBQ cylinder: 109/128 not lifted with the residual. Cylinder diameter ≈ 54 mm vs flat bottle cross-section 44 × 64 mm, so the grasp width changes; the substitution does not fit this object.
  - Post-hoc, one training seed, true-model bounding boxes used to build the primitives.
- 2026-12-16, paper check: the puzzle toy's simulated goal lies only 3 cm from its start. Cause: `req_nominal.py` scales the demonstrated object path uniformly into a 15 cm workspace radius (`WORK_R`); the cube is carried on a long detour and put down 21 cm from the pick-up point (own perception), so the scale factor is about 0.15. The other four demonstrations are nearly straight (58-80 cm), scaled to 30 cm. The workspace scaling was not stated in the report before; now stated in Method and Setup. Also corrected against the sources: X-Sim uses a Franka arm (not a multi-finger hand); Human2Sim2Robot records with a table-mounted ZED stereo camera and reports +55 % over object-aware replay without saying whether this is percentage points.
