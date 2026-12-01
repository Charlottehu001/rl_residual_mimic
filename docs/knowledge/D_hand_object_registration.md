# 模块 D 讲义：手物配准（把“人怎么抓”放进物体坐标系）

> 服务：章程 `docs/PROJECT_CHARTER.md` §1 主线中的“①+② 配合”；直接影响 **RQ-U**（未见物体成功率，纯 RGB 臂）和 **RQ-P**（感知误差的影响：GT 名义 vs RGB 名义）。
> 模块划分见 `docs/module_optimization_plan.md`：模块 D = 手线 + 手物配准，优先级第 1（扩展 10 物体里 6/8 卡在这里）。
> 写于 2026-11-13。本文是**文献 + 代码阅读**，没有跑 GPU。§2.3 的表是我用 CPU 读取已有输出算的**纯 RGB 内部一致性数字**（不读 GT），是新数字，需要在 GT 评估里复核。
> 二级测试集 HO-Cap（`docs/freeze/LEVEL2-HOCAP-v1.md`）**任何时候都不用于本模块的开发与评估**。HOT3D 的 18 个开发池物体可以用 GT，但只用于评估。
> 标记约定：**[已核实]** = 我在原始来源（arXiv 页面 / GitHub API / 论文 PDF）上看过；**[未核实]** = 来自二手摘要或我的推断，答辩前需要再看原文。

---

## 0. 一页结论

- **出了什么错。** 手的深度和物体的深度由两套**互不相干**的机制决定：手的深度来自 HaWoR（它“知道”人手大概多大）；物体的深度来自“网格轮廓对齐掩码”，而在单目相机下**轮廓只决定“尺寸 / 距离”的比值**。所以物体网格估小 x%，物体就被放近约 x%（paper_log 实验 5 已发现）。链路里**没有任何一项要求“指尖必须贴在物体表面上”**，于是指尖和网格之间可以差 10–30 cm。
- **证据。** 在 GT 搬运窗口内（GT 只用来选窗口），鼠标的指尖比物体前表面远 259 mm，但横向（图像平面方向）只差 15 mm；白板擦 173 mm / 12 mm，橙汁盒 188 mm / 14 mm。也就是说**几乎全部误差都在相机视线方向（深度）上**。另有 5 个物体横向就差 24–56 cm，那是识别 / 跟踪 / 手的身份错了（模块 A/C），不是配准能救的。
- **推荐（详见 §4）。**
  1. **R1 接触约束的“沿视线缩放”一维校正**（受 HOMan 的手物吸引项、EasyHOI/ContactOpt 的接触项启发）：把整个物体（网格 + 轨迹）绕相机中心统一缩放 λ 倍——**这不改变任何一帧的轮廓**——选 λ 让抓握帧里的指尖贴到表面。CPU、1–2 天、无新模型，同时修正了物体尺寸（鼠标估小 44% 的问题）。
  2. **R2 度量深度投票**（MoGe-2，项目里已有）：作为 R1 的第三个变体 / 交叉校验。
  3. **R3 Open-CHOIR**（2026 年最新、开源 MIT、专门预测“手沿视线的深度修正” + 接触联合优化）：效果上限最高，但依赖重、约 30 分钟/视频、默认用 HaMeR 手模型（章程 §3 不换手模型），只在 R1 止损后考虑。
- **评估。** 只在 HOT3D 开发池 18 物体上：主指标 = “人手闭合线可规划的物体数”和“GT 抓握帧的指尖-表面距离”；三次同方向变体（V1/V2/V3）无显著收益就止损。

---

## 1. 先把名词讲清楚（第一次出现时都在这里）

| 名词 | 直白解释 | 在本项目里 |
|---|---|---|
| **MANO** | 一个参数化的人手三维模型（Romero 等，SIGGRAPH Asia 2017 [19]）。输入 48 个姿态参数 θ（各关节转角）+ 10 个形状参数 β（手的胖瘦长短），输出一只 778 个顶点、1538 个三角面的手网格。它是几乎所有手部重建方法的“通用语言”。 | HaWoR 输出 MANO 网格；拇指尖 = 顶点 745，食指尖 = 顶点 317（`perception/hand_track_window.py`）。 |
| **相机坐标系 / 视线（ray）** | 以相机光心为原点，z 轴指向前方。图像上一个像素对应一条从光心射出的直线，叫视线。 | 手和物体都先在相机坐标系里算，再乘相机运动变成世界坐标。 |
| **针孔投影** | 三维点 X=(x,y,z) 落到像素 u = f·x/z + c_x, v = f·y/z + c_y（f 焦距，c 主点）。 | 鱼眼图先去畸变成针孔图（`undistort_report.json`）。 |
| **尺度-深度歧义** | 由针孔公式，把物体放大 λ 倍、同时推远 λ 倍，投影完全不变：π(λX) = π(X)。单张图**原理上**分不出“大而远”还是“小而近”。 | 本模块的根本问题。 |
| **掩码 / 轮廓（silhouette）/ IoU** | 掩码 = 图上哪些像素属于物体；轮廓 = 网格渲染出来的投影区域；IoU = 交集面积 / 并集面积，1 表示完全重合。 | 跟踪器 v2d 每帧调物体平移让轮廓 IoU 最大。 |
| **PnP** | Perspective-n-Point：已知一批三维点（在物体上）和它们在图上的二维位置，解出相机到物体的旋转 + 平移。 | 跟踪器每帧光流 → PnP（`perception/track_object_6d.py`）。单目小物体上 PnP 对深度很不敏感。 |
| **ICP** | Iterative Closest Point：两团点云反复“找最近点 → 求最佳刚体变换”，把一团对齐到另一团。 | `forehoi_register.py` 用 ICP 把 ForeHOI 网格朝向对齐到 SAM 3D 网格。 |
| **SDF（有符号距离场）** | 一个函数 d(x)：点 x 到表面的距离，在物体外为正、内为负、表面上为 0。 | 用来判断“指尖在表面外多远 / 插进物体多深”。`rgb_plan_grasp` 里的 `signed_distance` 就是它。 |
| **接触图（contact map）** | 给手（或物体）每个顶点一个 0–1 的值，表示这里是否与对方接触。 | ContactOpt、Open-CHOIR 用它约束手物。 |
| **穿透损失（penetration loss）** | 惩罚手的顶点进入物体内部：Σ max(0, −d(v))，d 是 SDF。 | 防止“为了贴紧把手指插进物体”。 |
| **接触损失（contact loss）** | 惩罚“应该接触的手顶点离表面太远”：Σ max(0, d(v)) 或 Σ min_j‖v − o_j‖。 | 本模块的核心约束——我们现在缺的就是它。 |
| **Chamfer 距离** | 两团点云 A、B：A 中每点到 B 最近点的平均距离 + 反过来的平均距离。越小越像。 | 评价网格形状（paper_log：ForeHOI 罐头 Chamfer 20.7→11.3）。 |
| **可微渲染** | 渲染器对位姿/形状参数可求导，于是可以用梯度下降让渲染的轮廓贴近掩码。 | RHO、HOMan、EasyHOI 的物体对齐都用它。我们的跟踪器用 Nelder-Mead（不求导的单纯形搜索）做同一件事。 |
| **度量深度模型（metric depth）** | 从单张图直接预测“每个像素离相机多少米”的网络，如 MoGe-2、Depth Pro、UniDepth。 | 项目的相机运动模块已用 MoGe-2。 |
| **SfM（运动恢复结构）** | 从多张图的特征点匹配同时解出相机位姿和稀疏三维点。只能恢复到一个未知的整体尺度。 | HOLD、MagicHOI 用它初始化物体位姿；我们的物体太小、被手遮挡，SfM 很难工作。 |
| **隐式表面 / 神经场** | 用一个 MLP 表示 SDF 或占据概率，形状由网络权重“存着”。需要对每段视频单独训练几小时。 | HOLD、MagicHOI 是这一类。 |
| **扩散先验** | 训练好的扩散/流匹配生成模型，能说“这种手物摆法像不像真的”，并给出往“更像”方向的梯度。 | G-HOP、Open-CHOIR、EgoGrasp 用它。 |
| **闭合线 / 夹持线** | 我们的规则：人手拇指尖与食指尖的连线方向 = 夹爪两指闭合方向。 | 必须穿过物体网格，且穿过长度在 20–80 mm 之间才可规划。 |

---

## 2. Part 1：从代码和日志诊断——到底哪里错了

### 2.1 现在的链路怎么从“人手”算出“夹爪抓取”

按数据流顺序，每一步都对应一个文件：

1. **手（线①）** `perception/hand_track_window.py`
   - 输入：去畸变针孔帧 + 真实焦距 f 和主点 c。
   - WiLoR 检测手框；“操作手” = 输入帧里离物体掩码最近的手框，之后每帧取同侧得分最高的框。
   - HaWoR 视频手模块（每段连续有框的帧）→ 每帧 MANO 网格**在相机坐标系、米制**。手的深度 z 由 HaWoR 自己预测的平移 `pred_trans` 给出——本质上靠“网络学到的人手典型尺寸 + 已知焦距”。
   - 保存拇指尖（顶点 745）、食指尖（顶点 317）、腕关节（MANO joint 0）。
2. **物体尺度（手尺 v2）** `perception/hand_ruler.py`
   - 只在**输入帧**一帧上做：k = median( HaWoR 手顶点深度 / 该像素上 SAM 3D 点云深度 )。物体尺寸 × k。
   - 这是全链路**唯一**一处把手和物体的深度绑在一起的地方，而且只绑了一帧、绑的是“手所在像素的场景深度”，不是“指尖贴在物体上”。
3. **物体网格放置** `perception/forehoi_register.py`
   - ForeHOI 网格的朝向：ICP 对齐到 SAM 3D 网格。
   - 尺寸和 x/y 位置：在**固定的质心深度**（手尺缩放后的 SAM 3D 深度）上，搜索 (log 尺寸, dx, dy) 让轮廓 IoU 最大。
4. **物体逐帧 6D 跟踪 v2d** `perception/track_object_6d.py`
   - 起始帧 `fit_translation`：`t = t0 * sqrt(轮廓面积 / 掩码面积)`——**直接按轮廓面积重设深度**，再做 Nelder-Mead。
   - 之后每帧：光流 + PnP，然后 `refine_translation` 只调平移让轮廓贴 SAM2 掩码的凸包。
   - 结论：**每一帧的物体深度都由“网格尺寸 + 轮廓”决定**，手尺只在开头间接起作用。
5. **相机自身运动** `perception/camera_motion.py`：MoGe-2 + SIFT + PnP，把每帧相机位姿放进同一世界；米制尺度对齐到“跟踪网格在参考帧的可见表面深度”。手和物体都用同一个 T_world_cam(t) 变换，**这一步不改变手物相对位置**。
6. **人手抓取 → 夹爪闭合线** `rl/m3/rgb_nominal.py` 的 `rgb_plan_grasp`：
   - 在 RGB 搬运窗口的每一帧，把指尖变换到**物体坐标系**，算两个指尖到网格的距离（`signed_distance` 的绝对值，取两者较大）。
   - “握持帧” = 两个指尖都离网格 < 30 mm（`TIP_NEAR_RGB`）；不足 5 帧时，退而取最大指尖距离最小的 10 帧。
   - 对握持帧的拇指、食指、腕取中位数 → 指尖中点 **c**、闭合方向 u0 = 拇指→食指、接近方向 app = 腕→c 去掉 u0 分量。
   - 绕接近方向 app、**以 c 为中心**旋转 u0：0°, ±15°, …, 90°；每个角度沿直线 c + t·u 射线求穿过网格的长度（`G.surface_span`）。长度在 [20, 80] mm 内就采用。
   - 全部角度都不行 → `ValueError('no closing axis fits')`。
7. **可行性搜索** `build()`：在世界坐标里，对 7 个倾角 × 若干抬高，检查闭合线穿过网格长度和夹爪-物体/桌面碰撞（`G.GripperClearance`）。全部失败 → `ValueError('no feasible tilt/raise')`。

**关键观察：旋转只能绕 c 转。** 所有候选闭合线都经过指尖中点 c。如果 c 离网格的距离超过网格自身半宽（鼠标网格只有 84×28×24 mm），那么**无论怎么转都穿不过去**。所以 “no closing axis fits” 本质上是“**指尖中点不在物体上**”，即手物相对**平移**错了，而不是方向错了。

### 2.2 机理：为什么物体深度会和手深度对不上

把第 3–4 步写成公式。设物体真实尺寸 S、真实深度 Z；我们的网格尺寸是 Ŝ = s·S（s = 尺寸比，<1 表示估小）。
轮廓对齐只约束“投影大小” ≈ f·S/Z，于是跟踪器给出的深度

$$\hat Z \approx Z \cdot \frac{\hat S}{S} = s \cdot Z .$$

手的深度 Ẑ_hand 由 HaWoR 独立给出（实验 3：HaWoR 腕深度比 GT 近 2–9%）。所以沿视线方向的手物相对误差

$$\Delta z \;=\; \hat Z_{\text{hand}} - \hat Z_{\text{obj}} \;\approx\; (1-s)\,Z \;+\; (\text{HaWoR 深度误差}) .$$

- 鼠标：ForeHOI 网格 84×28×24 mm，真实 110×70×42 mm，三向几何平均比 s ≈ 38.4/68.6 ≈ 0.56。指尖深度约 0.69 m → 预测 Δz ≈ 0.44 × 0.69 ≈ 0.30 m，实测指尖与物体前表面差 0.26 m（§2.3）。量级吻合。
- 罐头：s ≈ 0.96（实验 3），Δz ≈ −5 mm，于是能规划、能成功。
- 这也解释了 paper_log 里“跟踪轮廓 IoU 区分不了 SAM 3D 与 ForeHOI”的现象：**IoU 对 λ 缩放完全不敏感**（π(λX)=π(X)），它不可能告诉你尺寸对不对。

**其它可疑因素的排查：**

| 假设 | 代码 / 数据证据 | 判断 |
|---|---|---|
| 时间不对齐 | 手和物体用同一套帧号（跟踪帧 + `run_offset` = 手帧号；鼠标：跟踪起点 30 + 偏移 199 = 229 = GT move_start）。物体位姿做了 7 帧中值 + 9 帧均值的**对称**平滑，手没有平滑；HaWoR 本身是 16 帧窗口的视频模型。对称平滑不引入滞后，只在快速抬起时把物体位置“抹平”几厘米。 | 不是主因（量级是厘米，不是 20 cm）。**[未用 GT 验证]**，§2.4 给了一个便宜的检查：±3 帧平移看距离最小点是否在 0。 |
| 横向（图像平面）错位 | 失败物体中鼠标/白板擦/橙汁盒横向只差 12–15 mm。 | 不是主因（对这一类物体）。 |
| 物体尺寸 / 深度 | 见上式与 §2.3。 | **主因（第一类失败）**。 |
| 识别错 / 跟踪漂 / 手的身份错 | 番茄酱罐识别成架子上的牛奶盒（paper_log M4）；另外 4 个扩展物体横向差 24–56 cm。 | **第二类失败**，属于模块 A/C，配准救不了。 |
| HaWoR 手深度本身 | 实验 3：偏近 2–9%；HaWoR 训练含 HOT3D（数据交集已披露）。 | 次要；但在 HO-Cap 等新数据上可能更大，**[未核实]**。 |

### 2.3 新数字：纯 RGB 内部一致性检查（CPU，读已有输出，不读 GT）

**做法。** 对每个已跑完感知链的物体（`artifacts/m3_rgb/<case>/`），取 GT 选片给出的搬运窗口 [move_start, move_end]（GT 只用来选窗口，章程 §6c 允许），在同时有手和物体位姿的帧上，在**相机坐标系**里计算：
- 指尖-网格距离：两个指尖到（跟踪后的）网格顶点最近距离，取较大者；
- z_tip：两指尖深度均值；z_front：物体网格最近表面的深度（最小 z）；Δz = z_tip − z_front（正 = 物体被放得太近）；
- 横向误差：把指尖中点沿视线缩放到物体中位深度后，与物体质心在 x/y 上的距离。
脚本：`scripts/diag_hand_object_depth.py`（用法：`python scripts/diag_hand_object_depth.py <case 目录名>...`，读 `artifacts/m3_rgb/<case>` 下已有输出）。

| 物体（ForeHOI 线） | 帧数 | 指尖-网格距离中位 | Δz = 指尖 − 物体前表面 | 横向误差 | 现状 |
|---|---|---|---|---|---|
| 汤罐 10（开发） | 171 | 64 mm | −5 mm | 26 mm | 可规划，成功 |
| 牛奶盒 17（开发） | 98 | 30 mm | 24 mm | 38 mm | 可规划（夹爪余量问题另计） |
| BBQ 瓶 14（开发） | 41 | 57 mm | 201 mm | 10 mm | 可规划（规则取了最近的 10 帧，最好一帧 5 mm） |
| ranch 瓶 15 | 175 | 72 mm | −25 mm | 38 mm | 可规划，64% |
| 灰色支架 | 57 | 22 mm | 51 mm | 38 mm | 只靠 U v1.1 占位 |
| 木勺 | 351 | 57 mm | 67 mm | 17 mm | 可规划（0%：夹爪极限） |
| 花瓶 | 39 | 51 mm | 103 mm | 16 mm | 可规划 |
| **鼠标 31** | 69 | **222 mm** | **259 mm** | 15 mm | no closing axis fits |
| **白板擦 29** | 124 | 87 mm | **173 mm** | 12 mm | no feasible tilt/raise |
| **橙汁盒 18** | 96 | 56 mm | **188 mm** | 14 mm | 相机 v1.2 后可规划，0%（夹爪极限） |
| **白杯** | 51 | 328 mm | **−283 mm**（物体太远） | 24 mm | no closing axis fits |
| 番茄酱罐 12 | 34 | 477 mm | −245 mm | **346 mm** | 识别错（牛奶盒） |
| 恐龙玩具 | 82 | 255 mm | −29 mm | **244 mm** | no closing axis fits |
| 黑色支架 | 57 | 360 mm | −180 mm | **560 mm** | no closing axis fits |
| 土豆压泥器 | 32 | 222 mm | −81 mm | **267 mm** | no closing axis fits |
| 拼图玩具 | 28 | 372 mm | −223 mm | **357 mm** | no closing axis fits |

（SAM 3D 线的鼠标：网格 76×48×23 mm，Δz 148 mm、距离 112 mm——网格大一些，深度错得也少一些，正符合 Δz ≈ (1−s)Z。）

**怎么读这张表：**
- **第一类“纯深度错”**（横向 ≤ 40 mm，|Δz| ≥ 100 mm）：鼠标、白板擦、橙汁盒、白杯、花瓶，以及 BBQ。正负号都有（白杯是物体太远），说明这不是 HaWoR 的固定偏差，而是物体侧“尺寸 ↔ 深度”耦合的误差，每个物体不一样。
- **第二类“横向就错”**（横向 240–560 mm）：番茄酱罐、恐龙、黑色支架、压泥器、拼图。这已经不是“贴不贴”的问题，而是“手和物体根本不在一块”：识别了别的物体、跟踪漂走，或选了另一只手。**[未核实]** 具体是哪一种，需要 GT 隔离评估（§2.4 的 M-D5）。注意黑色支架、拼图在 U v1.1 占位抓取下仍有 85%/88%，说明物体轨迹本身可用，嫌疑更大的是**手的身份/手侧**。
- 成功的物体也并不“贴”：BBQ 的中位 Δz 有 20 cm，只因规则会退而取“最近的 10 帧”才过关。说明当前可规划与否有相当的偶然性。
- **局限**：这是全部同时有手和物体的帧，包含手还没真正握紧的帧；“前表面 = 最小 z”是粗略量；没有 GT，因此分不清误差在手还是在物体。

### 2.4 应该在 HOT3D 开发池上测什么（GT 只用于评估）

目的：把“手物配准误差”变成**可单独测的模块指标**，并把误差拆到“手那边”和“物体那边”。

**握持帧的定义（GT，仅评估用）**：GT 搬运窗口内，GT 拇指尖和食指尖都离 GT 物体表面 < 15 mm 的帧（与 `rl/m1/gt_nominal.py` 的 `TIP_NEAR` 相同）。GT 手来自 HOT3D 的 UmeTrack 标注（`gt_nominal.load_run`，地标 0 = 拇指尖、1 = 食指尖），GT 物体位姿来自 `gt_cam_from_obj`。
注意：UmeTrack 指尖地标与 MANO 顶点 745/317 的定义不完全相同，可能差几毫米 **[未核实]**；评估时先在开发物体上量一下两者的固定偏差并报告。

| 编号 | 指标 | 公式 / 做法 | 它回答什么 |
|---|---|---|---|
| **M-D1（主指标）** | 预测指尖-表面距离 | d_pred = 中位_t max_k \|SDF_RGB网格(p̂_k(t) 在 RGB 物体系)\|，t ∈ GT 握持帧 | “闭合线能不能落在物体上”。GT 下这个值 ≤ 15 mm。 |
| M-D2 | 视线方向相对深度误差 | Δz_rel = (ẑ_tip − ẑ_obj) − (z_tip^GT − z_obj^GT)（相机系，物体用质心） | 是否是深度问题 |
| M-D3 | 误差分解 | e_hand = ẑ_tip − z_tip^GT；e_obj = ẑ_obj − z_obj^GT；以及尺寸比 s = Ŝ/S（三向几何平均） | 该修手还是修物体；检验 e_obj ≈ (s−1)Z |
| M-D4 | 抓取点误差（物体系） | 把 RGB 闭合线中点 c 与方向 u 用 RGB→CAD 相对变换（`rgb_nominal.build` 里已有的 T_rc）映射到 CAD 系，与 GT 指尖中点/方向比：位置误差（mm，并除以物体对角线）、方向夹角（°） | 抓的“位置/方向”是不是人抓的那个 |
| M-D5 | 身份检查 | 预测操作手侧 vs GT 操作手侧；预测物体掩码与 GT 投影掩码 IoU（输入帧） | 第二类失败到底是手错还是物体错 |
| M-D6 | 时间对齐检查 | 把手序列相对物体平移 δ ∈ {−3…+3} 帧，看 M-D1 是否在 δ=0 最小 | 排除时间错位 |
| **M-D7（模块出口指标）** | 可规划率 | 18 物体中人手规则（不开 U 占位）能生成名义的物体数 | `module_optimization_plan.md` §2 的“D 名义可规划率” |

已有工具可复用：`scripts/eval_m3_camera.py`（相机 GT 评估的写法）、`scripts/eval_track_6d.py`（物体 GT 位姿读取）、`rl/m1/gt_nominal.py`（GT 手）。新评估脚本建议命名 `scripts/eval_registration_d.py`，**默认关闭 GT，加显式开关**，与 AGENTS.md 的 GT 隔离要求一致。

---

## 3. Part 2：方法调研

按“离我们的问题有多近”分四组：(A) 简单几何基线；(B) 手物联合优化（拿现成手 + 物体，用接触/穿透去修）；(C) 以手为条件的物体重建（直接在手的坐标系里预测物体）；(D) 2025–2026 的整段视频 4D 方法。每个方法都写：链接、会议年份、解决什么、输入→输出、机制与公式、适不适合我们、成本。

> 关于“适不适合”的共同标准：(1) 我们的物体是**未见**、**无 CAD**；(2) 视频是第一视角、物体小（常 < 100 px）、手大面积遮挡；(3) 章程 §3/§9：**不换手模型（HaWoR）、不换物体网格模型（ForeHOI）**，配准方法应能接受这两者的输出；(4) 最终必须给出**米制**、和机器人在同一世界坐标里的手物关系；(5) 单卡 RTX 4070 Ti SUPER 16 GB。

### A. 简单几何基线

#### A1. “贴到指尖上”：沿视线的尺度-深度一维校正（本文提出的基线，思路来自 HOMan / EasyHOI / ContactOpt）

- **解决什么。** 正好是 §2.2 的问题：轮廓定不了“大而远 / 小而近”，但**人手捏着物体时，指尖必须在物体表面上**——这是打破歧义的额外信息。
- **输入 → 输出。** 输入：已跟踪的物体（网格顶点 V、每帧 R_t, t_t，相机系）+ HaWoR 每帧的手网格。输出：一个标量 λ；新物体 = 网格 λ·V、轨迹平移 λ·t_t（旋转不变）。
- **为什么不破坏图像证据。** 把物体的每个点 X 换成 λX，针孔投影 π(λX) = π(X)，所以**每一帧的轮廓、IoU、光流对应全部不变**；只改变“多大、多远”。这正是轮廓无法约束的那一个自由度。
- **目标函数。**

  $$\lambda^* = \arg\min_{\lambda\in[0.5,\,2]} \sum_{t\in\mathcal G}\sum_{k\in\mathcal K} \rho\big(d_t(p_k^t;\lambda)\big) \;+\; w_{\text{pen}}\sum_{t\in\mathcal G}\sum_{v\in\mathcal H_t}\max\big(0,\,-\mathrm{SDF}_{\lambda}(v)-\epsilon\big)$$

  - 𝒢：握持帧（纯 RGB 定义，例如“两个指尖的投影落在物体掩码凸包内或 10 px 以内”的搬运期帧；**不能用 GT**）；
  - 𝒦：拇指尖、食指尖（V2 可扩展为 MANO 指腹接触区顶点）；p_k^t 是 HaWoR 指尖在相机系的位置；
  - d_t(p;λ) = 点 p 到缩放后表面 λ·S_t 的距离 = λ·d(p/λ, S_t)，所以只需在原网格上查距离，λ 用对数网格（如 61 个值）暴力搜索，CPU 秒级；
  - ρ：截断的 Huber 损失，防止个别帧（手还没握紧）把 λ 拉偏；
  - 第二项是穿透损失：ℋ_t 是手的全部顶点，ε≈5 mm 容忍软组织形变（ContactOpt 用 2 mm）。它防止把物体放大到“把整只手吞进去”。
- **它修什么。** 同时修**物体尺寸**和**物体深度**（鼠标 s≈0.56 → 若 HaWoR 深度准，λ≈1.7，尺寸接近真实）。尺寸对了，仿真里规划用的网格也更对（白板擦/鼠标“低处碰桌、高处穿不过”的问题有望缓解）。
- **与已有探索的区别（必须披露）。** paper_log 实验 5 的“尺度规则 v3”（`scripts/explore_scale_v3.py`）让**输入帧**网格前表面对齐指尖深度，平均 |ln 尺寸比| 0.135→0.117、罐头变差到 0.74，未采用。本方案不同点：(1) 用**多帧**握持帧而非一帧；(2) 用**点到表面距离 + 穿透**，而不是“前表面深度 = 指尖深度”（指尖常在侧面，不在前表面，这是 v3 罐头变差的可能原因 **[推断]**）；(3) 作用在跟踪后的整条轨迹上。仍是同一方向，算作同方向变体，止损计数要连同 v3 一起考虑。
- **局限。** 依赖 HaWoR 深度（偏近 2–9%）；第二类失败（手/物体身份错）无能为力——此时最小距离会很大，应设阈值判“配准失败”而不是硬缩放；对称物体（罐）上“指尖在哪一侧”有歧义但不影响 λ。
- **成本。** CPU，几秒/物体；无新模型、无许可问题。

#### A2. 用度量深度模型对齐手和物体（MoGe-2 / Depth Pro / UniDepthV2）

- **解决什么。** 不靠“手多大”或“物体多大”，直接让一个网络读出每个像素的米制深度，把手和物体都“钉”在同一张深度图上。
- **代表模型（都已在原始页面核实）：**
  - **MoGe-2**（Wang 等，2025，arXiv 2507.02546 [15]，代码 github.com/microsoft/MoGe，许可 GitHub 标注 NOASSERTION，需看 LICENSE **[未核实具体条款]**）：输入一张图（可给已知视场角），输出每像素三维点图 + 米制尺度 + 法向。项目里已用于相机运动（`perception/camera_motion.py`），已本地安装。
  - **Depth Pro**（Apple，ICLR 2025，arXiv 2410.02073 [16]，代码 github.com/apple/ml-depth-pro）：输入单张图，输出米制深度和估计焦距，宣称 < 1 s。
  - **UniDepth / UniDepthV2**（Piccinelli 等，CVPR 2024 / 2025 预印，arXiv 2403.18913、2502.20110 [17]，代码 github.com/lpiccinelli-eth/UniDepth）：输出米制深度 + 相机内参。
- **机制。** 在握持帧 t，取 HaWoR 手顶点投影像素上的度量深度 D(u)，算手的深度校正因子 a_t = median(D(u_v)/ẑ_v)（VideoManip [12] 正是这样修 HaMeR 的手深度：“对 HaMeR 预测的 2D 关键点处的 MoGe-2 深度取平均”[已核实]）；同理在物体可见掩码上算 b_t。然后把手乘 a_t、物体乘 b_t（物体也沿视线缩放，保持轮廓）。
- **适不适合。** 优点：不依赖物体网格尺寸对错，能独立给出 λ 的第二个估计（交叉校验）。缺点：(1) 指尖和物体在边界上互相遮挡，边界处深度不可靠；(2) 小物体在深度图里只有几十像素，单目度量深度绝对误差常在几厘米到 10% 量级 **[未在 HOT3D 上量过]**；(3) 我们的手尺 v2 本质上已是“手 vs SAM 3D 内部 MoGe 点云”的比值，实验 3 显示仍有 |ln| 0.14 的尺寸误差。所以建议**只作为 A1 的第三个投票**，而不是独立方案。
- **成本。** MoGe-2 已有，GPU 每帧 < 1 s（我们已在相机模块里用）；不新增依赖。

### B. 手物联合优化（拿已有的手和物体，用接触/穿透去修）

#### B1. ContactOpt（Grady 等，CVPR 2021）[1]

- 链接：arXiv https://arxiv.org/abs/2104.07267 · 代码 https://github.com/facebookresearch/ContactOpt（MIT，2025-08 已归档只读）[已核实]
- **解决什么。** 已有一个“大致对”的手物姿态，但手指悬空或插进物体；想让抓握在物理上合理。
- **输入 → 输出。** 物体网格 O（**已知**）+ 带噪声的 MANO 手（参数 P = (θ 姿态 15 维 PCA, β 形状, t^H 平移, R^H 旋转)）→ 修正后的手参数 P。
- **机制（论文 §3，已读 PDF）。**
  1. **DeepContact**：PointNet++ 读手 778 顶点 + 物体 2048 采样点，预测每点的目标接触值 Ĉ_H、Ĉ_O（10 档分类）。训练数据是“Perturbed ContactPose”（真实热成像接触 + 人为扰动的手）。
  2. **DiffContact（可微接触模型）**：在每个物体顶点 v_i^O 沿法向 n_i^O 放一个“虚拟胶囊”（线段 v_i^O + α n_i^O，α∈[−c_bot, c_top]），φ(x) 是点到线段的距离，
     $$C_O(v_i^O;P)=\min\!\Big(\frac{c_{\text{rad}}}{\phi(v_j^H(P))},\,1\Big)$$
     v_j^H 是离它最近的手顶点；c_top = 0.5 mm、c_bot = 1 mm、c_rad = 1 mm（胶囊伸进物体里 2 mm，模拟指腹软组织压缩）。
  3. **优化**：
     $$E(P)=E_H(P)+\lambda_O E_O(P)+\lambda_{\text{pen}}E_{\text{pen}}(P),\quad E_O=\sum \begin{cases}\lambda|C_O-\hat C_O| & C_O<\hat C_O\\ |C_O-\hat C_O| & \text{否则}\end{cases}$$
     λ=3（“该接触却没接触”罚得更重）；穿透 E_pen = Σ_i max(0, (v_i^O − v_j^H)·n_i^O − c_pen)，c_pen = 2 mm。Adam，lr 0.01，250 步，64 个样本一批约 4 s。
- **适不适合。** 它**只动手，不动物体**，并且假设手物误差只有厘米级（训练扰动 t^H ~ N(0, 5 cm)）。我们的误差是 10–30 cm、且主要在物体侧，直接用会让手“跑过去”贴物体，而人手位置恰恰是我们相对更信任的那一边（HaWoR 偏差 2–9%）。另外我们只需要两指尖的闭合线，不需要五指精细接触。**结论：当前不用**；在 A1 修好大误差后，它的“非对称接触损失 + 2 mm 穿透”的设计值得借鉴到 A1 的损失里。
- **成本。** 代码 + 预训练 DeepContact 公开（MIT）；需要 MANO 转 15 维 PCA（仓库提供 `fit_pca_to_axang`）；GPU 很轻。

#### B2. RHO / MOW：Reconstructing Hand-Object Interactions in the Wild（Cao 等，ICCV 2021）[2]

- 链接：arXiv https://arxiv.org/abs/2012.09856 · 项目页 https://zhec.github.io/rhoi（原 Berkeley 地址已 301 跳转）· 数据 https://github.com/ZheC/MOW [已核实]。项目页只链接了 MOW 数据集，**未找到方法代码**。
- **解决什么。** 野外单张图里手拿物体，没有三维标注，重建手和物体的三维关系。
- **输入 → 输出。** 单张 RGB + 物体的三维模型（类别模板，来自 3D 库）→ 手 MANO 参数 + 物体 6D 位姿（同一相机系）。
- **机制（项目页描述，具体损失权重 [未核实]）。** 四步：手拟合 2D 关键点 → 可微渲染把物体模板对齐到实例掩码 → **联合优化**手和物体，加入接触、碰撞（穿透）、遮挡约束 → 用在动作捕捉数据上学到的“三维接触先验”精修。同时发布 MOW 数据集（500 张野外手物图）。
- **适不适合。** 思路与我们一致（单目 + 物体模型 + 接触 + 穿透），是“联合优化”的经典参照，可在答辩中作为 A1 的文献出处之一；但它是单图、需要类别模板、无代码。**不直接用。**
- **成本。** 无官方代码。

#### B3. HOMan：Towards Unconstrained Joint Hand-Object Reconstruction from RGB Videos（Hasson 等，3DV 2021）[3]

- 链接：arXiv https://arxiv.org/abs/2108.07044 · 项目页 https://hassony2.github.io/homan.html · 代码 https://github.com/hassony2/homan（GitHub 未声明许可证 [已核实]，需看仓库内文件）
- **解决什么。** 单目视频中手和**已知或近似**的物体模型一起重建，不需要训练（learning-free fitting）。
- **输入 → 输出。** 视频 + 物体网格（准确或近似）+ 相机内参 → 每帧手 MANO、物体 6D 位姿，以及一个**物体尺度 s_obj**（用近似网格时）。
- **机制（论文 §3，已读 PDF）。** 优化变量：每帧手/物体的平移 D_hand、D_obj、旋转 R_hand、R_obj，手姿态 θ，共享的手尺度 s_hand，物体尺度 s_obj：
  $$V^{3d}_{\text{hand}}=s_{\text{hand}}(R_{\text{hand}}V^c_{\text{hand}})+D_{\text{hand}},\qquad V^{3d}_{\text{obj}}=s_{\text{obj}}(R_{\text{obj}}V^c_{\text{obj}})+D_{\text{obj}}$$
  总目标
  $$\mathcal L=\lambda_{obj}\mathcal L_{obj}+\lambda_{v2d}\mathcal L_{v2d}+\lambda_{pca}\mathcal L_{pca}+\lambda_{scale}\mathcal L_{scale}+\lambda_{smooth}\mathcal L_{smooth}+\lambda_{centroid}\mathcal L_{centroid}+\lambda_{local}\mathcal L_{local}+\lambda_{col}\mathcal L_{col}$$
  - L_obj = ‖(1 − M̂_hand)∘(M_obj − M̂_obj)‖²：物体渲染掩码对齐分割掩码，**被手遮住的像素不罚**（遮挡感知）；
  - L_v2d：手顶点投影对齐 FrankMocap 的 2D 预测；L_pca = ‖θ‖²：手姿态先验；
  - L_scale：物体尺寸偏离该类平均尺寸的惩罚；L_smooth = Σ_t‖V_{t+1} − V_t‖²：时间平滑；
  - **L_centroid：手框和物体框重叠时，惩罚手物三维质心距离的平方**——“粗交互先验”；
  - L_local：手顶点吸向附近物体表面（局部接触）；L_col = Σ_i max(0, −SDF_k(V_l^i))：穿透。
  - **关键消融（论文 §4.3）：去掉 L_centroid，手位姿误差从 8.9 cm 翻倍到 17.1 cm**，原因正是“单独拟合时，尺度-深度歧义让手的距离估不准”。这与我们的问题镜像：他们物体尺寸已知、手的深度错；我们手相对可信、物体的深度错。
- **适不适合。** 方法框架**最贴近 A1**，是 A1 最直接的文献依据（“交互项消除尺度-深度歧义”）。整套直接用不合适：依赖 FrankMocap/PointRend/Detectron2 旧栈，且对每帧都优化很多变量，小物体上不稳定 **[推断]**。**建议：引用它的 L_centroid/L_local/L_col 思想，在 A1 里只放开 λ 一个自由度**（更稳、可解释）。
- **成本。** 代码公开；旧依赖；GPU 轻到中等。

#### B4. EasyHOI（Liu 等，CVPR 2025）[11]

- 链接：arXiv https://arxiv.org/abs/2411.14280 · 项目页 https://lym29.github.io/EasyHOI-page/ · 代码 https://github.com/lym29/EasyHOI（MIT [已核实 GitHub API]）
- **解决什么。** 野外单张图的手物重建，不用三维手物标注，靠“现成大模型”拼装再优化。
- **输入 → 输出。** 单张 RGB → 手 MANO + 物体网格，同一坐标系。
- **机制（arXiv HTML，已读）。** 初始化：LISA 分割手和物体、HaMeR 手、扩散修补被手挡住的物体、InstantMesh 生成物体网格。三阶段优化：
  1. **建立相机**：以物体为原点，用可微渲染优化相机内参 K 与外参 [R|t]，损失为掩码 IoU + Sinkhorn 最优传输损失（掩码不重叠时也有梯度）；
  2. **接触对齐**：固定手指关节，只调手的整体位姿；交替做“手掩码约束”和“ICP 接触配准”（沿射线求物体最近/最远交点与手掌侧交点作为对应点）；
  3. **手精修**：L_hand = 5·L_mask + 10·L_penetr + 5·L_contact + 0.1·L_reg，其中 L_penetr = (1/N)Σ max(0, −d(v))，L_contact = Σ_{v∈接触区} max(0, d(v))（接触区沿用 ObMan 的手掌侧区域），L_reg = ‖θ − θ⁰‖₁。
  - 运行时间（A40）：每张图约 116 s。
- **适不适合。** 它**把物体当参照、移动手**来对齐；我们的情况更适合**移动物体**。但它的接触损失 + 穿透损失 + 正则化正是 A1 损失的标准形式，可作为出处。整套用在视频上要逐帧跑（每帧 2 分钟）并换掉我们的手与物体模型，不符合章程 §9。**不直接用。**

#### B5. HOISDF（Qi 等，CVPR 2024）[7]

- 链接：arXiv https://arxiv.org/abs/2402.17062 · 代码 https://github.com/amathislab/HOISDF（GitHub 未声明许可证 [已核实]）
- **解决什么。** 单张图回归手和物体位姿，用“全局有符号距离场”让网络特征带上三维几何约束。
- **输入 → 输出。** 单张 RGB → 手关节/网格 + 物体 6D 位姿。
- **机制。** 两阶段：SDF 模块从图像特征预测空间里手和物体的 SDF；“场引导”模块用这些 SDF 采样点特征回归位姿。在 DexYCB、HO3Dv2 上达到当时最好。
- **适不适合。** 训练和测试都在 YCB 那几十个**已知物体**上，物体位姿是相对固定模板回归的——对“未见物体、无 CAD”不成立。**不适合**，只在答辩中作为“为什么不用端到端手物位姿网络”的反例。

### C. 以手为条件的物体重建（物体直接在“手的坐标系”里出来）

这一类的吸引力：物体是**相对手**预测的，天然不存在“手和物体深度各算各的”问题。代价：它们会**替换物体网格线**（章程 §3/§9 已冻结 ForeHOI），所以在本项目只适合当**诊断/对照**或给 A1 提供“物体大致多大”的先验。

#### C1. MCC-HO + RAR：Reconstructing Hand-Held Objects in 3D from Images and Videos（Wu 等，3DV 2026）[8]

- 链接：arXiv https://arxiv.org/abs/2404.06507（v4 标注 3DV 2026）· 项目页 https://janehwu.github.io/mcc-ho · 代码 https://github.com/janehwu/mcc-ho（MIT）[已核实]
- **输入 → 输出。** 单张 RGB + HaMeR 推断的 3D 手（训练时用 GT 手）→ 物体的占据/颜色隐式场，坐标系以**手表面点质心为原点、按手的大小归一化**。
- **机制。** 手网格光栅化成“每像素的三维手点”，与 RGB 一起编码（ViT + 点 Transformer）；解码器对任意三维点输出占据、颜色、类别（背景/手/物体）。损失：占据 BCE + 256 类颜色分类 + 3 类分割。由 CO3Dv2 上预训练的 MCC 微调。
  - **RAR（检索增强重建）**：GPT-4V 描述物体 → 文生 3D 生成网格 → 尺度用两团点云最大特征值平方根之比估计，旋转在离散 SO(3) 网格上搜索、平移在体素网格上搜索，评分 = Chamfer + DINOv2 特征相似度；视频用 Viterbi 求时间一致。
- **适不适合。** 输出是“相对手、按手归一化”，只要手是米制的（HaWoR 是），物体就是米制的——**理论上正好绕开我们的问题**。但：是否严格米制论文未明说 **[未核实]**；依赖 GPT-4V 与商业文生 3D（RAR 部分）；替换物体线。**建议作为可选诊断**：在开发池几个第一类物体上看“相对手预测的物体尺寸”是否比手尺 v2 更准，不进主线。

#### C2. HORT（Chen 等，ICCV 2025）[9]

- 链接：arXiv https://arxiv.org/abs/2503.21313 · 项目页 https://zerchen.github.io/projects/hort.html · 代码 https://github.com/zerchen/hort（MIT）[已核实]
- **输入 → 输出。** 单张手物裁剪图（224²）+ 现成手估计器（论文用到 WiLoR）给的 MANO 手 → 物体稠密点云（2048 → 16384 点），坐标系为**手掌坐标系**，网络只预测物体相对手掌的平移（不预测旋转，因许多物体对称）。
- **机制。** DINOv2 图像特征 + PointNet 编码手（778 顶点分别表示在 22 个局部坐标系里）→ 稀疏点云解码 → 稠密点云解码。损失 L = 2·L_pose（ℓ1，物体相对手掌平移）+ 2·Chamfer_sparse + Chamfer_dense。A100 上约 16.9 fps。MOW 多数据集设定：Chamfer 5.4 vs MCC-HO 15.2（论文表 5）。训练数据 ObMan/DexYCB/HO3D/HOI4D/MOW，**不含 HOT3D** **[按论文列表，未逐一核对]**。
- **适不适合。** 快、开源、相对手预测——同 C1，是很好的**对照**：“手掌→物体中心”的平移本身就是我们缺的量。但是否米制 [未核实]；同样会替换物体线。**可作为 A1 的交叉校验来源**（只取它预测的“物体中心相对手掌的位置”，不取形状），属于低成本诊断。

#### C3. WildHOI：3D Reconstruction of Objects in Hands without Real World 3D Supervision（Prakash 等，ECCV 2024）[10]

- 链接：arXiv https://arxiv.org/abs/2305.03036 · 项目页 https://ap229997.github.io/projects/wild-hoi/ · 代码 https://github.com/ap229997/wild-hoi（未声明许可证）[已核实]
- **解决什么。** 单图手持物体重建，但不用真实三维标注：从野外手物视频里提取多视角 2D 掩码做监督（用**手的位姿当物体位姿的代理**，因为物体上特征点太少，COLMAP 跑不起来），再加合成形状库的形状先验，训练占据网络。MOW 上比有 3D 监督的模型相对提升 11.6%。
- **适不适合。** 输出形状、不解决米制手物相对位置。它的一个观察对我们有用：**手持阶段，手的运动可以作为物体运动的代理**——这给模块 C（物体跟踪）一个思路：握持期物体位姿 = 手位姿 × 固定的手物相对变换。**不进模块 D。**

#### C4. G-HOP：Generative Hand-Object Prior（Ye 等，CVPR 2024）[6]

- 链接：arXiv https://arxiv.org/abs/2404.12383 · 项目页 https://judyye.github.io/ghop-www · 代码 https://github.com/JudyYe/ghop（未声明许可证）[已核实]
- **机制。** 扩散模型联合生成“物体 SDF + 手的骨架距离场”，条件是物体**类别**；推理时它给出“这种手物摆法有多像真的”的近似对数似然梯度，和任务目标（视频重投影误差）一起优化。训练于 7 个真实数据集、155 类。
- **适不适合。** 需要类别名、需要逐视频优化，且条件是类别而不是我们的具体网格。**不适合**本项目时间盒；作为“扩散先验”路线的代表在答辩中提一句即可。

### D. 整段视频的 4D 手物重建（2024–2026）

#### D1. HOLD（Fan 等，CVPR 2024）[4]

- 链接：arXiv https://arxiv.org/abs/2311.18448 · 代码 https://github.com/zc-alexfan/hold（MIT）[已核实]
- **解决什么。** 单目视频，手与**未知类别**物体都重建出表面，不需要三维手物标注、不需要物体模板。
- **输入 → 输出。** 一段视频 → 每帧手 MANO + 物体隐式表面与 6D 位姿。
- **机制（arXiv HTML，已读）。** 初始化：现成手估计器；SAM 去掉手后对物体像素做 HLoc SfM，得到物体点云和每帧位姿（尺度未知）；再联合优化物体尺度 s、手形状 β、每帧手/物体平移，**鼓励手物接触**并匹配 2D 重投影。
  - HOLD-Net：手和物体各一个隐式 SDF 网络，体渲染损失 L = L_rgb + λ_segm L_segm + λ_sdf L_sdf + λ_sparse L_sparse + λ_eik L_eikonal（RGB 颜色、SAM 分割、手 SDF 贴 MANO、稀疏性、Eikonal 让 SDF 梯度模长为 1）。
  - 位姿精修：L_contact = Σ_i min_j ‖V_tips^i − V_o^j‖（指尖类顶点吸到最近物体顶点）+ 遮挡感知掩码损失。
  - **每段视频在 A100 上训练约 10 小时**；论文自述薄、无纹理物体难（SfM 依赖特征点）。
- **适不适合。** 它的尺度由“接触”决定，这与 A1 同一思想（可作出处）。但 10 小时/视频、需要物体有纹理和足够视角、替换物体网格线——**不适合**。

#### D2. MagicHOI（Wang 等，ICCV 2025）[5]

- 链接：arXiv https://arxiv.org/abs/2508.05506 · 项目页 https://byran-wang.github.io/MagicHOI · 代码 https://github.com/byran-wang/MagicHOI（Apache-2.0，v1.0.0 2025-11 发布）[已核实]
- **机制。** 从 HOLD 发展：SfM 初始化物体相机位姿 → 用“新视角合成扩散模型”给看不见的物体部分提供监督，并按可见性加权以免先验破坏可见部分 → 用**接触约束**对齐手和物体。适用于短视频、物体只露出一部分的情况。Open-CHOIR 报告其约 2 小时/视频。
- **适不适合。** 比 HOLD 更适合短片段，但仍是逐视频训练、依赖 SfM、替换物体线。**不适合**时间盒。

#### D3. VideoManip：Dexterous Manipulation Policies from RGB Human Videos via 3D Hand-Object Trajectory Reconstruction（Chen 等，2026 预印）[12]

- 链接：arXiv https://arxiv.org/abs/2602.09013 · 项目页 http://videomanip.github.io（**未找到代码**）[已核实]
- **为什么重要。** 它的任务和我们最像：**RGB 人类视频 → 手物轨迹 → 机器人**（灵巧手）。它的配准做法（arXiv HTML 已读）：
  - MoGe-2 估米制深度和内参，作为共同三维坐标；
  - HaMeR 手，**用 MoGe-2 在 HaMeR 2D 关键点处的深度平均值修正手深度**（因为 HaMeR 的弱透视相机有深度歧义）；
  - SAM2 掩码 → MeshyAI（商业）图生网格 → FoundationPose 位姿；
  - **物体尺度两步**：GPT-4.1 先估物体大致物理尺寸，再在 0.5×–2× 候选尺度中用 FoundationPose 渲染、选与 SAM2 掩码误差最小者；
  - 手物对齐用预训练 ContactOpt 的接触损失 E(h) = |C_O(h) − Ĉ_O| + |C_H(h) − Ĉ_H|，只在抓握阶段 [t1, t2] 优化；论文未写独立的穿透或时间平滑项；
  - 野外视频用 GeoCalib 估重力方向。
  - 仿真 Inspire 手 20 物体抓取成功 70.25%；真机 LEAP 手 7 任务 62.86%。
- **对我们的启示。** (1) 同行也用“度量深度修手深度 + 渲染对齐选尺度 + 接触优化”这三件套，说明 A1+A2 是业内常见组合；(2) 注意：它的“候选尺度 0.5×–2× + 掩码误差”在单目下其实也受尺度-深度歧义影响，真正打破歧义的是 MoGe-2 深度和 LLM 的尺寸常识 **[推断]**。LLM 估尺寸在我们这里属于“用物体名称推几何”，章程未禁止文字提示（我们用物体名做检测提示），但会引入外部知识，需要单独披露；本文不推荐。

#### D4. Open-CHOIR：Open-World Contact-Aware 4D Hand–Object Interaction Reconstruction（Xu 等，ACM TOG / SIGGRAPH Asia 2026）[13]

- 链接：arXiv https://arxiv.org/abs/2605.20992（v4 2026-10）· 项目页 https://hxwork.github.io/collections/2026_CHOIR/index.html · 代码 + 权重 https://github.com/hxwork/CHOIR（MIT，README 写明 TOG/SIGGRAPH Asia 2026 期刊轨）[已核实]
- **为什么最相关。** 它点名的问题就是我们的问题：“分别估计的手和物体在杂乱和遮挡下会错位”，并专门设计了**沿视线的深度修正**。
- **输入 → 输出。** 单目 RGB 视频 → 逐帧手 MANO、物体网格 + 6D 轨迹、何时何处接触。主要支持“单手 + 单物体”。
- **机制（arXiv HTML + README，已读）。**
  1. **阶段 1 粗初始化**：HaMeR + Dyn-HaMR（时间稳定的手）、WiLoR 微调做手侧/物体框；SAM-3D-Objects 给物体网格、米制尺度和初始 6D，之后只更新位姿；VIPE 估相机，MoGe-2 用于静态段物体精修和手腕深度锚定。
  2. **阶段 2 生成式空间校正（GFM，Grasp Flow Matching）**：一个流匹配模型，输入“带噪的手关节、视线方向、物体尺度、物体表面点与法向”，输出**一个标量 Δz：把整只手沿相机视线平移多少**（不改手的姿态和图像位置）。训练数据：DexGraspNet 约 50 万个物理稳定抓取（5355 个物体、133 类，合成），噪声专门沿视线方向加。
  3. 由校正后的几何求逐帧接触对应（MANO 接触顶点 ↔ 物体表面重心坐标锚点，距离 < 2 cm 且法向夹角 < 60°）。
  4. **阶段 3 接触感知联合优化**：L = λ_con L_con + λ_pen L_pen + λ_sil L_sil + λ_anc L_anc + λ_temp L_temp；接触 = 软 top-K 对应的平方距离（权重 10³）；穿透 = 单边、5 mm 死区（权重 500）；轮廓 = 渲染轮廓 vs 完整（amodal）掩码 MSE；时间 = 一阶 + 二阶差分；Adam 800 步。
  - 运行：RTX 4090 上约 30 分钟/视频（阶段 1 约 25 min，阶段 2 约 10 s，阶段 3 约 2 min）；对比 HOLD 约 10 h、EasyHOI 约 9 h、MagicHOI 约 2 h。HO3D 上相对尺度误差 0.10；论文自述米制尺度不准是失败模式之一；**未在 HOT3D 上评估**。
- **适不适合。** 方向完全对，而且它的阶段 2 只需要“手关节 + 视线 + 物体尺度 + 物体表面点”——理论上可以直接喂我们的 HaWoR 手和 ForeHOI 网格，只借它的 Δz 预测器和阶段 3 优化。风险：(1) 它修的是**手的深度**（假设物体尺度可信），我们是物体尺度不可信——需改成“移物体”或联合；(2) 依赖链很重（Dyn-HaMR、VIPE、SAM-3D-Objects、kaolin、flash-attn，PyTorch 2.6 + CUDA 12.6 独立环境），在 16 GB 卡上能否跑 **[未核实]**；(3) 默认手模型是 HaMeR，章程 §3 不换手模型，所以只能拆用阶段 2/3。**列为 R3**：A1 止损后、且时间允许再试。

#### D5. EgoGrasp（Fu 等，2026 预印）[14]

- 链接：arXiv https://arxiv.org/abs/2601.01050 [已核实]，**未找到项目页或代码**。
- 第一视角动态视频的**世界坐标**手物交互：基础模型初始化场景/手/物体 → 身体引导的扩散模型估手 → 手物先验扩散模型补全物体 6DoF。与我们场景（第一视角）最接近，但无代码，**不可用**；答辩中可作为“这个问题在 2026 年仍是活跃研究”的证据。

#### 相关但不在本模块：FoundationPose（Wen 等，CVPR 2024）[18]

- arXiv https://arxiv.org/abs/2312.08344 · 代码 https://github.com/NVlabs/FoundationPose（NVIDIA 许可，非商用 **[未核实条款]**）。给定物体网格，对新物体做 6D 位姿估计与跟踪（需要深度图效果最好）。VideoManip 用它；`module_optimization_plan.md` 已把它列为模块 C 的候选。paper_log M4-v2 记录过单帧 FoundationPose（ForeHOI 自带、DA3 深度）没给出正确朝向。它本身**不解决**尺度-深度歧义（轮廓/渲染对齐同样对 λ 不敏感，除非给可靠的米制深度）。

### 方法总览表

| 方法 | 年份/会议 | 输入 | 动谁来对齐 | 解决尺度-深度? | 代码/许可 | 单视频成本 | 对本项目 |
|---|---|---|---|---|---|---|---|
| A1 视线缩放贴指尖 | 本文 | 我们已有的手 + 网格 + 轨迹 | 物体（λ） | **是**（接触打破歧义） | 自写 | CPU 秒级 | **R1 推荐** |
| A2 度量深度 | MoGe-2 2025 等 | 图 + 手 + 掩码 | 手和物体 | 部分（深度模型误差） | 已安装 | GPU 秒级 | R1 的第 3 变体 |
| ContactOpt | CVPR 2021 | 已知网格 + 噪声手 | 手 | 否（只修 cm 级） | MIT，归档 | 秒级 | 借鉴损失 |
| RHO | ICCV 2021 | 单图 + 模板 | 手和物体 | 是（联合） | 无方法代码 | — | 出处 |
| HOMan | 3DV 2021 | 视频 + 近似网格 | 手和物体 + s_obj | 是（L_centroid） | 公开，旧栈 | 中 | **A1 主要出处** |
| EasyHOI | CVPR 2025 | 单图 | 手 | 是（以物体为参照） | MIT | ~2 min/图 | 借鉴损失 |
| HOISDF | CVPR 2024 | 单图 | 网络回归 | — | 无许可声明 | 快 | 不适合（已知物体） |
| MCC-HO | 3DV 2026 | 单图 + 手 | 物体相对手 | 绕开 | MIT | — | 可选诊断 |
| HORT | ICCV 2025 | 单图 + 手 | 物体相对手掌 | 绕开 | MIT | 17 fps | 可选诊断/交叉校验 |
| WildHOI | ECCV 2024 | 单图 | — | 否 | 无许可声明 | — | 思路给模块 C |
| G-HOP | CVPR 2024 | 视频 + 类别 | 联合（扩散先验） | 是 | 无许可声明 | 慢 | 不适合 |
| HOLD | CVPR 2024 | 视频 | 联合 + 物体尺度 | 是（接触） | MIT | ~10 h | 不适合 |
| MagicHOI | ICCV 2025 | 短视频 | 联合 | 是（接触） | Apache-2.0 | ~2 h | 不适合 |
| VideoManip | 2026 预印 | 视频 | 手（深度）+ 物体尺度 | 是（MoGe-2 + LLM 尺寸） | 无代码 | — | 业内做法参照 |
| Open-CHOIR | TOG 2026 | 视频 | 手沿视线 Δz + 联合 | 是（学到的 Δz + 接触） | MIT，含权重 | ~30 min（4090） | **R3** |
| EgoGrasp | 2026 预印 | 第一视角视频 | 扩散 | 是 | 无代码 | — | 不可用 |

---

## 4. Part 3：推荐与评估协议

### 4.1 推荐排序

| 排名 | 方案 | 预期收益 | 工作量 | 风险 |
|---|---|---|---|---|
| **R1** | **A1：接触约束的沿视线缩放 λ**（多帧、点到表面距离 + 穿透），出处 HOMan L_centroid/L_local/L_col [3]、EasyHOI 接触/穿透损失 [11]、ContactOpt 非对称接触与 2 mm 穿透 [1]、HOLD“由接触定尺度”[4] | 第一类物体（鼠标、白板擦、白杯、花瓶，可能还有橙汁盒、BBQ）的指尖-表面距离从 10–30 cm 降到 ≤ 3 cm；同时修正物体尺寸（鼠标 s≈0.56）。预计 D 名义可规划率 +2~4 个物体 **[预测，未验证]** | 1–2 天，CPU，新增一个规则文件（例如 `perception/contact_scale.py`，规则写在文件头，运行前写定） | HaWoR 深度偏差（2–9%）直接进入尺寸；握持帧的 RGB 定义不准时 λ 被拉偏；对第二类失败无效；和已放弃的尺度 v3 同方向 |
| **R2** | **A2：MoGe-2 度量深度投票**，作为 R1 的变体 V3（λ 的第二个独立估计，与接触估计做加权中位） | 降低 R1 对 HaWoR 深度的依赖；在握持帧太少的物体上提供兜底 | +1 天，GPU 秒级（已有模型） | 小物体/遮挡边界深度不准；可能与 R1 冲突时需要事先写定的融合规则 |
| **R3** | **Open-CHOIR 阶段 2/3**（GFM 视线深度校正 + 接触感知联合优化）[13]，喂我们的 HaWoR 手和 ForeHOI 网格 | 文献 SOTA，处理接触细节和时间一致性；上限最高 | 1–2 周（独立环境、依赖链、接口改造“移物体”），GPU 30 min/视频量级 | 16 GB 显存可行性未知；它默认修手的深度、我们需要修物体；默认 HaMeR；时间盒（2027-01-15 前冻结）紧 |

不推荐进入本轮：HOLD / MagicHOI / G-HOP（逐视频训练数小时）、HOISDF（已知物体）、MCC-HO / HORT / EasyHOI 整套（会替换物体或手模型线，违反章程 §9）。HORT 可作为**一次性诊断**（只看它预测的物体相对手掌位置能否作为 λ 的交叉校验），不计入变体数。

### 4.2 R1 的三个同方向变体（事先写定，止损用）

- **V1**：全局 λ；𝒢 = RGB 搬运窗口内、两个指尖投影都落在物体掩码凸包 10 px 以内的帧；损失 = 两指尖截断 Huber 距离 + 手全部顶点穿透（ε = 5 mm）；λ ∈ [0.5, 2] 对数网格 61 值。若最优损失下中位指尖距离仍 > 50 mm，判定“配准失败”，不缩放、记为失败（第二类）。
- **V2**：V1 + 接触点从 2 个指尖扩到 MANO 拇指/食指指腹接触区顶点（ObMan/EasyHOI 的接触区定义），并采用 ContactOpt 的非对称权重（悬空罚 3 倍于贴近）。
- **V3**：V2 的 λ 与 MoGe-2 深度给出的 λ_depth 取加权几何平均（权重事先写定，例如按两者在握持帧上的离散度倒数）。

改动只在 `forehoi_register` 之后、`rgb_nominal` 之前插入一步（缩放网格与轨迹），**冻结的手尺 v2、跟踪 v2d、相机 v1.2、名义 v1.4 原样不动**；新规则版本号独立（如 “contact-scale v1”），输出到新目录，不覆盖旧结果。

### 4.3 评估协议（只用 HOT3D 开发池 18 物体；HO-Cap 永不使用）

**物体**：3 开发（汤罐、牛奶盒、BBQ）+ 5 原留出（番茄酱罐、ranch、橙汁盒、白板擦、鼠标）+ 10 扩展（黑/灰支架、木勺、压泥器、咖啡壶、花纹杯、白杯、花瓶、恐龙、拼图）。全部结果都已看过，**一律标注“开发结果（post-hoc）”**，不进入 RQ-U 正式结论。GT 名义本身不可行的咖啡壶、花纹杯单列，不计分母。

**步骤：**
1. **先测基线**（不改任何规则）：用 §2.4 的评估脚本对当前冻结链路算 M-D1…M-D7。这一步本身就是一个可汇报的数字：“手物配准误差 = X mm，其中视线方向占 Y%”。
2. 依次跑 V1 → V2 → V3，每个变体都报同一组指标。
3. 端到端：对**新变得可规划**的物体，以及 3 个开发物体 + ranch（回归检查），跑 B1-se2 种子 0–1 × 64（与扩展 RGB 臂相同）。

**指标与通过门槛（事先写定）：**

| 层级 | 指标 | 通过门槛 |
|---|---|---|
| 模块 | M-D1 预测指尖-表面距离（GT 握持帧中位） | 第一类物体中位数 ≤ 30 mm（= `TIP_NEAR_RGB`），且 18 物体的中位数相对基线下降 ≥ 30% |
| 模块 | M-D3 尺寸比 \|ln s\| 平均 | 不劣于手尺 v2（0.14，实验 3 口径）；汤罐不得劣化超过 0.05 |
| 模块 | M-D4 抓取点位置误差 | 报告即可（不设门槛），用于解释 |
| 出口 | M-D7 可规划物体数 | 比基线 **至少 +2 个物体**，且原可规划的物体一个都不丢 |
| 端到端 | B1-se2 严格成功率（配对 McNemar） | 开发物体与 ranch 无显著下降（p ≥ 0.05 或成功率不降）；新可规划物体报告成功率（允许 0，但需说明失败在哪一项检查） |

**止损：** V1、V2、V3 三个同方向变体中，若没有一个同时满足“M-D1 下降 ≥ 30%”和“M-D7 +2”，停止 R1 方向，回到主线汇报（写入 `docs/paper_log.md`），再由用户决定是否投入 R3。若 V1 已达标，V2/V3 只在有明确理由时再做，不为“更好一点”而微调。

**报告形式**（按章程 §10）：现在在主线哪一步（模块 D，RGB 臂可规划率）、成功的输出（对比图：同一帧的原图 + 手与物体网格叠加，校正前后各一张；可规划物体的抓放录像）、下一步。

### 4.4 答辩可能被问到的问题（准备好的回答）

- **为什么不直接用最新的 HOLD / Open-CHOIR？** 前者每段视频 10 小时、需要有纹理物体做 SfM；后者依赖重且默认修的是手的深度。我们的误差主要是物体尺寸-深度这一个自由度，用一个参数、有文献出处（HOMan 的消融：去掉交互项手误差 8.9→17.1 cm）的约束就能检验；如果不够，再升级到 Open-CHOIR。
- **为什么只调一个 λ？会不会太简单？** 因为在针孔相机下，λ 正是图像**完全看不到**的那一个自由度——其他自由度（横向位置、朝向）图像都能约束，我们的数据也显示横向误差只有 1–4 cm。只放开看不到的那一维，不会破坏图像已经给出的信息。
- **用指尖定尺度，人手估错了怎么办？** HaWoR 深度在 HOT3D 上偏近 2–9%（实验 3），会带进同样比例的尺寸误差；V3 用度量深度做第二个独立估计来对冲。HaWoR 训练含 HOT3D，所以在新数据上的误差可能更大，这是已披露的局限。
- **这算不算用 GT 调参？** 握持帧、λ 搜索都只用 RGB；GT 只在评估脚本里读，且所有开发池结果标为 post-hoc。HO-Cap 不参与任何开发。

---

## 5. 参考文献

1. P. Grady, C. Tang, C. D. Twigg, M. Vo, S. Brahmbhatt, C. C. Kemp. *ContactOpt: Optimizing Contact to Improve Grasps.* CVPR 2021. https://arxiv.org/abs/2104.07267 · 代码 https://github.com/facebookresearch/ContactOpt
2. Z. Cao, I. Radosavovic, A. Kanazawa, J. Malik. *Reconstructing Hand-Object Interactions in the Wild.* ICCV 2021. https://arxiv.org/abs/2012.09856 · 项目页 https://zhec.github.io/rhoi · MOW 数据 https://github.com/ZheC/MOW
3. Y. Hasson, G. Varol, I. Laptev, C. Schmid. *Towards Unconstrained Joint Hand-Object Reconstruction From RGB Videos.* 3DV 2021. https://arxiv.org/abs/2108.07044 · 项目页 https://hassony2.github.io/homan.html · 代码 https://github.com/hassony2/homan
4. Z. Fan, M. Parelli, M. E. Kadoglou, M. Kocabas, X. Chen, M. J. Black, O. Hilliges. *HOLD: Category-agnostic 3D Reconstruction of Interacting Hands and Objects from Video.* CVPR 2024. https://arxiv.org/abs/2311.18448 · 代码 https://github.com/zc-alexfan/hold
5. S. Wang, H. He, M. Parelli, C. Gebhardt, Z. Fan, J. Song. *MagicHOI: Leveraging 3D Priors for Accurate Hand-object Reconstruction from Short Monocular Video Clips.* ICCV 2025. https://arxiv.org/abs/2508.05506 · 项目页 https://byran-wang.github.io/MagicHOI · 代码 https://github.com/byran-wang/MagicHOI
6. Y. Ye, A. Gupta, K. Kitani, S. Tulsiani. *G-HOP: Generative Hand-Object Prior for Interaction Reconstruction and Grasp Synthesis.* CVPR 2024. https://arxiv.org/abs/2404.12383 · 项目页 https://judyye.github.io/ghop-www · 代码 https://github.com/JudyYe/ghop
7. H. Qi, C. Zhao, M. Salzmann, A. Mathis. *HOISDF: Constraining 3D Hand-Object Pose Estimation with Global Signed Distance Fields.* CVPR 2024. https://arxiv.org/abs/2402.17062 · 代码 https://github.com/amathislab/HOISDF
8. J. Wu, G. Pavlakos, G. Gkioxari, J. Malik. *Reconstructing Hand-Held Objects in 3D from Images and Videos.* 3DV 2026（arXiv v4 标注）. https://arxiv.org/abs/2404.06507 · 项目页 https://janehwu.github.io/mcc-ho · 代码 https://github.com/janehwu/mcc-ho
9. Z. Chen, R. A. Potamias, S. Chen, C. Schmid. *HORT: Monocular Hand-held Objects Reconstruction with Transformers.* ICCV 2025. https://arxiv.org/abs/2503.21313 · 项目页 https://zerchen.github.io/projects/hort.html · 代码 https://github.com/zerchen/hort
10. A. Prakash, M. Chang, M. Jin, R. Tu, S. Gupta. *3D Reconstruction of Objects in Hands without Real World 3D Supervision*（WildHOI）. ECCV 2024. https://arxiv.org/abs/2305.03036 · 项目页 https://ap229997.github.io/projects/wild-hoi/ · 代码 https://github.com/ap229997/wild-hoi
11. Y. Liu et al. *EasyHOI: Unleashing the Power of Large Models for Reconstructing Hand-Object Interactions in the Wild.* CVPR 2025. https://arxiv.org/abs/2411.14280 · 项目页 https://lym29.github.io/EasyHOI-page/ · 代码 https://github.com/lym29/EasyHOI
12. H. Chen, T. Dong, T. Wu, L. Wang, Y. Jangir, Y. Niu, Y. Ye, H. Bharadhwaj, Z. Erickson, J. Ichnowski. *Dexterous Manipulation Policies from RGB Human Videos via 3D Hand-Object Trajectory Reconstruction*（VideoManip）. arXiv 2026. https://arxiv.org/abs/2602.09013 · 项目页 http://videomanip.github.io
13. H. Xu, Y. Liu, Y. Wang, C.-W. Fu, N. J. Mitra. *Open-CHOIR: Open-World Contact-Aware 4D Hand-Object Interaction Reconstruction.* ACM TOG（SIGGRAPH Asia 2026）. https://arxiv.org/abs/2605.20992 · 项目页 https://hxwork.github.io/collections/2026_CHOIR/index.html · 代码 https://github.com/hxwork/CHOIR
14. H. Fu et al. *EgoGrasp: World-Space Hand-Object Interaction Estimation from Egocentric Videos.* arXiv 2026. https://arxiv.org/abs/2601.01050
15. R. Wang et al. *MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details.* arXiv 2025. https://arxiv.org/abs/2507.02546 · 项目页 https://wangrc.site/MoGe2Page/ · 代码 https://github.com/microsoft/MoGe
16. A. Bochkovskii et al. *Depth Pro: Sharp Monocular Metric Depth in Less Than a Second.* ICLR 2025. https://arxiv.org/abs/2410.02073 · 代码 https://github.com/apple/ml-depth-pro
17. L. Piccinelli et al. *UniDepth: Universal Monocular Metric Depth Estimation.* CVPR 2024. https://arxiv.org/abs/2403.18913 ；*UniDepthV2.* arXiv 2025. https://arxiv.org/abs/2502.20110 · 代码 https://github.com/lpiccinelli-eth/UniDepth
18. B. Wen, W. Yang, J. Kautz, S. Birchfield. *FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects.* CVPR 2024. https://arxiv.org/abs/2312.08344 · 代码 https://github.com/NVlabs/FoundationPose
19. J. Romero, D. Tzionas, M. J. Black. *Embodied Hands: Modeling and Capturing Hands and Bodies Together*（MANO）. SIGGRAPH Asia 2017. https://arxiv.org/abs/2201.02610
20. J. Zhang et al. *HaWoR: World-Space Hand Motion Reconstruction from Egocentric Videos.* CVPR 2025. https://arxiv.org/abs/2501.02973 · 代码 https://github.com/ThunderVVV/HaWoR
21. Y. Hasson et al. *Learning Joint Reconstruction of Hands and Manipulated Objects*（ObMan，接触区定义出处）. CVPR 2019. https://arxiv.org/abs/1904.05767
22. J. Y. Zhang et al. *Perceiving 3D Human-Object Spatial Arrangements from a Single Image in the Wild*（PHOSA，HOMan 遮挡感知掩码损失与尺度先验的来源）. ECCV 2020. https://arxiv.org/abs/2007.15649

核实说明：1–18、19–22 的 arXiv 编号与标题已通过 arXiv 官方 API 逐条核对；GitHub 仓库的存在与许可证通过 GitHub API 核对（2026-11-13）。HaWoR 的 CVPR 2025 会议、作者首字母缩写（“et al.” 条目）以及 FoundationPose、MoGe、UniDepth、WiLoR 的具体许可条款**未逐一核实**。RHO 的具体损失权重、HORT/MCC-HO 是否严格米制、Open-CHOIR 在 16 GB 显卡上的可行性均**未核实**。

## 附：改之前的基线测量（2026-11-27，HOT3D 开发池 16 个物体，真值只用于打分）

脚本 `scripts/eval_registration_d.py --gt`，结果 `artifacts/module_d/baseline/registration_d.json`。输入是现有冻结链路的输出
（HaWoR 手、ForeHOI 网格、6D 跟踪器的物体位姿），没有重新跑任何感知。只统计真值里两个指尖都贴着物体（< 15 mm）的帧，每个物体取中位数。

| 量（16 物体的中位数，mm） | 全部 | 最初统计为可规划的 7 个（复核后为 6 个，本列未重算） | 不能的 9 个 |
|---|---|---|---|
| 预测指尖 → 预测物体表面 | 87 | 59 | 241 |
| 真值指尖 → 预测物体表面（只含物体的错） | 91 | 61 | 214 |
| 预测指尖 → 真值物体表面（只含手的错） | 26 | 23 | 29 |
| 手的深度误差（绝对值） | 35 | 35 | 40 |
| 物体的深度误差（绝对值） | 103 | 68 | 153 |

结论：手的误差小而稳定（约 3 cm，方向一致偏近），物体的误差大 3–4 倍，而且决定了能不能生成名义动作。
16 个物体分四类：(a) 可用 6 个；(b) 图像位置对、深度错 > 10 cm 的 5 个（BBQ 瓶、橙汁盒、鼠标、白杯、白板擦）——模块 D 的目标；
(c) 跟踪器在图像里就跟丢的 4 个（番茄罐、恐龙、土豆压泥器、拼图玩具，图像偏差 > 250 px）——属于模块 C；(d) 选错手 1 个（黑色支架）。
“网格小 → 物体偏近”只解释了一部分（鼠标符合；白杯、BBQ 瓶不符合），不能当成唯一原因。

面试追问：
1. *为什么要把误差拆成“真值手量预测物体”和“预测手量真值物体”？* 指尖贴不上表面可能是手错、也可能是物体错；各换一边为真值，才能分开两个来源。
2. *为什么只统计握持帧？* 只有手真的捏住物体时，“指尖到表面距离应为 0”才成立；其他帧这个距离本来就不是 0。
3. *为什么用中位数？* 跟踪偶尔跳变，均值会被少数帧拉偏。
4. *这些数字能写进论文的正式结论吗？* 不能当 RQ-U 结论：这是开发池上的诊断，用来决定改哪里；最终数字只来自 HO-Cap 二级测试。
5. *用手去校正物体深度，上限是多少？* 手自身有约 3 cm 偏差，所以校正后物体深度误差最好也只能到约 3 cm，不会到 0。

## 附：两个“用手修正物体”变体的结果与止损（2026-11-30 至 12-01，HOT3D 开发池，事后）

| 变体 | 改了什么 | 配准指标（16 物体中位，预测指尖→预测物体表面） | 端到端（B1-se2，6 个原可规划物体，s0–1×64，成功/768） |
|---|---|---|---|
| 基线（冻结链路） | — | 87 mm | 249 |
| contact-scale v1 | 一个全局倍数 λ，同时缩放网格和到相机的距离 | 55 mm | 238 |
| contact-depth v1 | 搬运段每帧一个倍数 μ，只改到相机的距离 | 26 mm | 87 |

contact-depth v1 只用于原本不可规划的 4 个物体、再接 U 流程 v1.1：灰色支架 40%（旧 43%），其余 0。三次同方向尝试都没有端到端收益，方向停止。

留下来能用的东西：(1) 误差来源的定量拆解：手约 3 cm、物体约 10 cm；(2) 原因定位：物体深度在搬运段、手遮挡时漂移
（橙汁盒搬运前 0.51 m → 搬运中 0.20 m），这是模块 C 的输入；(3) 评估脚本 `scripts/eval_registration_d.py`，模块 C 可直接复用。

面试追问：
1. *指尖贴合从 87 mm 降到 26 mm，为什么成功率反而掉？* 损失函数只要求“指尖贴上表面”，物体沿视线前后滑动几乎总能满足，
   所以它被满足不代表物体到了正确位置；抓取点又对 1–2 cm 很敏感（汤罐规划夹宽 79→54 mm，小于罐径 66 mm）。
2. *这类方法在文献里是有效的，为什么这里不行？* HOLD、HOMan 等把接触项和轮廓项、时序平滑项一起联合优化，物体形状也在优化变量里；
   这里只在已有轨迹上事后加一个标量，约束不足。要做到位就是重做跟踪，那属于模块 C。
3. *为什么三次就停？* 项目规则：同方向 2–3 个变体无显著收益即止损，避免在一个中间指标上越调越细而离主线越来越远。
4. *怎样判断一个中间指标值得优化？* 先确认它和最终指标同向：这里应当在第一个变体后就同时看仿真结果，而不是只看配准距离。
