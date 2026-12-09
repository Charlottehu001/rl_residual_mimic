"""Explanatory figure of the stereo-depth step for one frame: raw inputs -> rectified pair -> disparity -> depth (classical vs learned).
Ground truth is used only for the dashed outline of the object and the reference depth printed in the title of the last panels.
usage: PYTHONPATH=tools/hand_tracking_toolkit:. python perception/mv/stereo_explain_fig.py CASE CLIP FRAME
"""
import json, sys, tarfile
import cv2, numpy as np, trimesh
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from rl.m1.gt_nominal import T_of, TAR, MODELS

for f in font_manager.findSystemFonts():
    if any(k in f for k in ('NotoSansCJK', 'NotoSerifCJK', 'wqy', 'WenQuanYi', 'DroidSansFallback')):
        font_manager.fontManager.addfont(f); plt.rcParams['font.family'] = font_manager.FontProperties(fname=f).get_name(); break
plt.rcParams['axes.unicode_minus'] = False
case, clip, frame = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d = f'artifacts/mv/{case}/stereo/'; n = f'{clip:06d}_{frame}'
oid = int(json.load(open(f'artifacts/req_wp4/nominal_req_v5/{case}/meta.json'))['clip_key'].split(':')[0])
with tarfile.open(TAR / f'clip-{clip:06d}.tar') as tar:
    rd = lambda c: cv2.imdecode(np.frombuffer(tar.extractfile(f'{frame}.image_{c}.jpg').read(), np.uint8), cv2.IMREAD_UNCHANGED)
    raw_l, raw_r = cv2.cvtColor(rd('214-1'), cv2.COLOR_BGR2RGB), rd('1201-2')
    To = T_of(json.load(tar.extractfile(f'{frame}.objects.json'))[str(oid)][0]['T_world_from_object'])
L = cv2.cvtColor(cv2.imread(d + n + '_rgb.png'), cv2.COLOR_BGR2RGB); R = cv2.imread(d + n + '_right.png', 0)
cam = np.load(d + n + '_cam.npz'); K, Tv, b = cam['K'], cam['T_world_from_cam'], float(cam['baseline_m']); f = K[0, 0]
ds = cv2.imread(d + n + '_depth.png', -1) / 1000.0; dl = cv2.imread(d + n + '_depth_learned.png', -1) / 1000.0
V = np.asarray(trimesh.load(MODELS / f'obj_{oid:06d}.glb', force='mesh').vertices)
P = (np.linalg.inv(Tv) @ To @ np.c_[V, np.ones(len(V))].T).T[:, :3]; uv = P @ K.T; uv = uv[:, :2] / uv[:, 2:3]
hull = cv2.convexHull(uv.astype(np.float32))[:, 0]; hull = np.r_[hull, hull[:1]]
m = np.zeros(L.shape[:2], np.uint8); cv2.fillPoly(m, [hull.astype(np.int32)], 1); m = cv2.erode(m, np.ones((5, 5))) > 0
gt_z = float(np.median(P[:, 2])); cu, cv_ = uv.mean(0)
zl = np.median(dl[m & (dl > 0)]) if (m & (dl > 0)).any() else np.nan; zs = np.median(ds[m & (ds > 0)]) if (m & (ds > 0)).any() else np.nan
disp = f * b / zl
x0, x1, y0, y1 = int(cu - 130), int(cu + 130), int(cv_ - 130), int(cv_ + 130)

fig, ax = plt.subplots(3, 3, figsize=(17, 16.5))
ax[0, 0].imshow(raw_l); ax[0, 0].set_title('输入 1：彩色相机原图（鱼眼，1408×1408）')
ax[0, 1].imshow(raw_r, cmap='gray'); ax[0, 1].set_title('输入 2：右侧黑白相机原图（鱼眼，640×480）')
ax[0, 2].axis('off'); ax[0, 2].text(0, 0.5, f'输入 3：设备标定\n  · 每个相机的镜头参数\n  · 两相机相对位置，间距 {b*1000:.0f} mm\n\n步骤\n ① 校正：把两张鱼眼图重采样成\n    同一行对齐的普通图（焦距 {f:.0f} 像素）\n ② 立体匹配：对左图每个像素，在右图\n    同一行上找到同一个点，位置差 = 视差\n ③ 换算：距离 = 焦距 × 间距 ÷ 视差\n\n本帧瓶子：视差 {disp:.0f} 像素\n  → {f:.0f} × {b:.3f} ÷ {disp:.0f} = {zl:.3f} m', fontsize=14, va='center')
for a_, im, t in ((ax[1, 0], L, '① 校正后的左图（彩色）'), (ax[1, 1], np.dstack([R] * 3), '① 校正后的右图（黑白）')):
    a_.imshow(im); a_.set_title(t)
    for y in range(100, 800, 100): a_.axhline(y, color='yellow', lw=0.6)
ax[1, 0].plot(hull[:, 0], hull[:, 1], 'c--', lw=1.5); ax[1, 0].plot(cu, cv_, 'r+', ms=14, mew=2)
ax[1, 1].plot(cu, cv_, 'r+', ms=14, mew=2, alpha=0.5); ax[1, 1].plot(cu - disp, cv_, 'g+', ms=14, mew=2)
ax[1, 1].annotate('', xy=(cu - disp, cv_ - 25), xytext=(cu, cv_ - 25), arrowprops=dict(arrowstyle='<->', color='lime', lw=2))
ax[1, 1].text(cu - disp / 2, cv_ - 35, f'视差 {disp:.0f} 像素', color='lime', ha='center', fontsize=12)
ax[1, 0].text(5, 790, '黄线：同一行。青色虚线：瓶子（真值，仅用于标注）。红十字：瓶子中心', color='w', fontsize=9, va='bottom', bbox=dict(fc='k', alpha=0.6))
ax[1, 1].text(5, 790, '红十字：左图里瓶子的位置。绿十字：同一个点在右图的位置', color='w', fontsize=9, va='bottom', bbox=dict(fc='k', alpha=0.6))
ax[1, 2].imshow(np.hstack([L[y0:y1, x0:x1], np.dstack([R] * 3)[y0:y1, x0 - int(disp):x1 - int(disp)]])); ax[1, 2].set_title('瓶子局部放大：左图 | 右图（已按视差对齐）')
ax[1, 2].text(5, 250, '彩色与黑白外观差别大，右图更模糊：传统算法靠亮度比对，容易失败', color='w', fontsize=9, bbox=dict(fc='k', alpha=0.6))
vmin, vmax = 0.3, 1.2
for a_, dep, t, z in ((ax[2, 0], ds, '② ③ 输出：传统算法（半全局匹配）的深度图', zs), (ax[2, 1], dl, '② ③ 输出：FoundationStereo 的深度图', zl)):
    im = a_.imshow(np.ma.masked_where(dep <= 0, dep), cmap='turbo', vmin=vmin, vmax=vmax); a_.set_facecolor('k')
    a_.plot(hull[:, 0], hull[:, 1], 'w--', lw=1.5)
    cov = 100 * (m & (dep > 0)).sum() / m.sum()
    a_.set_title(f'{t}\n瓶子：有深度的像素 {cov:.0f} %，测得 {z:.3f} m（真值 {gt_z:.3f} m）')
    cb = fig.colorbar(im, ax=a_, fraction=0.046); cb.set_label('到相机的距离（m）；黑色 = 算不出，标为无效')
zo = lambda dep: np.ma.masked_where(dep[y0:y1, x0:x1] <= 0, dep[y0:y1, x0:x1])
ax[2, 2].imshow(np.hstack([zo(ds).filled(np.nan), zo(dl).filled(np.nan)]), cmap='turbo', vmin=gt_z - 0.15, vmax=gt_z + 0.15); ax[2, 2].set_facecolor('k')
ax[2, 2].set_title('瓶子局部的深度：传统算法 | FoundationStereo\n（颜色范围：真值 ±15 cm）')
for r in (0, 1):
    for c in (0, 1): ax[r, c].set_xlabel('图像横坐标（像素）'); ax[r, c].set_ylabel('图像纵坐标（像素）')
for c in (0, 1): ax[2, c].set_xlabel('图像横坐标（像素）'); ax[2, c].set_ylabel('图像纵坐标（像素）')
ax[1, 2].set_xticks([]); ax[1, 2].set_yticks([]); ax[2, 2].set_xticks([]); ax[2, 2].set_yticks([])
fig.suptitle(f'立体匹配一步的输入、过程和输出（烧烤酱瓶，片段 {clip}，第 {int(frame)} 帧）', fontsize=17, y=0.995)
fig.tight_layout(); out = d + f'explain_{n}.png'; fig.savefig(out, dpi=75); print('wrote', out, 'zs', zs, 'zl', zl, 'gt', gt_z)
