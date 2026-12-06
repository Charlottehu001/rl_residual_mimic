import re, json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial.transform import Rotation as R
from matplotlib import font_manager as fm
cands=[f.fname for f in fm.fontManager.ttflist if any(k in f.name for k in ('Noto Sans CJK','WenQuanYi','Source Han','SimHei','Noto Serif CJK'))]
print('cjk fonts', cands[:2])
if cands: plt.rcParams['font.family']=fm.FontProperties(fname=cands[0]).get_name()
plt.rcParams['axes.unicode_minus']=False
def usd(p):
    s=open(p).read()
    pts=np.array(re.findall(r'\(([-\d.e]+), ([-\d.e]+), ([-\d.e]+)\)', s.split('point3f[] points')[1].split(']')[0]),float)
    idx=np.array(s.split('faceVertexIndices = [')[1].split(']')[0].split(','),int).reshape(-1,3)
    return pts,idx
U='artifacts/rqu_rgb_u11/'
tv,tf=usd(U+'nominal_U_rgb/holder_black__fh/object.usda'); hv,hf=usd(U+'proxy_rgb/holder_black__fh__k1/object.usda')
pc=np.load(U+'grasps/rgb_holder_black__fh.pc.npy')
m=json.load(open(U+'nominal_U_rgb/holder_black__fh/meta.json'))['object']['initial_pose_world']
t=np.array(m[:3]); w,x,y,z=m[3:]; Rm=R.from_quat([x,y,z,w]).as_matrix()
tw=tv@Rm.T+t
print('true world', tw.min(0), tw.max(0)); print('hull', hv.min(0), hv.max(0)); print('pc', pc.min(0), pc.max(0))
np.save('/tmp/claude-1001/-home-jiajia-repos-rl-residual-mimic/dc2e845b-86b0-46c6-aa9f-e0d7c6d061cb/scratchpad/tw.npy',tw)
from scipy.spatial import ConvexHull
H=ConvexHull(pc); hw=pc; hfw=H.simplices
c=tw.mean(0); views=[(38,-60),(38,30)]
fig=plt.figure(figsize=(13.5,8.6))
titles=['① 真实物体（黑色收纳架）\n机器人看不到，只用来评分','② 感知：机器人看到的点云\n（2865 个点，只是点，不是实体）','③ 凸包：把点云“包保鲜膜”\n凹陷和空隙被填满 → 彩排用的道具']
for r,(el,az) in enumerate(views):
    for k in range(3):
        ax=fig.add_subplot(2,3,r*3+k+1,projection='3d')
        if k==0: 
            n=np.cross(tw[tf][:,1]-tw[tf][:,0],tw[tf][:,2]-tw[tf][:,0]); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12
            sh=0.35+0.6*np.abs(n@np.array([0.4,-0.5,0.77])); ax.add_collection3d(Poly3DCollection(tw[tf],facecolors=np.c_[sh,sh,sh*1.05].clip(0,1),edgecolor='none'))
        if k==1: ax.scatter(*pc.T,s=1.5,c='#1f77b4')
        if k==2:
            ax.add_collection3d(Poly3DCollection(hw[hfw],facecolor='#e8a33d',edgecolor='#8a5a10',linewidths=0.3,alpha=0.55))
            ax.scatter(*pc.T,s=0.6,c='#1f77b4',alpha=0.5)
        d=0.05
        ax.set_xlim(c[0]-d,c[0]+d); ax.set_ylim(c[1]-d,c[1]+d); ax.set_zlim(0.012,0.012+2*d); ax.view_init(el,az); ax.set_axis_off()
        try: ax.set_box_aspect((1,1,1))
        except Exception: pass
        if r==0: ax.set_title(titles[k],fontsize=13)
fig.text(0.5,0.035,'体积：真实物体 %.0f cm³，凸包 %.0f cm³。上排、下排是同一物体的两个观察角度。\n彩排结果：6 种抓法在凸包上全部 0/32（同分 = 平局）；真实执行成功率 85%%（事后 v1.1）。'%(0, H.volume*1e6),ha='center',fontsize=12)
import trimesh
tm=trimesh.Trimesh(tw,tf,process=False); print('watertight',tm.is_watertight,'vol cm3',tm.volume*1e6,'hull of true',tm.convex_hull.volume*1e6,'pc hull',H.volume*1e6)
fig.texts[-1].set_text('真实物体是中空的筒（开口朝上）；凸包把开口封成实心块。上排、下排是同一物体的两个观察角度。\n彩排结果：6 种抓法在凸包上全部 0/32（分数相同 = 平局）；真实执行成功率 85%（事后 v1.1）。')
plt.subplots_adjust(left=0,right=1,top=0.93,bottom=0.09,wspace=0,hspace=0)
fig.savefig('artifacts/report_2026-11-13/figs/hull_explained.png',dpi=110)
