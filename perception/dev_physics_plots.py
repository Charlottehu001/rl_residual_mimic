"""Post-execution physical evidence plots; never a controller input."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from perception.dev_success_round import ROOT
from perception.dev_identity_pipeline import FONT,sha,dump

def main():
    font_manager.fontManager.addfont(FONT);plt.rcParams['font.family']=font_manager.FontProperties(fname=FONT).get_name();plt.rcParams['axes.unicode_minus']=False
    summary=json.loads((ROOT/'delivery_summary.json').read_text())
    for row in summary['complete_trials']:
        if not row['contact_qualified']:continue
        p=Path(row['report']).parent;stamp=p/'physics_metrics.json'
        if stamp.exists():
            previous=json.loads(stamp.read_text());assert previous['report_sha256']==sha(p/'report.json');continue
        report=json.loads((p/'report.json').read_text());case=json.loads((p/'protocol.json').read_text())['case'];data=[]
        for phase in report['phases']:data.extend(json.loads((p/(phase+'_physics.json')).read_text()))
        t=np.array([r['time_s'] for r in data]);bottom=np.array([r['object_bottom_m'] for r in data])*1000;forces=np.linalg.norm(np.array([r['contact_force_matrix_w_N'] for r in data]),axis=2);penetration=np.array([max([0]+[-v*1000 for v in r['contact_min_separation_m'][:2] if v is not None]) for r in data]);goal=np.array(case['simulation']['planned_rest_center_world_m'])[:2]+np.array(case['motion']['place_displacement_world_m'])[:2];error=np.linalg.norm(np.array([r['object_pose_world'][:2] for r in data])-goal,axis=1)*1000
        fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True);fig.suptitle(f'{row["clip"]} / {row["scenario"]}：执行后独立物理验收（非真实RGB几何精度）',fontsize=15)
        axes[0].plot(t,bottom,color='#1879b0');axes[0].axhline(40,color='gray',ls='--',label='保持阶段离桌门槛40mm');axes[0].set_ylabel('物体最低点 / mm');axes[0].legend(loc='upper right')
        for i,(label,color) in enumerate([('左指法向力','#287bb5'),('右指法向力','#dc7731'),('桌面法向力','#609c45')]):axes[1].plot(t,forces[:,i],label=label,color=color,lw=1)
        axes[1].set_ylabel('法向接触力 / N');axes[1].legend(loc='upper right')
        axes[2].plot(t,penetration,color='#9d4e9b');axes[2].axhline(2,color='red',ls='--',label='固定穿入门槛2mm');axes[2].set_ylabel('最大指接触穿入 / mm');axes[2].set_ylim(-.05,2.15);axes[2].legend(loc='upper right')
        axes[3].plot(t,error,color='#a56524');axes[3].axhline(30,color='gray',ls='--',label='放置门槛30mm');axes[3].set_ylabel('到虚拟目标XY距离 / mm');axes[3].set_xlabel('仿真时间 / s');axes[3].legend(loc='upper right')
        for phase in ['hold','transport','release','withdraw','observe_clear']:
            indices=[i for i,r in enumerate(data) if r['phase']==phase]
            if not indices:continue
            a,b=t[indices[0]],t[indices[-1]]
            for ax in axes:ax.axvspan(a,b,color='#2f9480' if phase in ['hold','observe_clear'] else '#6d85af',alpha=.07);ax.axvline(a,color='gray',lw=.4)
            axes[0].text((a+b)/2,axes[0].get_ylim()[1]*.85,phase,rotation=35,ha='center',fontsize=8)
        for ax in axes:ax.grid(alpha=.2)
        fig.text(.02,.012,'仿真对象状态与接触力只用于此评分；控制仅用机器人状态和固定RGB预测约束。力为法向分量，非完整摩擦扳手。',fontsize=10);fig.tight_layout(rect=[0,.025,1,.96]);fig.savefig(p/'physics_metrics.png',dpi=140);plt.close(fig)
        dump(stamp,dict(report_sha256=sha(p/'report.json'),samples=len(data),image_sha256=sha(p/'physics_metrics.png'),implementation_sha256=sha(__file__),evaluation_only=True));print('PHYSICS_PLOT',p,flush=True)

if __name__=='__main__':main()
