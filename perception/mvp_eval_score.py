"""Read locked predictions and isolated GT only; never changes inference outputs."""
from perception import mesh_benchmark
from perception.mvp_eval_prepare import ROOT,METHODS,sha
from perception.mvp_eval_metrics import require_prediction_lock,root_relative,acceleration,similarity_error
import json,pickle
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ORDER=[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]

def main():
    require_prediction_lock()
    from smplx.vertex_ids import vertex_ids
    tip=list(vertex_ids['mano'].values())
    with open('tools/mano/MANO_RIGHT.pkl','rb') as f:reg=pickle.load(f,encoding='latin1')['J_regressor'].toarray()
    protocol=json.loads((ROOT/'protocol.json').read_text());inputs=json.loads((ROOT/'inputs.json').read_text())
    rows=[];frame_errors=[];expected_faces=None
    for clip in protocol['clips']:
        g=np.load(ROOT/'evaluation_gt'/f'{clip}.npz',allow_pickle=False)
        gi={s:i for i,s in enumerate(g['ids'])}
        # Identical IDs were validated at prediction lock; all present GT used, no visibility exclusion.
        for method in METHODS:
            z=np.load(ROOT/'predictions'/method/f'{clip}.npz',allow_pickle=False)
            faces=set(map(tuple,np.sort(z['faces'],axis=1)))
            if expected_faces is None:expected_faces=faces
            assert faces==expected_faces,'Topology mismatch: cannot assume vertex correspondence'
            js=np.concatenate([np.einsum('jv,nvc->njc',reg,z['vertices']),z['vertices'][:,tip]],axis=1)[:,ORDER]
            ix=[i for i,s in enumerate(z['ids']) if s in gi];ids=z['ids'][ix];ixg=[gi[s] for s in ids]
            pred=root_relative(js[ix]);gt=root_relative(g['joints'][ixg]);times=g['timestamps'][ixg]
            err=np.linalg.norm(pred-gt,axis=2)*1000;tips=err[:,[4,8,12,16,20]]
            velocities=[];accels=[];ntriples=0
            for side in ['Left','Right']:
                select=[i for i,s in enumerate(ids) if s.endswith(side)];runs=[]
                for i in select:
                    fi=int(ids[i].split('_')[1])
                    if not runs or fi!=int(ids[runs[-1][-1]].split('_')[1])+1:runs.append([])
                    runs[-1].append(i)
                for run in runs:
                    t=times[run];e=pred[run]-gt[run]
                    if len(run)>=2:
                        velocities.extend(np.sum((np.diff(e,axis=0)/np.diff(t)[:,None,None])**2,axis=-1).ravel())
                    if len(run)>=3:
                        ae=acceleration(t,e);accels.extend(np.sum(ae**2,axis=-1).ravel());ntriples+=len(run)-2
            pa=[similarity_error(p,q)*1000 for p,q in zip(pred,gt)]
            row=dict(method=method,clip=clip,valid_instances=len(ids),gt_instances=len(g['ids']),
                     joint_mm=float(err.mean()),tip_mm=float(tips.mean()),tip_p95_mm=float(np.percentile(tips,95)),
                     similarity_aligned_mm=float(np.mean(pa)),velocity_error_m_s=float(np.sqrt(np.mean(velocities))),
                     acceleration_error_m_s2=float(np.sqrt(np.mean(accels))),temporal_triples=ntriples)
            rows.append(row)
            for i,s in enumerate(ids):frame_errors.append(dict(id=str(s),method=method,joint_mm=float(err[i].mean()),tip_mm=float(tips[i].mean())))
    summaries=[]
    for method in METHODS:
        subset=[r for r in rows if r['method']==method]
        sm=dict(method=method,instances=sum(r['valid_instances'] for r in subset))
        for key in ['joint_mm','tip_mm','tip_p95_mm','similarity_aligned_mm','velocity_error_m_s','acceleration_error_m_s2']:
            values=np.array([r[key] for r in subset]);sm[key]=float(values.mean())
            sm[key+'_clip_range']=[float(values.min()),float(values.max())]
        summaries.append(sm)
    ranked=sorted(summaries,key=lambda r:(r['tip_mm'],r['joint_mm'],r['acceleration_error_m_s2']))
    results=dict(benchmark='HOT3D-MVP-EVAL-v1',sample_status='fixed development evaluation, five previously inspected clips, pretraining overlap unresolved',
                 prediction_lock_sha256=sha(ROOT/'prediction_lock.json'),gt_audit_sha256=sha(ROOT/'evaluation_gt/audit.json'),
                 accuracy_winner=min(summaries,key=lambda r:r['joint_mm'])['method'],
                 stability_winner=min(summaries,key=lambda r:r['acceleration_error_m_s2'])['method'],
                 contact_proxy_winner=ranked[0]['method'],main_model=ranked[0]['method'],backup_model=ranked[1]['method'],
                 decision='predeclared tip error, joint error, acceleration error lexicographic order; engineering selection only',
                 summary=summaries,per_clip=rows,
                 shared_input_instances=len(inputs['instances']),total_gt_hand_records=1500,
                 limitations=['Mesh-derived homologous landmarks, not native joint outputs.',
                              'Wrist translation aligned; main errors have NO GT scale/rotation alignment.',
                              'mm are errors against metric GT, not evidence of true RGB-only scale recovery.',
                              'Visible/occluded/out-of-view GT records are not all detector targets; output count is not detector recall.',
                              'Camera-coordinate temporal errors include view-dependent prediction errors; not world trajectory tracking.',
                              'True hand-object contact accuracy not measured; no object GT used.',
                              'No statistical superiority claim; trained-data overlap possible.',
                              'HaWoR uses offline16-frame context; Hamba reference scan; MobRecon predicted-UV camera translation optimization.'])
    out=ROOT/'scores';out.mkdir(exist_ok=False)
    (out/'results.json').write_text(json.dumps(results,indent=2));(out/'frame_errors.json').write_text(json.dumps(frame_errors,indent=2))
    board=Image.new('RGB',(1450,790),'#14202e');d=ImageDraw.Draw(board)
    font=lambda n:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n)
    d.text((25,15),'固定五段真实评分：数值越低越好',font=font(30),fill='white')
    for col,(key,title) in enumerate([('joint_mm','手形误差 / mm'),('acceleration_error_m_s2','运动加速度误差 / m/s²'),('tip_mm','指尖误差 / mm')]):
        x=25+col*475;d.text((x,78),title,font=font(24),fill='#ffe099');maxv=max(r[key] for r in summaries)
        for j,r in enumerate(summaries):
            y=145+j*100;d.text((x,y),r['method'],font=font(23),fill='white')
            d.rectangle((x,y+35,x+max(1,int(320*r[key]/maxv)),y+62),fill='#67c9e5')
            d.text((x+330,y+25),f'{r[key]:.2f}',font=font(24),fill='white')
    d.text((25,685),'同一750帧 / 1438个手裁剪；五段等权平均；不是完整数据集排名',font=font(24),fill='white')
    d.text((25,730),'指尖低误差只是接触提取的基础，不等于已测得真实接触点',font=font(24),fill='#ffe099')
    board.save(out/'metrics.jpg',quality=95)
    print(json.dumps(results,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
