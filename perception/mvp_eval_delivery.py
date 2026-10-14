"""Evidence delivery from immutable inference; synchronized videos and diagnostics."""
from perception import mesh_benchmark
from perception.mvp_eval_prepare import ROOT,METHODS,sha
from perception.mvp_eval_metrics import require_prediction_lock,root_relative
import json,pickle
from html.parser import HTMLParser
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont,ImageOps

def main():
    require_prediction_lock()
    result=json.loads((ROOT/'scores/results.json').read_text());inputs=json.loads((ROOT/'inputs.json').read_text())
    errors=json.loads((ROOT/'scores/frame_errors.json').read_text())
    em={(r['method'],r['id']):r for r in errors}
    clips=json.loads((ROOT/'protocol.json').read_text())['clips']
    out=ROOT/'delivery';out.mkdir(exist_ok=False)
    font=lambda n:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n)
    checks={};diag=[]
    from smplx.vertex_ids import vertex_ids
    with open('tools/mano/MANO_RIGHT.pkl','rb') as f:reg=pickle.load(f,encoding='latin1')['J_regressor'].toarray()
    tips=list(vertex_ids['mano'].values());order=[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]
    for clip in clips:
        rs={m:imageio.get_reader(ROOT/'predictions'/m/f'{clip}.mp4') for m in METHODS}
        frames=[r for r in inputs['frames'] if r['clip']==clip]
        with imageio.get_writer(out/f'{clip}_five_models.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
            for fi in range(150):
                board=Image.new('RGB',(1536,720),'#14202e');d=ImageDraw.Draw(board)
                raw=ImageOps.contain(Image.open(ROOT/frames[fi]['rgb']),(330,330));board.paste(raw,(0,28))
                d.text((4,2),f'原始RGB {clip} / 帧{fi}',font=font(18),fill='white')
                d.text((337,75),'同帧同裁剪',font=font(19),fill='white')
                d.text((337,110),'青色：预测',font=font(19),fill='#67c9e5')
                d.text((337,145),'非真实接触',font=font(19),fill='#ffe099')
                for k,m in enumerate(METHODS):
                    x=((k+1)%3)*512;y=((k+1)//3)*360
                    img=Image.fromarray(rs[m].get_next_data())
                    # Stack each hand's original/prediction pair; preserve complete content.
                    board.paste(img.crop((0,35,512,291)).resize((320,160)),(x+96,y+35))
                    board.paste(img.crop((512,35,1024,291)).resize((320,160)),(x+96,y+195))
                    vals=[em[(m,f'{clip}_{fi:06d}_{s}')]['tip_mm'] for s in ['Left','Right'] if (m,f'{clip}_{fi:06d}_{s}') in em]
                    txt=f'{m} | 指尖误差 {np.mean(vals):.1f} mm' if vals else f'{m} | 本帧无输出'
                    d.text((x+8,y+5),txt,font=font(20),fill='white')
                writer.append_data(np.array(board))
                if fi==75:board.save(out/f'{clip}_five_models.jpg',quality=94)
        for m,r in rs.items():
            # Reader iteration resets to frame0; use sequential get_next_data for EOF.
            try:
                r.get_next_data()
            except IndexError:
                pass
            else:
                raise AssertionError('More than150 input video frames')
            r.close();checks[f'{m}/{clip}.mp4']=150
        with imageio.get_reader(out/f'{clip}_five_models.mp4') as r:checks[f'{clip}_five_models.mp4']=sum(1 for _ in r)
        assert checks[f'{clip}_five_models.mp4']==150
        gt=np.load(ROOT/'evaluation_gt'/f'{clip}.npz');gi={s:i for i,s in enumerate(gt['ids'])}
        for m in METHODS:
            z=np.load(ROOT/'predictions'/m/f'{clip}.npz');j=np.concatenate([np.einsum('jv,nvc->njc',reg,z['vertices']),z['vertices'][:,tips]],1)[:,order]
            p=root_relative(j);q=root_relative(gt['joints'][[gi[s] for s in z['ids']]])
            ratio=np.linalg.norm(p,axis=2).mean(1)/np.linalg.norm(q,axis=2).mean(1)
            diag.append(dict(clip=clip,method=m,median_predicted_to_gt_hand_size=float(np.median(ratio)),
                             mean_axis_absolute_error_mm=(np.abs(p-q).mean((0,1))*1000).tolist()))
        print('DELIVERED',clip,flush=True)
    # Paired, whole-clip descriptive uncertainty; frames not treated as independent trials.
    per=result['per_clip'];paired={}
    rng=np.random.default_rng(0)
    for key in ['joint_mm','tip_mm','acceleration_error_m_s2']:
        delta=np.array([next(r[key] for r in per if r['clip']==c and r['method']=='hawor')-next(r[key] for r in per if r['clip']==c and r['method']=='wilor') for c in clips])
        boot=delta[rng.integers(0,5,size=(10000,5))].mean(1)
        paired[key]=dict(hawor_minus_wilor=delta.tolist(),hawor_wins=int(np.sum(delta<0)),
                         descriptive_clip_bootstrap_95=np.percentile(boot,[2.5,97.5]).tolist())
    audit=dict(video_decode_checks=checks,size_and_axes_diagnostics=diag,paired_clip_diagnostic=paired,
               caution='Only5 previously inspected clips, correlated participants/tasks and training overlap unresolved; bootstrap is descriptive, not a population inference',
               prediction_lock_intact=True)
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>HOT3D-MVP-EVAL-v1</title><style>body{max-width:1500px;margin:30px auto;padding:20px;background:#14202e;color:white;font:19px/1.7 sans-serif}img,video{max-width:100%}a{color:#8ee6ff}td,th{padding:12px;border:1px solid #667}</style>
<h1>固定小评测：主模型HaWoR，备用WiLoR</h1>
<p>5段×150帧，1438个相同手裁剪，五模型全部重跑。先完成并锁定全部预测，再读取官方MANO手真值；不读物体CAD或接触标签。此前看过这些片段，因此是项目内开发评测，不是独立盲测，也不宣称预训练未见过。</p>
<h2>三个答案</h2><p>按预注册的五段等权平均：HaWoR手形误差最低、运动加速度误差最低、指尖误差最低。按指尖→手形→运动误差的既定规则，主模型HaWoR、备用WiLoR。仅指尖指标支持接触提取的工程选型，真实接触尚未评分。</p>
<img src="../scores/metrics.jpg"><p>手形误差：同一21个表面标志点相对手腕的距离误差；只平移对齐，不给预测旋转或缩放。运动误差：预测与真值的加速度差，使用真实约30Hz时间戳，不跨缺帧计算；不是谁不动谁就稳定。所有方法指标越低越好。</p>
<p>HaWoR平均指尖误差36.35mm，五段的指尖95分位数平均65.21mm，仍不能直接当精确接触点。HaWoR在3/5段指尖误差低于WiLoR，稳定性在5/5段更好；不是每段都最准确。允许额外旋转/缩放对齐的诊断中，WiLoR误差更低（5.74 vs 8.14mm），说明形状与朝向/尺度必须区分，不把该诊断当主指标。</p>
<h2>输入与隔离评分证据</h2><img src="../input_crops.jpg"><p>统一检测器、左右手最高分、同裁剪可见区域；缺失不填补。HaWoR离线使用16帧，其他逐帧。Hamba用已有参考计算实现；MobRecon用自身二维点进行相机平移优化。四个模型的内部横向裁切只移除预先置黑区域，MobRecon缩至128像素；网络数值输入尺寸并非相同，但原图内容相同。</p>
<img src="../evaluation_gt/gt_coordinate_check.jpg"><p>真值只进入评估器。图中绿为左手、橙为右手，用于确认官方标注与原图对应；从未用真值裁剪或改预测。1438/1500不是检测准确率：部分官方手记录在画面外。相机系评分不是世界轨迹验收，毫米误差也不是单目尺度恢复证明。</p>
<h2>五模型同步视频</h2><p>每个模型格子上排左手、下排右手，每排左原始裁剪、右预测网格；左手图已镜像以适配模型。叠加采用模型假设投影，不是校准相机定位。数值来自独立三维评分，不能直接由青色轮廓大小判断排名。</p>'''
    for c in clips:page+=f'<h3>{c}</h3><video controls preload="metadata" src="{c}_five_models.mp4"></video><a href="{c}_five_models.jpg">固定第75帧对照图</a>'
    page+='''<h2>边界与下一步</h2><p>这是已冻结输入上的工程选型，不是官方榜单或SOTA结论。HaWoR训练配置含HOT3D，确切交集未知；5段数量小。不得反向用这些真值调参后仍称同一评测。停止继续增加手模型，下一步用主模型研究手物同坐标、尺度不确定性与接触候选，备用模型作失败诊断；尚不向Robotiq发送接触点或执行抓取。</p>
<p><a href="../scores/results.json">逐段完整指标</a> · <a href="audit.json">视频完整性/尺度诊断/片段差异</a> · <a href="../prediction_lock.json">预测冻结记录</a> · <a href="../protocol.json">固定协议</a> · <a href="../evaluation_contract.json">统一评分点约定</a></p></html>'''
    class Check(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ['src','href']:assert (out/v).is_file(),v
    Check().feed(page);(out/'index.html').write_text(page)
    require_prediction_lock();print('DELIVERY_VERIFIED',len(checks),'videos')

if __name__=='__main__':main()
