"""Visual comparison of saved predictions. Never creates or fills predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from perception.hand_benchmark import draw_prediction, load_inputs

FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def longest_empty_run(counts):
    best=run=0
    for n in counts:
        run=run+1 if n==0 else 0; best=max(best,run)
    return best


def metrics(report):
    counts=np.array([len(r['hands']) for r in report['frames']])
    times=np.array([r['latency_ms'] for r in report['frames']])
    return {'method':report['method'],'frames':len(counts),'frames_with_output':int((counts>0).sum()),
        'zero_output_frames':int((counts==0).sum()),'one_hand_frames':int((counts==1).sum()),
        'two_or_more_hands_frames':int((counts>=2).sum()),'predicted_hands_total':int(counts.sum()),
        'inference_p50_ms':float(np.median(times)),'inference_p95_ms':float(np.percentile(times,95)),
        'longest_zero_run_frames':longest_empty_run(counts) if report.get('sequence_contiguous') else None,
        'count_changes':int((counts[1:]!=counts[:-1]).sum()) if report.get('sequence_contiguous') else None,
        'accuracy':None,'MPJPE_mm':None,'MPVPE_mm':None}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True)
    p.add_argument('--a',type=Path,required=True); p.add_argument('--b',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    manifest=load_inputs(args.input); reports=[json.loads((x/'report.json').read_text()) for x in (args.a,args.b)]
    digest=hashlib.sha256((args.input/'rgb_manifest.json').read_bytes()).hexdigest()
    assert all(r['manifest_sha256']==digest and r['gt_inputs_used'] is False for r in reports)
    assert all(len(r['frames'])==len(manifest['frames']) for r in reports)
    args.output.mkdir(parents=True,exist_ok=False); font=ImageFont.truetype(FONT,24); smallfont=ImageFont.truetype(FONT,19)
    summaries=[metrics(r) for r in reports]; seq=manifest.get('sequence_contiguous',False)
    fps=manifest.get('playback_fps',1) if seq else 1
    selected=set(np.linspace(0,len(manifest['frames'])-1,min(6,len(manifest['frames'])),dtype=int))
    with imageio.get_writer(args.output/'comparison.mp4',fps=fps,codec='libx264',macro_block_size=1) as writer:
        for i,row in enumerate(manifest['frames']):
            path=args.input/row['image']; im=Image.open(path).convert('RGB')
            rs=[r['frames'][i] for r in reports]
            assert all(r['image']==row['image'] and r['input_sha256']==hashlib.sha256(path.read_bytes()).hexdigest() for r in rs)
            panels=[im]+[draw_prediction(im,r['hands']) for r in rs]
            board=Image.new('RGB',(1920,1080),'#111927'); d=ImageDraw.Draw(board)
            d.text((18,8),f'RGB 手部检测／骨架对照 | 第 {i} 帧 | 不是手网格，不代表三维准确率',font=font,fill='white')
            titles=['原始 RGB']+[f'{r["method"]}：输出 {len(v["hands"])} 只手' for r,v in zip(reports,rs)]
            for j,(panel,title) in enumerate(zip(panels,titles)):
                d.text((j*640+14,46),title,font=font,fill='white')
                full=ImageOps.contain(panel,(620,570)); board.paste(full,(j*640+(640-full.width)//2,88+(570-full.height)//2))
                # Fixed image crop only for teaching, never fed to a model.
                crop=panel.crop((0,round(panel.height*.45),panel.width,panel.height))
                zoom=ImageOps.contain(crop,(620,350)); board.paste(zoom,(j*640+(640-zoom.width)//2,702+(350-zoom.height)//2))
                d.text((j*640+14,665),'固定下半画面放大（只用于显示）',font=smallfont,fill='#66cddd')
            d.text((18,1054),'彩色线区分手指；空白可能是漏检。无 GT 输入、无微调。逐帧独立预测，没有时序补全。',font=smallfont,fill='white')
            writer.append_data(np.array(board))
            if i in selected: board.save(args.output/f'frame_{i:06d}.png')
    cn=FontProperties(fname=FONT)
    fig,axes=plt.subplots(2,1,figsize=(12,7),layout='constrained')
    for r,color in zip(reports,['#1686a5','#df8137']):
        counts=[len(x['hands']) for x in r['frames']]; times=[x['latency_ms'] for x in r['frames']]
        axes[0].step(range(len(counts)),counts,where='mid',label=r['method'],color=color)
        axes[1].plot(times,label=r['method'],color=color,alpha=.8)
    axes[0].set_title('逐帧输出的手数量（不是实际手数或准确率）',fontproperties=cn)
    axes[0].set_ylabel('预测数量',fontproperties=cn); axes[0].legend()
    axes[1].set_title('CPU 推理耗时：包含检测与模型预处理，排除读盘和渲染',fontproperties=cn)
    axes[1].set_ylabel('毫秒',fontproperties=cn); axes[1].set_xlabel('连续帧序号' if seq else '独立图片序号',fontproperties=cn)
    axes[1].legend(); fig.savefig(args.output/'metrics.png',dpi=130); plt.close(fig)
    result={'metrics':summaries,'gt_used':False,'cadence':manifest.get('cadence_note','slideshow'),
        'limitations':['Output coverage is NOT accuracy or recall.','Count changes can be real motion, missed hands, duplicates or false positives.',
        'No hand identity matching; empty run counts absence of ALL outputs, not a specific hand.',
        'Different detectors and CPU threading; timing is not an isolated regressor benchmark.',
        'These are skeleton baselines, NOT the five mesh methods.']}
    (args.output/'metrics.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    with (args.output/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    with imageio.get_reader(args.output/'comparison.mp4') as reader: assert reader.count_frames()==len(manifest['frames'])
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__': main()
