"""Concatenate genuine input, reconstruction and complete physics for nominal successes."""
import json
from pathlib import Path
import av,numpy as np,imageio.v2 as imageio
from PIL import Image,ImageOps,ImageDraw,ImageFont
from perception.dev_success_round import ROOT
from perception.dev_full_episodes import ROOT as FULL
from perception.dev_identity_pipeline import FONT,sha,dump

def frames(path,fps=20):
    with av.open(str(path)) as c:
        stream=c.streams.video[0];next_t=0
        for frame in c.decode(stream):
            t=frame.time or 0
            while next_t<=t+1e-6:
                yield frame.to_image().convert('RGB');next_t+=1/fps

def main():
    summary=json.loads((ROOT/'delivery_summary.json').read_text());chosen={}
    for r in sorted(summary['complete_trials'],key=lambda r:r['root']!=str(FULL)):
        if r['contact_qualified'] and not r['perturbation']:chosen.setdefault(r['clip'],r)
    if not chosen:raise ValueError('No verified nominal successes')
    out=ROOT/'baseline_successes.mp4'
    if out.exists():raise ValueError('Do not overwrite final movie')
    font=ImageFont.truetype(FONT,23);small=ImageFont.truetype(FONT,18);chapters=[];n=0
    with imageio.get_writer(out,fps=20,codec='libx264',macro_block_size=1) as writer:
        for clip,r in chosen.items():
            trial=Path(r['report']).parent;case=json.loads((trial/'protocol.json').read_text())['case'];root=Path(r['root']);mesh_source=next(Path(s['path']) for s in case['sources'] if s['path'].endswith('/mesh.ply'))
            rgb=FULL/'visuals'/(clip+'_hand_object.mp4') if root==FULL else ROOT/'perception'/clip/'identity_tracks/identity.mp4'
            sources=[('实际RGB与手物预测',rgb),('从RGB生成的网格，非CAD',mesh_source.parent/'turntable.mp4'),('完整物理抓取 → 搬运 → 放置 → 撤离',trial/'continuous.mp4')]
            for label,path in sources:
                if not path.exists():raise FileNotFoundError(path)
                start=n/20
                for im in frames(path):
                    board=Image.new('RGB',(1440,940),'#102030');tile=ImageOps.contain(im,(1440,850));board.paste(tile,((1440-tile.width)//2,55+(850-tile.height)//2));d=ImageDraw.Draw(board);d.text((12,8),f'{clip} | {label}',font=font,fill='white');d.text((12,907),f'工程baseline通过：放置 {r["placement_mm"]:.2f}mm；最大穿入 {r["penetration_mm"]:.3f}mm；非严格zero-shot/真实尺度认证。',font=small,fill='#ffd18a');writer.append_data(np.array(board));n+=1
                chapters.append(dict(clip=clip,label=label,start_s=start,end_s=n/20,source=str(path),source_sha256=sha(path)))
    with av.open(str(out)) as c:decoded=sum(1 for _ in c.decode(video=0))
    assert decoded==n;dump(ROOT/'baseline_successes.json',dict(chapters=chapters,frames=n,fps=20,sha256=sha(out),all_decoded=True,not_synchronized_time_warp=True,input_mesh_physics_sequential=True));print('SUCCESS_MOVIE',n,n/20,flush=True)

if __name__=='__main__':main()
