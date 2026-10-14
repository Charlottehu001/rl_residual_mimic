"""Side-by-side actual physics, equal simulation time, no retiming or fake motion."""
import json
from pathlib import Path
import av,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont,ImageOps
import numpy as np
from perception.dev_success_round import ROOT
from perception.dev_full_episodes import ROOT as FULL
from perception.dev_identity_pipeline import FONT,dump,sha

def main():
    out=ROOT/'baseline_three_parallel.mp4'
    if out.exists():raise ValueError('Preserve released comparison video')
    sources=[];containers=[];generators=[];last=[None]*3;ended=[False]*3;counts=[0]*3
    for clip in ['D01','D03','D04']:
        p=FULL/'physics_robot_repaired_v2'/clip;a=json.loads((p/'contact_audit.json').read_text());assert a['physical_contact_qualified_success'];path=p/'continuous.mp4';c=av.open(str(path));assert float(c.streams.video[0].average_rate)==20;containers.append(c);generators.append(c.decode(video=0));sources.append(dict(clip=clip,path=str(path),sha256=sha(path)))
    font=ImageFont.truetype(FONT,24);small=ImageFont.truetype(FONT,20);frames=0
    with imageio.get_writer(out,fps=20,codec='libx264',macro_block_size=1,ffmpeg_params=['-threads','2']) as writer:
        while True:
            new=False
            for j,g in enumerate(generators):
                if ended[j]:continue
                try:last[j]=next(g).to_image();counts[j]+=1;new=True
                except StopIteration:ended[j]=True
            if not new:break
            board=Image.new('RGB',(1920,530),'#132333');d=ImageDraw.Draw(board)
            for j,label in enumerate(['D01：细柄双端物体','D03：瓶状物体','D04：带把容器']):
                d.text((j*640+15,10),label+('（已结束，保持末帧）' if ended[j] else ''),font=font,fill='white');im=ImageOps.contain(last[j],(640,380));board.paste(im,(j*640+(640-im.width)//2,55))
            d.text((20,443),f'同一仿真时间 {frames/20:.2f} 秒 | 实际物理录像，未加速、未跳帧；D03多一个机器人到位阶段。',font=small,fill='white')
            d.text((20,481),'RGB模型网格 + 人手方向/预测位移 → 无附着抓放；虚拟初始摆放，非真实世界6D或严格未见物体认证。',font=small,fill='#ffd18a')
            writer.append_data(np.asarray(board));frames+=1
    for c in containers:c.close()
    with av.open(str(out)) as c:decoded=sum(1 for _ in c.decode(video=0))
    assert decoded==frames==max(counts)
    dump(ROOT/'baseline_three_parallel.json',dict(sources=sources,input_frames=counts,output_frames=frames,fps=20,equal_simulation_time=True,finished_sources_hold_last_frame=True,time_warping=False,sha256=sha(out),implementation_sha256=sha(__file__)));print('PARALLEL_VIDEO',frames,flush=True)

if __name__=='__main__':main()
