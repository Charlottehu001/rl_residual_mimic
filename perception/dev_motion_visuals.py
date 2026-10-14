"""RGB depth/trajectory visual evidence; never connect disconnected camera segments."""
import json
from pathlib import Path
import cv2,numpy as np,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from perception.dev_full_episodes import ROOT,DEV,CLIPS
from perception.dev_identity_pipeline import FONT,sha,dump

def main():
    base=ROOT/'depth_motion';out=ROOT/'visuals';out.mkdir(exist_ok=True);font=ImageFont.truetype(FONT,18);rows=[]
    for clip in CLIPS:
        motion=json.loads((base/'motion'/(clip+'.json')).read_text());mask=np.load(DEV/clip/'identity_tracks/track_00.npz')['masks'];p=out/(clip+'_rgb_depth_motion_v2.mp4')
        if p.exists():raise ValueError('Preserve old visual')
        with imageio.get_writer(p,fps=6,codec='libx264',macro_block_size=1) as writer:
            for row in motion['frames']:
                f=row['frame'];im=np.array(Image.open(DEV/clip/'input'/f'{f:06d}.png').convert('RGB').resize((512,512)));m=cv2.resize(mask[f].astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST);contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(im,contours,-1,(0,255,140),2)
                z=np.load(base/'depth'/clip/f'{f:06d}.npz');depth=z['depth'];valid=z['mask']&np.isfinite(depth);lo,hi=np.quantile(depth[valid],[.02,.98]);gray=np.clip((np.nan_to_num(depth,nan=lo,posinf=hi)-lo)/max(hi-lo,1e-6),0,1);color=cv2.cvtColor(cv2.applyColorMap((gray*255).astype(np.uint8),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB);color[~valid]=0
                all_segment=[r for r in motion['frames'] if r['segment']==row['segment'] and r['objects'] and r['objects'][0]['valid']];xyz=np.array([r['objects'][0]['visible_surface_center_reference'] for r in all_segment]).reshape(-1,3)
                if len(xyz):xyz-=xyz[0]
                xy=xyz[:,:2];extent=max(.01,float(np.abs(xy).max())) if len(xy) else .01;uv=xy/extent*160+[1240,325]
                board=Image.new('RGB',(1440,670),'#142231');d=ImageDraw.Draw(board);board.paste(Image.fromarray(im),(5,70));board.paste(Image.fromarray(color),(525,70));d.text((10,10),f'{clip} / frame {f}：RGB目标 → MoGe2深度 → 去除背景相机运动后的可见表面位移',font=font,fill='white');d.text((10,43),'预测目标轮廓',font=font,fill='white');d.text((530,43),'预测深度（逐帧色阶，不是真实米制验证）',font=font,fill='white');d.text((1050,75),f'相机连续段 {row["segment"]+1}/{motion["segments"]}',font=font,fill='white')
                if len(uv)>1:d.line([tuple(q) for q in uv],fill='#668a99',width=2)
                if not len(uv):d.text((1050,300),'本段无有效目标深度',font=font,fill='#ffd18a')
                seen=[i for i,r in enumerate(all_segment) if r['frame']<=f]
                if len(seen)>1:d.line([tuple(q) for q in uv[seen]],fill='#63e5bd',width=3)
                if seen:
                    x,y=uv[seen[-1]];d.ellipse((x-5,y-5,x+5,y+5),fill='#ffcf6a')
                d.text((1050,535),f'XY范围 ±{extent:.2f} 预测米',font=font,fill='white');d.text((10,605),'每个相机连续段独立原点，断段不拼接；此处是可见表面中心，不是刚体完整6D位姿或真实接触。',font=font,fill='#ffd18a');d.text((10,635),'同一RGB的学习深度；鱼眼未校正；没有相机标定、CAD或对象真值。',font=font,fill='#ffd18a');writer.append_data(np.array(board))
        rows.append(dict(clip=clip,path=str(p),frames=len(motion['frames']),sha256=sha(p),disconnected_segments_not_joined=True));print('MOTION_VISUAL',clip,flush=True)
    dump(out/'motion_report.json',dict(videos=rows,implementation_sha256=sha(__file__)))

if __name__=='__main__':main()
