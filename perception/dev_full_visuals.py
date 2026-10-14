"""Synchronized actual RGB, unchanged HaWoR predictions, and object mask videos."""
import json
from pathlib import Path
import cv2,numpy as np,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from perception.dev_full_episodes import ROOT,DEV,CLIPS
from perception.dev_identity_pipeline import FONT,sha,dump
from perception.mint_rgb_review import overlay

def main():
    out=ROOT/'visuals';out.mkdir(exist_ok=True);font=ImageFont.truetype(FONT,19);rows=[]
    for clip in CLIPS:
        c=DEV/clip;manifest=json.loads((c/'input/rgb_manifest.json').read_text());masks=np.load(c/'identity_tracks/track_00.npz')['masks'];hands=ROOT/'source'/clip/'hawor';count=0
        p=out/(clip+'_hand_object.mp4')
        if p.exists():raise ValueError('Do not overwrite visual evidence')
        with imageio.get_writer(p,fps=30,codec='libx264',macro_block_size=1) as video:
            for f,row in enumerate(manifest['frames']):
                im=Image.open(c/'input'/row['image']).convert('RGB');hp=hands/f'{f:06d}_predicted_mesh.npz';prediction=im
                if hp.exists():
                    z=np.load(hp);focal=float(z['focal_length']);K=np.array([[focal,0,480],[0,focal,480],[0,0,1.]])
                    prediction=overlay(im,z['vertices']+z['camera_translation'][:,None,:],z['faces'],K);count+=len(z['vertices'])
                arr=np.array(prediction.resize((640,640)));mask=cv2.resize(masks[f].astype(np.uint8),(640,640),interpolation=cv2.INTER_NEAREST);contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(arr,contours,-1,(0,255,130),2)
                board=Image.new('RGB',(1280,740),'#142231');board.paste(im.resize((640,640)),(0,50));board.paste(Image.fromarray(arr),(640,50));d=ImageDraw.Draw(board);d.text((10,10),f'{clip} / {row["source_time_seconds"]:.2f}s：左 原RGB；右 HaWoR手投影 + SAM2目标轮廓',font=font,fill='white');d.text((10,702),'同一帧，无真值；手投影与物体深度尚非经验证的共同米制坐标，轮廓接近不等于接触。',font=font,fill='#ffd18a');video.append_data(np.array(board))
                if f==len(manifest['frames'])//2:board.save(out/(clip+'_hand_object.jpg'),quality=93)
        rows.append(dict(clip=clip,frames=len(manifest['frames']),hand_instances=count,path=str(p),sha256=sha(p)));print('VISUAL',rows[-1],flush=True)
    dump(out/'report.json',dict(videos=rows,hand_model='unchanged pretrained HaWoR',gt_used=False,implementation_sha256=sha(__file__)))

if __name__=='__main__':main()
