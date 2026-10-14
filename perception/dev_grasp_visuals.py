"""Show RGB-to-grasp hypotheses explicitly, without claiming true contact alignment."""
import json
from pathlib import Path
import cv2,numpy as np,trimesh
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.dev_full_episodes import ROOT,DEV
from perception.dev_identity_pipeline import FONT,sha,dump
from perception.grasp_shape_projection import project
from perception.mint_rgb_review import overlay

def main():
    plan=ROOT/'exact_plan_v1';out=ROOT/'visuals';font=ImageFont.truetype(FONT,19);rows=[]
    for r in json.loads((plan/'summary.json').read_text())['results']:
        if not r['ready']:continue
        clip=r['clip'];case=json.loads((plan/clip/'case.json').read_text());z=np.load(plan/clip/'mapping.npz');f=case['human_reference_frame'];rgb=Image.open(DEV/clip/'input'/f'{f:06d}.png').convert('RGB');hz=np.load(ROOT/'source'/clip/'hawor'/f'{f:06d}_predicted_mesh.npz');focal=float(hz['focal_length']);K=np.array([[focal,0,480],[0,focal,480],[0,0,1.]]);im=np.array(overlay(rgb,hz['vertices']+hz['camera_translation'][:,None,:],hz['faces'],K))
        mesh=trimesh.load(case['geometry']['path'],process=False);h=case['simulation']['assumed_object_height_m'];mesh.vertices*=h
        def pixels(v):
            T=z['stable_transform'];canonical=(v+z['stable_center']-T[:3,3])@T[:3,:3]/float(z['predicted_mesh_uniform_scale'])
            return (project(canonical,z['anchor_projection_parameters'])*float(z['anchor_crop_size'])/128+z['anchor_crop_low'])*960/512
        uv=pixels(mesh.vertices);silhouette=np.zeros((960,960),np.uint8)
        for tri in np.round(uv[mesh.faces]).astype(np.int32):cv2.fillConvexPoly(silhouette,np.clip(tri,-100000,100000),1)
        mask=cv2.resize(np.load(DEV/clip/'identity_tracks/track_00.npz')['masks'][f].astype(np.uint8),(960,960),interpolation=cv2.INTER_NEAREST)
        for m,color in [(mask,(0,255,140)),(silhouette,(255,165,40))]:
            contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(im,contours,-1,color,2)
        tips=pixels(z['robot_contacts_m']);cv2.line(im,tuple(tips[0].astype(int)),tuple(tips[1].astype(int)),(255,80,120),3)
        for q in tips:cv2.circle(im,tuple(q.astype(int)),7,(255,80,120),-1)
        board=Image.new('RGB',(1440,910),'#142231');d=ImageDraw.Draw(board);board.paste(rgb.resize((660,660)),(15,60));board.paste(Image.fromarray(im).resize((660,660)),(745,60));g=r['grasp_candidates'][r['chosen_grasp']]
        d.text((15,10),f'{clip} / RGB帧{f}：人手方向先验 + 生成网格 → 机器人可行夹持约束',font=font,fill='white');d.text((15,745),f'候选夹宽 {g["width_m"]*1000:.1f}mm；相对预测手方向偏转 {g["angle_deg"]}°；绿色=目标掩码；橙色=网格独立投影',font=font,fill='white');d.text((15,785),'青色=HaWoR原相机假设下的手；粉色=网格截面抓点投影，不是人类真实接触点。',font=font,fill='#ffd18a');d.text((15,825),'未校准共同米制坐标：手仅提供方向先验；方向可为机器人可行性调整，不能据二维接近认证3D接触。',font=font,fill='#ffd18a');d.text((15,865),'仿真接触力/深度在执行后独立评分，不反过来调整本图或机器人控制目标。',font=font,fill='#ffd18a');p=out/(clip+'_grasp_mapping.jpg');board.save(p,quality=94);rows.append(dict(clip=clip,path=str(p),sha256=sha(p),anchor=f,hand_direction_deviation_deg=g['angle_deg'],real_contact_certified=False))
    dump(out/'grasp_mapping_report.json',dict(rows=rows,implementation_sha256=sha(__file__),gt_used=False))

if __name__=='__main__':main()
