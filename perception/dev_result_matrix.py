"""Render every predeclared final-suite condition; pending is never success."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from perception.dev_success_round import ROOT
from perception.dev_full_episodes import ROOT as FULL
from perception.dev_identity_pipeline import FONT,dump,sha

CONDITIONS=[('基准条件','physics_robot_repaired_v2',''),('初位 +3/−3mm；质量×1.2','physics_perturb_v2','_plus'),('初位 −3/+3mm；质量×0.8','physics_perturb_v2','_minus'),('质量×2；物体摩擦参数×0.5','physics_load_friction_v1','_load_friction')]

def collect():
    rows=[]
    for label,folder,suffix in CONDITIONS:
        for clip in ['D01','D03','D04']:
            p=FULL/folder/(clip+suffix);report=p/'report.json';audit=p/'contact_audit.json'
            row=dict(identity=clip,condition=label,trial=str(p),status='pending',placement_mm=None,penetration_mm=None)
            if report.exists() and audit.exists():
                r=json.loads(report.read_text());a=json.loads(audit.read_text());row.update(status='pass' if a['physical_contact_qualified_success'] else 'not_passed',placement_mm=r['placement']['final_xy_error_m']*1000,penetration_mm=a['max_grasp_phase_penetration_m']*1000,report_sha256=sha(report),audit_sha256=sha(audit))
            else:
                batch=p.parent/'batch.json'
                if batch.exists():
                    for item in json.loads(batch.read_text())['cases']:
                        if item['clip']==clip+suffix and item.get('executed'):
                            row['status']='incomplete'
            rows.append(row)
    return rows

def main():
    rows=collect();image=Image.new('RGB',(1600,760),'#132333');d=ImageDraw.Draw(image);font=ImageFont.truetype(FONT,24);small=ImageFont.truetype(FONT,20);big=ImageFont.truetype(FONT,32)
    d.text((25,20),'三个开发外形 × 四个固定物理条件',font=big,fill='white')
    d.text((25,75),'模型和控制参数不变；环境扰动不传入控制。每格要求完整抓放及独立接触验收。',font=font,fill='#c3d8e8')
    for j,clip in enumerate(['D01：细柄双端物体','D03：瓶状物体','D04：带把容器']):d.text((475+365*j,130),clip,font=small,fill='white')
    for i,(label,_,_) in enumerate(CONDITIONS):
        y=180+i*122;d.text((20,y+20),label,font=small,fill='white')
        for j in range(3):
            r=rows[i*3+j];x=460+j*365;color={'pass':'#234f40','not_passed':'#693739','incomplete':'#604933','pending':'#344558'}[r['status']];d.rounded_rectangle((x,y,x+350,y+110),10,fill=color)
            title={'pass':'通过','not_passed':'未通过','incomplete':'未完整结束','pending':'尚无完成结果'}[r['status']];d.text((x+15,y+7),title,font=font,fill='white')
            if r['placement_mm'] is not None:
                d.text((x+15,y+44),f'虚拟目标误差 {r["placement_mm"]:.2f} mm',font=small,fill='white');d.text((x+15,y+75),f'最大指接触穿入 {r["penetration_mm"]:.3f} mm',font=small,fill='white')
    d.text((20,685),'这是开发工程实验，不是统计泛化率、真实形状精度或严格未见物体认证；早期开发试验仍完整保留。',font=small,fill='#ffd18a')
    image.save(ROOT/'baseline_result_matrix.jpg',quality=94);dump(ROOT/'baseline_result_matrix.json',dict(conditions=rows,passes=sum(r['status']=='pass' for r in rows),planned=len(rows),strict_zero_shot_certified=False,implementation_sha256=sha(__file__)))

if __name__=='__main__':main()
