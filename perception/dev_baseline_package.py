"""Package the three nominal engineering successes, without weights or robot CAD."""
import json,zipfile,html
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFont
from perception.dev_success_round import ROOT
from perception.dev_full_episodes import ROOT as FULL
from perception.dev_identity_pipeline import FONT,sha,dump

def main():
    font=ImageFont.truetype(FONT,20);small=ImageFont.truetype(FONT,17);board=Image.new('RGB',(1600,3*440+65),'#142231');d=ImageDraw.Draw(board);d.text((15,10),'实际模型输入 RGB 抠图          →          模型生成三维形状          →          Isaac 真实物理抬升',font=font,fill='white');records=[]
    bundle=ROOT/'baseline_isaac_assets.zip'
    if bundle.exists():raise ValueError('Preserve released asset bundle')
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for i,clip in enumerate(['D01','D03','D04']):
            p=FULL/'physics_robot_repaired_v2'/clip;case=json.loads((p/'protocol.json').read_text())['case'];report=json.loads((p/'report.json').read_text());audit=json.loads((p/'contact_audit.json').read_text());assert audit['physical_contact_qualified_success'];mesh=next(Path(s['path']) for s in case['sources'] if s['path'].endswith('/mesh.ply'));folder=mesh.parent
            rgba=Image.open(folder/'input_rgba.png').convert('RGBA');bg=Image.new('RGBA',rgba.size,'#eeeeee');bg.alpha_composite(rgba);rgb=ImageOps.contain(bg.convert('RGB'),(370,340));preview=Image.open(folder/'preview.jpg').crop((496,45,944,493));geometry=ImageOps.contain(preview,(370,340));physics=ImageOps.contain(Image.open(p/'hold.png'),(810,375));y=65+i*440
            board.paste(rgb,(15+(370-rgb.width)//2,y+45));board.paste(geometry,(400+(370-geometry.width)//2,y+45));board.paste(physics,(785+(810-physics.width)//2,y+45));d.text((15,y),f'{clip} | 放置误差 {report["placement"]["final_xy_error_m"]*1000:.2f} mm | 最大接触穿入 {audit["max_grasp_phase_penetration_m"]*1000:.3f} mm',font=font,fill='white');d.text((15,y+399),'生成形状与真实形状尚未独立认证；虚拟稳定布置与学习尺度；不是严格未见物体或真实世界6D复现。',font=small,fill='#ffd18a')
            mapping={mesh:'model_raw.ply',Path(case['geometry']['path']):'planned_body_normalized.ply',p/'rgb_body_proxy.usda':'isaac_object.usda',p/'protocol.json':'trial_protocol.json',p/'report.json':'physics_report.json',p/'contact_audit.json':'contact_audit.json',p/'continuous.mp4':'complete_grasp.mp4',p/'six_stages.jpg':'six_stages.jpg',folder/'input_rgba.png':'model_rgb_input.png'}
            source_case=FULL/'curve_plan_v2'/clip/'case.json';mapping[source_case]='case.json';files=[]
            for source,name in mapping.items():archive.write(source,clip+'/'+name);files.append(dict(name=name,sha256=sha(source)))
            records.append(dict(clip=clip,files=files,placement_error_mm=report['placement']['final_xy_error_m']*1000,max_penetration_mm=audit['max_grasp_phase_penetration_m']*1000))
        explanation='''<!doctype html><meta charset="utf-8"><h1>三类 RGB 模型网格的 Isaac 工程 baseline</h1><p>每个目录的 isaac_object.usda 可作为对象资产导入 Isaac：米单位、Z向上、生成网格、动态刚体、碰撞、假设质量与摩擦均已保存。model_raw.ply 为模型原始任意尺度；planned_body_normalized.ply 的坐标按 case.json 中预测高度缩放后进入仿真，不能当作已测真实尺寸。</p><p>完整机器人场景需原项目 Franka + Robotiq 环境；本包不含机器人CAD、模型权重或训练数据。case.json 为来源记录，含原项目相对路径，不是脱离原项目即可单独运行的完整控制环境。</p><p>HaWoR → 通用任务检测/SAM2 → InstantMesh → MoGe2+背景运动 → 人手方向先验/几何抓点 → Isaac。无对象CAD、对象真值、附着或对象仿真位姿反馈控制。虚拟初始稳定摆放、平面化轨迹、质量摩擦假设仍存在；预训练重叠未知，严格zero-shot与真实世界接触/6D未认证；没有RL更新。</p><p>各目录有实际 RGB 输入、完整录像及独立接触验收。公开模型/数据仍受其上游许可约束，不承诺全链路商用许可。</p>'''
        archive.writestr('index.html',explanation);archive.writestr('manifest.json',json.dumps(records,indent=2))
    board.save(ROOT/'baseline_three_shapes.jpg',quality=94);dump(ROOT/'baseline_asset_package.json',dict(records=records,zip_sha256=sha(bundle),image_sha256=sha(ROOT/'baseline_three_shapes.jpg'),implementation_sha256=sha(__file__),weights_not_included=True,robot_CAD_not_included=True));print('PACKAGED',bundle,flush=True)

if __name__=='__main__':main()
