"""Replace only the hand source in the frozen cylinder task-level mapping."""
import copy,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from perception.handflow_baseline import ROOT,sha,dump
from perception.handflow_review import overlay
from perception.rgb_grasp_case import validate_case

BASE=ROOT/'artifacts/rgb_only/contact_cylinder_v1'
OUT=ROOT/'artifacts/rgb_only/handflow_grasp_v1'

def main():
    OUT.mkdir(exist_ok=False)
    parent=BASE/'baseline_case_v1'
    old=json.loads((parent/'case.json').read_text())
    mapping=np.load(parent/'mapping.npz',allow_pickle=False)
    source=ROOT/'artifacts/rgb_only/handflow_baseline_v1'
    lock=json.loads((source/'prediction_lock.json').read_text())
    assert sha(source/'predictions.npz')==lock['predictions_sha256']
    pred=np.load(source/'predictions.npz',allow_pickle=False);hand=pred['vertices'][75]
    K=mapping['K'];intr=np.load(source/'intrinsics.npy')
    assert np.allclose([K[0,0],K[1,1],K[0,2],K[1,2]],intr)
    ratio=float(np.median(hand[:,2])/np.median(mapping['hand_camera'][:,2]))
    # Same prior mapping rule: proxy depth follows predicted hand depth. No refit.
    R=mapping['object_rotation'];t=mapping['object_translation']*ratio
    scale=float(mapping['object_scale'])*ratio
    local=(hand-t)@R/scale;tips=local[[745,317]]
    closing=tips[1]-tips[0];closing[2]=0
    if np.linalg.norm(closing)<1e-5:raise ValueError('Degenerate predicted pinch direction')
    closing/=np.linalg.norm(closing)
    raw_height=float(tips[:,2].mean());height=float(np.clip(raw_height,-.2,.2))
    center=np.array([0.,0.,height]);radius=old['geometry']['bottom_radius_per_height']
    contacts=np.array([center-radius*closing,center+radius*closing]);approach=np.array([0.,0.,-1.])
    rotation=np.column_stack([np.cross(closing,approach),closing,approach])
    assert np.allclose(rotation.T@rotation,np.eye(3)) and np.linalg.det(rotation)>0
    case=copy.deepcopy(old);case['case']='cylinder_handflow_task_adaptation'
    case['grasp'].update(center_object_height_units=center.tolist(),contacts_object_height_units=contacts.tolist(),rotation_object_from_hand=rotation.tolist())
    case['contact_diagnostics']={'true_contacts_verified':False,'note':'No inherited HaWoR contact distances; same task-level body grasp rules'}
    case['adaptation'].update(hand_model='HandFlow',raw_height_object_units=raw_height,adapted_height_object_units=height,
        parent_case_sha256=sha(parent/'case.json'),depth_anchor_ratio_to_parent=ratio,
        explicit_limit='Body grasp heuristic absorbs uncertain hand depth/height; successful execution would not establish pose accuracy')
    paths=[parent/'case.json',parent/'mapping.npz',source/'predictions.npz',source/'prediction_lock.json',source/'protocol.json',BASE/'input/000075.png']
    case['sources']=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in paths]
    dump(OUT/'case.json',case);validate_case(OUT/'case.json')
    np.savez_compressed(OUT/'mapping.npz',hand_camera=hand,hand_object=local,object_rotation=R,object_translation=t,object_scale=scale,human_tips_object=tips,robot_contacts_object=contacts,K=K)
    old_direction=np.array(old['grasp']['rotation_object_from_hand'])[:,1]
    angle=float(np.degrees(np.arccos(np.clip(np.dot(closing,old_direction),-1,1))))
    report=dict(frame=75,hand_model='HandFlow',geometry_unchanged=case['geometry']==old['geometry'],simulation_unchanged=case['simulation']==old['simulation'],
        grip_axis_angle_difference_deg=min(angle,180-angle),height_change_mm=(height-old['grasp']['center_object_height_units'][2])*100,
        raw_height_object_units=raw_height,limited_height_object_units=height,gt_used=False,contact_accuracy_verified=False)
    dump(OUT/'mapping_report.json',report)
    im=Image.open(BASE/'input/000075.png').convert('RGB');pic=overlay(im,hand,pred['faces'],intr)[0]
    d=ImageDraw.Draw(pic);camera_contacts=contacts@R.T*scale+t
    uv=camera_contacts[:,:2]/camera_contacts[:,2:]*intr[:2]+intr[2:]
    for x,y in uv:d.ellipse((x-10,y-10,x+10,y+10),fill='lime')
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',24)
    board=Image.new('RGB',(1408,1530),'#142331');board.paste(pic,(0,100));bd=ImageDraw.Draw(board)
    bd.text((15,10),'HandFlow → 原圆柱抓取规则：绿点是机器人目标，不是预测真实接触',font=font)
    bd.text((15,50),f'夹持轴变化 {report["grip_axis_angle_difference_deg"]:.1f}度；高度变化 {report["height_change_mm"]:.1f}mm（仿真假设尺度）',font=font)
    board.thumbnail((1000,1100));board.save(OUT/'mapping.jpg',quality=95)
    print(json.dumps(report))

def midbody_case(case):
    """Post-failure height rule; preserve the predicted closing direction."""
    result=copy.deepcopy(case)
    result['case']='handflow_cylinder_midbody_recovery'
    result['grasp']['center_object_height_units'][2]=0
    for contact in result['grasp']['contacts_object_height_units']:
        contact[2]=0
    result['adaptation']['recovery']='Only grasp height changed to cylinder mid-body z=0; retain HandFlow closing direction, geometry, controller and physics. Post-failure engineering adaptation, not blind comparison.'
    return result

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--midbody',action='store_true')
    args=parser.parse_args()
    if args.midbody:
        result=midbody_case(json.loads((OUT/'case.json').read_text()))
        target=OUT/'case_midbody.json'
        if target.exists():
            assert json.loads(target.read_text())==result, 'Existing case differs; refusing overwrite'
        else:dump(target,result)
        validate_case(target)
    else:main()
