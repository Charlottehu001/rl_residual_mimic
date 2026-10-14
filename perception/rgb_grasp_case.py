"""An explicit task-level body grasp from RGB-derived geometry and active-hand direction.

This is not faithful replay of human handle contacts; simulation size is an assumption.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from perception.cup_body_proxy import CASE,DEST as BODY,frustum_mesh,camera_geometry
from perception.pinch_diagnostics import ROOT,digest

OUT=CASE/'grasp_case_v1'


def checked_rgb_path(relative,expected_sha,root=ROOT):
    path=root/relative
    allowed=(root/'artifacts/rgb_only').resolve()
    if path.is_symlink() or not path.resolve().is_relative_to(allowed):
        raise ValueError('Only RGB-derived artifacts are allowed in the new simulator entry')
    if not path.is_file() or digest(path)!=expected_sha:
        raise ValueError('Artifact missing or changed')
    return path


def validate_case(path):
    r=json.loads(Path(path).read_text())
    if r.get('protocol')!='RGB_TO_ISAAC_BODY_PROXY_V1' or r.get('gt_inputs_used') is not False:
        raise ValueError('Requires audited RGB-derived case')
    checked_rgb_path(r['geometry']['path'],r['geometry']['sha256'])
    for source in r['sources']:
        p=checked_rgb_path(source['path'],source['sha256'])
        if source.get('report'):
            if json.loads(p.read_text()).get('gt_inputs_used') is not False:
                raise ValueError('Non-RGB source report')
    if r['simulation']['physical_size_measured'] is not False:
        raise ValueError('This prototype must disclose its assumed scale')
    return r


def main():
    if OUT.exists():raise ValueError('Refusing overwrite')
    OUT.mkdir()
    pose_dir=CASE/'pose_sequence_v1';pr=json.loads((pose_dir/'report.json').read_text())
    br=json.loads((BODY/'report.json').read_text());assert pr['gt_inputs_used'] is False and br['gt_inputs_used'] is False
    with np.load(pose_dir/'000049_prediction.npz') as z:
        h=z['hand_vertices_object'].copy();hand_camera=z['hand_vertices_camera'][0].copy()
        K=z['K'].copy();t=z['object_translation_camera'].copy()
    rb,rt=br['best_fit']['parameters'][:2];mesh=frustum_mesh(rb,rt)
    nearest,dist,tri=trimesh.proximity.closest_point_naive(mesh,h)
    hand_radius=float(np.sqrt(np.mean(np.sum((h-h.mean(0))**2,axis=1))))
    tip_ids=[744,320];tips=h[tip_ids];direction=tips[1]-tips[0];direction[2]=0
    if np.linalg.norm(direction)<1e-5:raise ValueError('Human closing direction is degenerate; do not invent it')
    closing=direction/np.linalg.norm(direction)
    raw_height=float(tips[:,2].mean());height=float(np.clip(raw_height,-.2,.2))
    radius=rb+(rt-rb)*(height+.5)
    center=np.array([0.,0.,height]);contacts=np.array([center-radius*closing,center+radius*closing])
    approach=np.array([0.,0.,-1.]);R=np.column_stack((np.cross(closing,approach),closing,approach))
    assert np.allclose(R.T@R,np.eye(3)) and np.linalg.det(R)>0
    assumed_height=.10
    mesh.export(OUT/'body_proxy_normalized.ply')
    np.savez_compressed(OUT/'mapping.npz',human_vertices_object=h,human_tips_object=tips,
        human_nearest_body_points=nearest[tip_ids],human_distance_body=dist[tip_ids],
        robot_contacts_object=contacts,robot_center_object=center,robot_rotation_object=R)
    uncertainty=[]
    q=pr['frames'][49]['projection_parameters'];p=[rb,rt,*q]
    cam_radius=float(np.sqrt(np.mean(np.sum((hand_camera-hand_camera.mean(0))**2,axis=1))))
    for delta in [-.5,0,.5]:
        vv,ff,rr,tt,ss=camera_geometry(p,float(t[2]+delta*cam_radius),K)
        mm=trimesh.Trimesh(vv,ff,process=False)
        near,dd,_=trimesh.proximity.closest_point_naive(mm,hand_camera[tip_ids])
        uncertainty.append({'object_depth_offset_hand_radii':delta,'fingertip_gap_hand_radii':(dd/cam_radius).tolist()})
    def source(path,report=False):return {'path':str(path.relative_to(ROOT)),'sha256':digest(path),'report':report}
    result={'protocol':'RGB_TO_ISAAC_BODY_PROXY_V1','gt_inputs_used':False,'network_finetuned':False,
        'target_geometry_optimization':True,'human_reference_frame':49,'case':'hot3d_clip-001949',
        'geometry':{'path':str((OUT/'body_proxy_normalized.ply').relative_to(ROOT)),
                    'sha256':digest(OUT/'body_proxy_normalized.ply'),'type':'RGB-mask-fitted circular solid body proxy; not mug CAD',
                    'bottom_radius_per_height':rb,'top_radius_per_height':rt},
        'sources':[source(BODY/'report.json',True),source(pose_dir/'report.json',True),source(pose_dir/'000049_prediction.npz')],
        'contact_diagnostics':{'definition':'Nearest predicted hand-to-proxy surface distances, not contact truth',
            'hand_radius_in_object_units':hand_radius,'tip_gaps_hand_radii':(dist[tip_ids]/hand_radius).tolist(),
            'minimum_hand_surface_gap_radii':float(dist.min()/hand_radius),
            'near_vertices_at_threshold_radii':{str(x):int(np.count_nonzero(dist<x*hand_radius)) for x in [.1,.2,.3]},
            'depth_sensitivity_same_projection':uncertainty},
        'adaptation':{'mode':'Task-level body grasp; NOT exact human handle contact replay or full human trajectory retargeting',
            'closing_direction':'Thumb-index vector projected onto object horizontal plane',
            'contact_height':'Mean thumb/index local height, restricted to central40% of body to leave table/rim clearance',
            'raw_human_height':raw_height,'adapted_height':height,
            'approach':'Robot top-down tabletop rule, not copied human wrist orientation',
            'robot_contact_points':'Opposed points on fitted body at adapted height; distinct from nearest human surface points'},
        'grasp':{'center_object_height_units':center.tolist(),'contacts_object_height_units':contacts.tolist(),
                 'rotation_object_from_hand':R.tolist(),'opening_m':float(min(.085,2*radius*assumed_height+.020)),
                 'body_width_at_grasp_m':float(2*radius*assumed_height),'close_command_m':0.},
        'simulation':{'assumed_object_height_m':assumed_height,'physical_size_measured':False,
            'initial_object_center_world_m':[.50,0.,assumed_height/2+.02],
            'initial_object_rotation_wxyz':[1.,0.,0.,0.],'mass_kg':.10,'static_friction':.9,'dynamic_friction':.7,
            'parameters_measured_from_real_object':False,'world_placement':'Chosen virtual tabletop placement; not recovered dataset world pose',
            'feedback':'Controller may use robot state and object pose after settling to place object-relative goal; disclose as privileged simulator placement feedback, not RGB pose accuracy.'},
        'predeclared_acceptance':{'hold_min_object_bottom_m':.04,'hold_max_relative_drift_m':.015,
            'after_release_max_bottom_m':.015,'release_min_drop_m':.04,'release_min_pad_gap_extra_m':.005,
            'single_trial_only':True,'requires_visible_release_and_no_attachment':True},
        'not_established':['real-world physical scale','complete mug/handle geometry','true human contacts','unique yaw','accurate source-video world trajectory','robust repeated grasping'],
        'residual_enabled':False}
    path=OUT/'case.json';path.write_text(json.dumps(result,indent=2,allow_nan=False));validate_case(path)
    render_mapping(h,mesh,tips,nearest[tip_ids],contacts,center,R,result)
    print('RGB_GRASP_CASE_READY',json.dumps({'tip_gap_hand_radii':result['contact_diagnostics']['tip_gaps_hand_radii'],
        'grasp':result['grasp'],'adaptation':result['adaptation']}),flush=True)


def render_mapping(h,mesh,tips,nearest,contacts,center,R,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image,ImageDraw,ImageFont
    from perception.cup_body_proxy import FONT
    fig=plt.figure(figsize=(15,6),dpi=100)
    for j,view in enumerate([(25,-65),(15,20)]):
        ax=fig.add_subplot(1,2,j+1,projection='3d');ax.add_collection3d(Poly3DCollection(mesh.triangles,facecolor='#65b9eb',alpha=.5,edgecolor='#345e78',linewidth=.15))
        ax.scatter(*h.T,s=1,c='#ed984b',alpha=.5)
        for p,n in zip(tips,nearest):ax.plot(*np.stack([p,n]).T,color='#be7217',lw=2);ax.scatter(*n,color='#e9b423',s=55)
        ax.plot(*contacts.T,color='#208949',lw=4);ax.scatter(*contacts.T,color='#208949',s=75)
        ax.quiver(*(center+[0,0,.7]),0,0,-.55,color='red',linewidth=3)
        ax.set(xlim=(-1.1,.65),ylim=(-1.,.65),zlim=(-.65,1.));ax.set_box_aspect((1.75,1.65,1.65));ax.view_init(elev=view[0],azim=view[1]);ax.set_axis_off()
        ax.set_title('Predicted hand + fitted body; green = ADAPTED robot grasp',fontsize=12)
    fig.tight_layout();fig.canvas.draw();arr=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy();plt.close(fig)
    board=Image.new('RGB',(1500,840),'#14202e');board.paste(Image.fromarray(arr),(0,100));d=ImageDraw.Draw(board);font=ImageFont.truetype(FONT,23)
    d.text((15,15),'从人手线索到夹爪目标：人抓杯把 → 机器人改为夹杯身',font=font,fill='white')
    d.text((15,52),'橙：预测手；蓝：杯身近似；黄：离手指最近的杯身位置；绿：机器人拟抓点；红：接近方向',font=font,fill='white')
    d.text((15,720),'这不是精确接触复现。绿色两点由杯身几何和预测捏合方向计算，采用从上向下接近。',font=font,fill='#ffbd66')
    d.text((15,761),f'仿真暂设杯身高10厘米（非实测）；拟抓宽度 {report["grasp"]["body_width_at_grasp_m"]*100:.2f}厘米。',font=font,fill='white')
    d.text((15,802),'只有下一步真实物理抓取才能检查这组目标是否可执行；此图不证明抓取成功。',font=font,fill='white')
    board.save(OUT/'mapping.png')


if __name__=='__main__':main()
