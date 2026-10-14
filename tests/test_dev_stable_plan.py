import numpy as np
import trimesh
import pytest
from scipy.spatial.transform import Rotation
from perception.dev_stable_plan import stable_geometry,grasp_candidates,section_contacts
from perception.dev_action_evidence import supported

def test_stable_pose_has_correct_planned_bottom_and_preserves_geometry():
    m=trimesh.creation.box([.06,.08,.10]);v=m.vertices.copy()
    stable,T,center,info=stable_geometry(m)
    assert np.array_equal(v,m.vertices)
    assert np.isclose(stable.vertices[:,2].min()+stable.extents[2]/2,0)
    assert np.isclose(m.volume,stable.volume)
    assert np.allclose(np.sort(m.extents),np.sort(stable.extents))
    assert np.isclose(np.linalg.det(T[:3,:3]),1)

def test_grasp_respects_hand_direction_width_and_clearance():
    m=trimesh.creation.box([.055,.07,.08]);direction=np.array([1.,0.,0.])
    options=grasp_candidates(m,direction)
    for g in options:
        assert .008<g['width_m']<.078
        assert abs(g['angle_deg'])<=30
        assert g['center'][2]-m.bounds[0,2]>=.018
        assert np.isclose(np.linalg.norm(np.subtract(*g['contacts'])),g['width_m'])

def test_thin_on_table_rejected_without_artificial_support():
    with pytest.raises(ValueError):grasp_candidates(trimesh.creation.box([.07,.14,.007]),[1,0,0])

def test_too_wide_is_not_rescaled_to_succeed():
    with pytest.raises(ValueError):grasp_candidates(trimesh.creation.box([.20,.20,.10]),[1,0,0])

def test_hull_extrema_equal_full_mesh_under_rigid_motion():
    m=trimesh.creation.icosphere(subdivisions=2,radius=.04);v=m.vertices;h=m.convex_hull.vertices
    for R in Rotation.random(20,random_state=0).as_matrix():
        assert np.allclose((v@R.T).min(0),(h@R.T).min(0),atol=1e-12)
        assert np.allclose((v@R.T).max(0),(h@R.T).max(0),atol=1e-12)

def test_motion_without_hand_or_hand_without_motion_not_action_support():
    assert not supported([dict(hand_near=False,residual_object_radii=3.)]*10)
    assert not supported([dict(hand_near=True,residual_object_radii=.01)]*10)
    assert not supported([dict(hand_near=True,residual_object_radii=.2)]*2)
    assert supported([dict(hand_near=True,residual_object_radii=.2)]*3)

def test_contact_audit_rejects_deep_penetration_despite_lift_pass():
    from perception.dev_contact_audit import evaluate
    rows=[dict(phase='hold',contact_force_matrix_w_N=[[2,0,0],[-2,0,0],[0,0,0]],contact_min_separation_m=[-.02,-.01,None],contact_counts=[2,2,0]),dict(phase='observe_clear',contact_force_matrix_w_N=[[0,0,0],[0,0,0],[0,0,1]],contact_min_separation_m=[None,None,0],contact_counts=[0,0,4])]
    assert not evaluate(rows,True)['physical_contact_qualified_success']
    rows[0]['contact_min_separation_m']=[-.0005,-.0005,None]
    assert evaluate(rows,True)['physical_contact_qualified_success']
    assert not evaluate(rows,False)['physical_contact_qualified_success']

def test_original_mesh_contacts_preserve_concave_waist():
    # A connected surface of revolution with wide ends and a narrow middle.
    profile=np.array([[.05,-.05],[.05,-.03],[.015,-.02],[.015,.02],[.05,.03],[.05,.05],[0,.05],[0,-.05]])
    mesh=trimesh.creation.revolve(profile,sections=32)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
    mesh.vertices[:,2]+=.05
    point=np.array([0.,0.,.05]);direction=np.array([1.,0.,0.])
    actual=section_contacts(mesh,direction,point);hull=section_contacts(mesh.convex_hull,direction,point)
    assert np.linalg.norm(actual[1]-actual[0])<.04
    assert np.linalg.norm(hull[1]-hull[0])>.09
def test_rgb_curve_preserves_endpoint_and_bounds_without_simulator_state():
    from perception.dev_demo_curve import bounded_curve
    import numpy as np
    p=np.column_stack([np.linspace(0,1,31),np.sin(np.linspace(0,np.pi,31))*.4,np.linspace(0,.2,31)])
    curve,t,factor=bounded_curve(p)
    assert curve.shape==(11,3)
    assert np.allclose(curve[0],0) and np.allclose(curve[-1],np.array([1,0,0])*factor)
    assert np.max(np.linalg.norm(curve,axis=1))<=.18+1e-12
    assert np.all(curve[:,2]==0) and np.all(np.diff(t)>0)

def test_rgb_curve_rejects_absent_transfer():
    import pytest,numpy as np
    from perception.dev_demo_curve import bounded_curve
    with pytest.raises(ValueError):bounded_curve(np.zeros((31,3)))

def test_environment_probe_does_not_change_control_targets():
    from perception.dev_perturb_plan import perturb,CONDITIONS
    case=dict(grasp={'center':[0,0,0]},motion={'trajectory':[1,2,3]},simulation=dict(initial_object_center_world_m=[.5,0,.05],planned_rest_center_world_m=[.5,0,.048],mass_kg=.1))
    result=perturb(case,CONDITIONS[0])
    assert result['simulation']['initial_object_center_world_m']==[.503,-.003,.05]
    assert result['simulation']['planned_rest_center_world_m']==[.5,0,.048]
    assert result['simulation']['mass_kg']==.12
    assert case['simulation']['mass_kg']==.1
    assert result['grasp']==case['grasp'] and result['motion']==case['motion']

def test_known_robot_geometry_screen_rejects_body_collision():
    import sys,pytest
    from pathlib import Path
    sys.path.insert(0,str(Path('tools/robot_collision_deps').resolve()))
    pytest.importorskip('fcl')
    import numpy as np,trimesh
    import importlib
    importlib.reload(trimesh.collision)  # Earlier tests imported trimesh before the project-local FCL path.
    from perception.dev_exact_grasp_plan import clear
    manager=trimesh.collision.CollisionManager();manager.add_object('prediction',trimesh.creation.box(extents=[.02]*3))
    part=trimesh.creation.box(extents=[.01]*3);g=dict(closing=[0,1,0],center=[0,0,0])
    ok,_=clear(manager,[part],np.array([0,0,.1]),g)
    assert ok
    part.apply_translation([0,0,.1]);ok,hit=clear(manager,[part],np.array([0,0,.1]),g)
    assert not ok and hit['robot_piece']==0
