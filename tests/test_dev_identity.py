import numpy as np
import pytest
from perception.dev_identity_tracks import pair_evidence,complete_link_groups,run
from perception.dev_identity_pipeline import CLIPS,ROOT,sha
import json

def sample(n=10):
    a=np.zeros((n,12,12),bool);a[:,2:6,2:6]=True;return a
def test_empty_tracks_are_not_identical():
    a=np.zeros((10,12,12),bool);assert not pair_evidence(a,a)['merge_supported']
def test_identical_nonempty_tracks_merge():
    a=sample();assert pair_evidence(a,a)['merge_supported']
def test_short_overlap_is_not_enough():
    a=sample(4);assert not pair_evidence(a,a)['merge_supported']
def test_disjoint_tracks_remain_separate():
    a=sample();b=np.roll(a,6,axis=2);assert not pair_evidence(a,b)['merge_supported']
def test_partial_component_not_same_whole():
    a=sample();b=a.copy();b[:,:,4:]=False;assert not pair_evidence(a,b)['merge_supported']
def test_complete_link_does_not_transitively_collapse():
    matrix=np.array([[1,1,0],[1,1,1],[0,1,1]],bool)
    assert complete_link_groups(matrix)==[[0,1],[2]]
def test_test_clip_rejected_before_loading_model():
    with pytest.raises(ValueError,match='Development allowlist'):run('003645')
def test_development_rgb_and_hand_links():
    for c in CLIPS:
        case=ROOT/c;m=json.loads((case/'input/rgb_manifest.json').read_text());link=json.loads((case/'hand_link.json').read_text())
        assert len(m['frames'])==150 and m['annotation_payloads_read'] is False
        assert link['rgb_manifest_sha256']==sha(case/'input/rgb_manifest.json')
        assert sha(link['hand_report'])==link['hand_report_sha256']
        for row in m['frames']:assert sha(case/'input'/row['image'])==row['input_sha256']

def test_display_empty_mask_not_invented():
    from perception.dev_identity_delivery import display_crop
    assert display_crop(np.zeros((352,352),bool),960,960) is None

def test_display_crop_square_without_changing_mask():
    from perception.dev_identity_delivery import display_crop
    mask=sample(1)[0];before=mask.copy()
    x0,y0,x1,y1=display_crop(mask,960,960)
    assert abs((x1-x0)-(y1-y0))<=1
    assert np.array_equal(before,mask)

def test_all_completed_tracks_and_hand_provenance():
    for clip in CLIPS:
        out=ROOT/clip/'identity_tracks';report=json.loads((out/'report.json').read_text())
        assert report['tracking_code_sha256']==sha('perception/dev_identity_tracks.py')
        assert report['rigid_objects_certified'] is None
        assert not report['contact_verified'] and not report['physical_execution_allowed']
        for track in report['tracks']:
            cache=out/f"track_{track['id']:02d}.npz"
            stamp=json.loads(cache.with_suffix('.json').read_text())
            assert sha(cache)==stamp['mask_npz_sha256']
            assert stamp['implementation_sha256']==report['tracking_code_sha256']
            masks=np.load(cache,allow_pickle=False)['masks']
            assert masks.shape==(150,352,352) and masks.dtype==bool
            assert int(masks.any((1,2)).sum())==track['nonempty_frames']
            for frame in track['frames']:
                if frame['hand_prediction_file']:
                    assert sha(frame['hand_prediction_file'])==frame['hand_prediction_sha256']

def test_delivery_does_not_certify_rigidity_or_contact():
    report=json.loads((ROOT/'summary.json').read_text())
    assert report['rgb_frames']==750 and report['candidate_regions']==18
    assert report['temporal_hypothesis_groups']==16
    assert report['rigid_objects_certified'] is None
    assert not report['contact_verified'] and not report['strict_unseen_certified']
    assert report['new_meshes']==report['new_robot_trials']==0
    audit=json.loads((ROOT/'verification.json').read_text())
    assert audit['video_count']==10 and audit['decoded_frames']==1500
    assert audit['all_local_links_exist']

def test_rgb_similarity_reconstructs_known_transform():
    from perception.dev_round1_depth import similarity,apply
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(4);a=rng.normal(size=(80,3));R=Rotation.from_rotvec([.1,.2,-.1]).as_matrix();b=a@R.T*1.07+[.2,-.1,.3]
    assert np.allclose(apply(similarity(a,b),a),b,atol=1e-10)

def test_rgb_camera_motion_does_not_invent_missing_matches():
    from perception.dev_round1_depth import robust_similarity
    T,report=robust_similarity(np.zeros((4,3)),np.zeros((4,3)))
    assert T is None and report['reason']=='insufficient_background_matches'

def test_rgb_camera_robust_fit_rejects_outliers():
    from perception.dev_round1_depth import robust_similarity,apply
    rng=np.random.default_rng(6);a=rng.normal(size=(100,3));a[:,2]+=3;b=a+[.1,.2,0];b[:20]=rng.normal(size=(20,3))*20
    T,report=robust_similarity(a,b)
    assert T is not None and report['inliers']>=80
    assert np.max(np.abs(apply(T,a[20:])-b[20:]))<1e-7

def test_support_plane_cannot_be_invented_from_few_points():
    from perception.dev_round1_cases import plane
    with pytest.raises(ValueError,match='insufficient_plane_points'):plane(np.zeros((10,3)))

def test_predicted_plane_basis_is_proper_rotation():
    from perception.dev_round1_cases import plane
    rng=np.random.default_rng(7);p=rng.normal(size=(500,3));p[:,2]=2
    R,report=plane(p)
    assert np.allclose(R.T@R,np.eye(3)) and np.isclose(np.linalg.det(R),1)
    assert report['fraction']>.99

def test_part_containment_requires_temporal_evidence():
    from perception.dev_round1_cases import containment_masks
    a=sample();b=np.ones(a.shape,bool)
    assert containment_masks(a,b)
    assert not containment_masks(a[:4],b[:4])

def test_new_controller_plans_without_simulator_object_feedback():
    from pathlib import Path
    source=Path('perception/isaac_demo_grasp.py').read_text()
    assert "op=np.r_[case['simulation']['planned_rest_center_world_m']" in source
    assert "delta=np.array(case['motion']['place_displacement_world_m'])" in source
    assert "if case.get('whole_object_proposal') is not True:raise" in source
    assert 'op=c.cube.data.root_pose_w[0].cpu().numpy();Ro=' not in source

def test_first_round_all_meshes_have_prediction_hashes():
    from perception.dev_round1 import ROOT as ROUND,validate
    entries=validate(ROUND/'inputs');report=json.loads((ROUND/'meshes_completed/report.json').read_text())
    from pathlib import Path
    assert len(entries)==len(report['results'])==16
    for e,r in zip(entries,report['results']):
        assert e['image']==r['source']['image'] and r['gt_used'] is False
        assert sha(ROUND/'meshes_completed'/Path(e['image']).stem/'mesh.ply')==r['mesh_sha256']

def test_whole_crop_does_not_change_author_model_input():
    from perception.dev_whole_resume import ROOT as WHOLE,prepared
    from PIL import Image
    entries=json.loads((WHOLE/'inputs/manifest.json').read_text())['entries']
    assert len(entries)==5
    for e in entries:
        original=Image.open(e['development']['original_rgba']).convert('RGBA')
        cropped=Image.open(WHOLE/'inputs'/e['image']).convert('RGBA')
        assert np.array_equal(prepared(original),prepared(cropped))

def test_depth_maps_have_only_matching_rgb_provenance():
    from perception.dev_round1 import ROOT as ROUND
    from perception.dev_round1_depth import FRAMES
    assert len(FRAMES)==31
    protocol=ROUND/'depth/protocol.json'
    for clip in CLIPS:
        for frame in FRAMES:
            p=ROUND/'depth'/clip/f'{frame:06d}.npz';stamp=json.loads(p.with_suffix('.json').read_text())
            assert sha(p)==stamp['npz_sha256'] and sha(protocol)==stamp['protocol_sha256']
            assert sha(ROOT/clip/'input'/f'{frame:06d}.png')==stamp['rgb_sha256']
