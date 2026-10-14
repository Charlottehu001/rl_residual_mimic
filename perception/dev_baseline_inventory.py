"""Count actual inference outputs, repetitions and source evidence without inflation."""
import json,importlib.metadata as metadata,sys,subprocess
from pathlib import Path
from perception.dev_success_round import ROOT
from perception.dev_full_episodes import ROOT as FULL
from perception.dev_identity_pipeline import sha,dump

def main():
    mesh_rows=[]
    for root in [ROOT/'reconstruction',ROOT/'visibility_mesh_v1',ROOT/'reference_mesh_v1',FULL/'reference_mesh_v1']:
        p=root/'meshes_completed/report.json'
        if not p.exists():continue
        for r in json.loads(p.read_text())['results']:
            mesh_rows.append(dict(branch=str(root),clip=r['source']['development']['clip'],source_frame=r['source']['source']['frame'],input_sha256=r['source']['sha256'],mesh_sha256=r['mesh_sha256'],vertices=r['vertices'],faces=r['faces'],network_training=False))
    depth=[]
    for root in [ROOT/'reconstruction/depth',FULL/'depth_motion/depth']:
        for p in root.glob('*/*.npz'):
            stamp=json.loads(p.with_suffix('.json').read_text());assert sha(p)==stamp['npz_sha256'];depth.append(dict(path=str(p),rgb_sha256=stamp['rgb_sha256'],npz_sha256=stamp['npz_sha256']))
    frames=[];hands=[]
    for root in [ROOT,FULL]:
        for p in sorted((root/'source').glob('*/input/rgb_manifest.json')):
            r=json.loads(p.read_text());frames.extend(r['frames']);hp=p.parent.parent/'hawor/report.json';h=json.loads(hp.read_text());hands.append(dict(path=str(hp),rgb_frames=len(r['frames']),prediction_npz_files=len(list(hp.parent.glob('*_predicted_mesh.npz'))),report_sha256=sha(hp)))
    packages={}
    for p in ['torch','transformers','trimesh','numpy','av','pyrender','imageio','isaacsim','isaaclab']:
        try:packages[p]=metadata.version(p)
        except metadata.PackageNotFoundError:packages[p]=None
    repeated={}
    for m in mesh_rows:repeated.setdefault(m['mesh_sha256'],[]).append(dict(branch=m['branch'],clip=m['clip']))
    files=list(Path('perception').glob('dev_*.py'))+[Path('perception/isaac_demo_grasp.py'),Path('perception/replay_rgb_baseline.py'),Path('franka_robotiq_env/isaac_ros2_control.py'),Path('tests/test_dev_stable_plan.py'),Path('tests/test_baseline_replay.py')]
    report=dict(rgb_records=len(frames),unique_rgb_file_hashes=len(set(r['input_sha256'] for r in frames)),hand_runs=hands,mesh_inference_runs=len(mesh_rows),unique_mesh_file_hashes=len(repeated),meshes=mesh_rows,identical_mesh_repetitions=[v for v in repeated.values() if len(v)>1],mesh_reuse_copies_not_counted='anchor_compatible_v1 reuses3 meshes, generates none',depth_inference_runs=len(depth),unique_depth_rgb_input_hashes=len(set(r['rgb_sha256'] for r in depth)),depth_maps=depth,extra_149_depth_maps='2 reused old predictions, not2 new inferences',trained_network_updates=0,rl_updates=0,object_gt_used=False,object_CAD_used=False,robot_CAD_used_for_robot_kinematics_only=True,pretraining_overlap='unknown; strict unseen certification unavailable',hand_environment_python=sys.version,hand_environment_packages=packages,posthoc_current_source_hashes={str(p):sha(p) for p in files},source_hashes_are_not_a_claim_of_whole_run_prefreezing=True,final_perturbation_protocol_lock=str(FULL/'perturbation_execution_lock.json'),implementation_sha256=sha(__file__))
    dump(ROOT/'inference_inventory.json',report);print('INVENTORY',report['rgb_records'],report['unique_rgb_file_hashes'],report['mesh_inference_runs'],report['unique_mesh_file_hashes'],report['depth_inference_runs'],report['unique_depth_rgb_input_hashes'],flush=True)

if __name__=='__main__':main()
