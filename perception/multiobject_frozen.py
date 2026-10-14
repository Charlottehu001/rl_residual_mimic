"""Prospective RGB-only batch: fixed selection and parameters, no target training."""
import argparse,hashlib,importlib,json,subprocess,sys,tarfile,time
from pathlib import Path
ROOT=Path('artifacts/rgb_only/MULTIOBJECT-FROZEN-v1')
CLIPS=['003365','003458','003551','003645','003738','003831']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def freeze():
    ROOT.mkdir(parents=True,exist_ok=True)
    p=ROOT/'protocol.json'
    if p.exists():raise FileExistsError('Already frozen')
    d=dict(protocol='MULTIOBJECT_FROZEN_V1',clips=CLIPS,frozen_at_unix=time.time(),selection='six equally spaced filenames across 467 test_aria archives; first150 RGB frames; no image or GT inspection',gt_used=False,network_training=False,network_finetuning=False,test_specific_parameter_selection=False,pretraining_overlap='unknown; strict unseen NOT certified',candidate_frames=[0,30,60,90,120,149],motion_windows=[0,30,60,90,120],selection_pipeline='existing SAM grid + RGB motion residual + DINO cross-frame matching, unchanged thresholds',mesh_primary='Pixal3D paper official defaults: fixed FOV .2, scale .9, seeds0; author control integration only',mesh_reference='InstantMesh direct:75 steps seed42 foreground.85',max_mesh_candidates_per_clip=2,no_manual_class=True,no_manual_shape=True,no_manual_click=True,physics_execution='disabled until metric registration/contact gates validated',source_code_hashes={s:sha(s) for s in ['perception/category_free_candidates.py','perception/interaction_motion_audit.py','perception/object_appearance_proposals.py','perception/automatic_mask_refine.py','perception/instantmesh_run.py']})
    p.write_text(json.dumps(d,indent=2));(ROOT/'protocol.sha256').write_text(sha(p)+'\n');print('FROZEN',sha(p),flush=True)
def check():
    p=ROOT/'protocol.json'
    if sha(p)!=(ROOT/'protocol.sha256').read_text().strip():raise ValueError('Protocol changed')
    d=json.loads(p.read_text())
    if d['clips']!=CLIPS or d['gt_used'] is not False:raise ValueError('Invalid protocol')
    for name,expected in d['source_code_hashes'].items():
        if sha(name)!=expected:raise ValueError(f'Frozen inference source changed: {name}')
    return d
def acquire():
    check()
    from perception.grasp_candidate_screen import allowed,decode
    from PIL import Image,ImageOps,ImageDraw
    for clip in CLIPS:
        case=ROOT/clip;case.mkdir(exist_ok=True);dest=case/'input';dest.mkdir(exist_ok=True)
        if (dest/'rgb_manifest.json').exists():continue
        archive=case/'rgb_source.tar';url=f'https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/test_aria/clip-{clip}.tar'
        if not archive.exists():
            subprocess.run(['curl','-fL','--retry','2','--max-time','240','--max-filesize','500000000','-o',str(archive)+'.part',url],check=True);Path(str(archive)+'.part').rename(archive)
        rows=[];board=Image.new('RGB',(1200,830),'#142231')
        with tarfile.open(archive) as tar:
            members=sorted([m for m in tar.getmembers() if m.isfile() and allowed(m.name,'hot3d')],key=lambda m:m.name)[:150]
            if len(members)!=150:raise ValueError('Expected150 RGB frames')
            for i,m in enumerate(members):
                im,h=decode(tar,m,'hot3d');name=f'{i:06d}.png';im.save(dest/name);rows.append(dict(image=name,input_sha256=sha(dest/name),source_rgb_member=m.name,source_sha256=h))
                if i in [0,30,60,90,120,149]:
                    j=[0,30,60,90,120,149].index(i);tile=ImageOps.contain(im,(398,380));x=j%3*400;y=j//3*410;board.paste(tile,(x,y+28));ImageDraw.Draw(board).text((x+8,y+5),f'{clip} RGB {i}',fill='white')
        board.save(case/'rgb_preview.jpg',quality=90)
        (dest/'rgb_manifest.json').write_text(json.dumps(dict(protocol='RGB_ONLY_ZERO_SHOT_V1',annotation_payloads_read=False,camera_parameters_used=False,metric_scale_known=False,playback_fps=30.,dataset='hot3d',selection='frozen prospective filename selection; not certified object-heldout',frames=rows,source_url=url),indent=2));print('RGB_READY',clip,flush=True)
def invoke(m,argv):sys.argv=[m.__name__]+argv;m.main()
def perceive(clip):
    check();case=ROOT/clip
    from perception import category_free_candidates as cat,hand_locator_v2 as hand
    if not (case/'locator/report.json').exists():invoke(hand,['--input',str(case/'input'),'--output',str(case/'locator')])
    cat.ROOT=case;cat.OUT=case/'category_free_v1'
    missing=[i for i in [0,30,60,90,120,149] if not (cat.OUT/f'{i:06d}/report.json').exists()]
    if missing:invoke(cat,['--frames']+list(map(str,missing)))
    motion=importlib.import_module('perception.interaction_motion_audit');motion.ROOT=case;motion.OUT=cat.OUT;motion.DEST=case/'interaction_motion_v1'
    for i in [0,30,60,90,120]:
        if not (motion.DEST/f'{i:06d}/report.json').exists():invoke(motion,['--start',str(i)])
    q=importlib.import_module('perception.object_mesh_input_queue');q.ROOT=case;q.OUT=cat.OUT;q.DEST=motion.DEST
    if not (case/'object_mesh_inputs_v1/manifest.json').exists():invoke(q,[])
    a=importlib.import_module('perception.object_appearance_proposals');a.ROOT=case;a.DEST=case/'appearance_proposals_v1'
    if not (a.DEST/'manifest.json').exists():invoke(a,[])
    r=importlib.import_module('perception.automatic_mask_refine');r.BASE=case
    if not (case/'automatic_refined_inputs_v1/manifest.json').exists():invoke(r,[])
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','acquire','perceive','batch','mesh','pixal','pixal-retry']);p.add_argument('--clip',choices=CLIPS);a=p.parse_args()
    if a.stage=='freeze':freeze()
    elif a.stage=='acquire':acquire()
    elif a.stage=='pixal-retry':
        check()
        for clip in CLIPS:
            case=ROOT/clip;report=case/'pixal3d/report.json'
            if not report.exists():continue
            results=json.loads(report.read_text())['results']
            if not any(not r['completed'] and 'OutOfMemoryError' in r.get('error','') for r in results):continue
            dest=case/'pixal3d_memory';status=0
            if not (dest/'report.json').exists():
                with open(case/'pixal_memory.log','a') as log:
                    result=subprocess.run(['tools/object_mesh_env/bin/python','-m','perception.pixal_memory_retry','--input',str(case/'automatic_refined_inputs_v1'),'--output',str(dest)],stdout=log,stderr=subprocess.STDOUT)
                status=result.returncode
            print('PIXAL_MEMORY_DONE',clip,status,flush=True)
            if status==0:
                with open(case/'pixal_memory_render.log','a') as log:
                    subprocess.run(['tools/hand_mesh_env/bin/python','-m','perception.pixal3d_delivery','--source',str(dest)],stdout=log,stderr=subprocess.STDOUT)
    elif a.stage=='pixal':
        check()
        control=json.loads((ROOT/'pixal_author_control_v3/report.json').read_text())
        if not all(r['completed'] for r in control['results']):raise ValueError('Author control not completed')
        lock=ROOT/'pixal_implementation_lock.json'
        hashes={p:sha(p) for p in ['perception/pixal3d_run.py','tools/Pixal3D-paper/pixal3dpipeline.py','tools/Pixal3D-paper/pixal3d/models/conditional_encoders/dinov2_project_grid.py']}
        if lock.exists():
            if json.loads(lock.read_text())['source_hashes']!=hashes:raise ValueError('Pixal implementation changed')
        else:lock.write_text(json.dumps(dict(frozen_at_unix=time.time(),source_hashes=hashes,checkpoint_revision='2317299ac1c39847c883584a2d479f4380f96258',project_mesh_outputs_seen=False),indent=2))
        for clip in CLIPS:
            case=ROOT/clip;source=case/'automatic_refined_inputs_v1'
            if not json.loads((source/'manifest.json').read_text())['entries']:continue
            if (case/'pixal3d/report.json').exists():continue
            with open(case/'pixal3d.log','a') as log:
                r=subprocess.run(['tools/object_mesh_env/bin/python','-m','perception.pixal3d_run','--input',str(source),'--output',str(case/'pixal3d')],stdout=log,stderr=subprocess.STDOUT)
            print('PIXAL_DONE',clip,r.returncode,flush=True)
            if r.returncode==0:
                with open(case/'pixal_render.log','a') as log:
                    subprocess.run(['tools/hand_mesh_env/bin/python','-m','perception.pixal3d_delivery','--source',str(case/'pixal3d')],stdout=log,stderr=subprocess.STDOUT)
    elif a.stage=='mesh':
        check()
        for clip in CLIPS:
            case=ROOT/clip;source=case/'automatic_refined_inputs_v1'
            entries=json.loads((source/'manifest.json').read_text())['entries']
            if not entries:print('NO_CANDIDATES',clip,flush=True);continue
            status=0
            if not (case/'instantmesh/report.json').exists():
                with open(case/'instantmesh.log','a') as log:
                    r=subprocess.run(['tools/object_mesh_env/bin/python','-m','perception.instantmesh_run','--input',str(source),'--output',str(case/'instantmesh'),'--mesh-variant','--limit','2','--steps','75'],stdout=log,stderr=subprocess.STDOUT)
                status=r.returncode
            print('MESH_DONE',clip,status,flush=True)
            if status==0 and not (case/'instantmesh/verification.json').exists():
                with open(case/'render.log','a') as log:
                    subprocess.run(['tools/hand_mesh_env/bin/python','-m','perception.instantmesh_delivery','--source',str(case/'instantmesh')],stdout=log,stderr=subprocess.STDOUT)
    elif a.stage=='batch':
        check()
        for clip in CLIPS:
            with open(ROOT/clip/'perception.log','a') as log:
                r=subprocess.run([sys.executable,'-m','perception.multiobject_frozen','perceive','--clip',clip],stdout=log,stderr=subprocess.STDOUT)
            print('PERCEPTION_DONE',clip,r.returncode,flush=True)
    else:
        if not a.clip:raise ValueError('--clip required')
        perceive(a.clip)
if __name__=='__main__':main()
