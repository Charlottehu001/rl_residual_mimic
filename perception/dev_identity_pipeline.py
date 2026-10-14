"""Development-only object identity experiment on existing hand RGB clips."""
import argparse,hashlib,importlib,json,shutil,subprocess,sys
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFont

ROOT=Path('artifacts/rgb_only/DEV-IDENTITY-v1')
OLD=Path('artifacts/rgb_only/hand_bench/expanded_v1')
CLIPS=['001849','001949','002199','002350','002549']
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,indent=2))
def invoke(m,argv):sys.argv=[m.__name__]+argv;m.main()
def prepare():
    ROOT.mkdir(exist_ok=False)
    dump(ROOT/'protocol.json',dict(split='development only',clips=CLIPS,gt_used=False,training=False,manual_object_class=False,manual_object_shape=False,windows_previously_manually_selected=True,heldout_object_identity_certified=False,excluded_test='MULTIOBJECT-FROZEN-v1',purpose='temporal identity hypotheses and same-RGB hand linkage, not robot contact approval',source_code_hashes={s:sha('perception/'+s+'.py') for s in ['category_free_candidates','interaction_motion_audit','object_appearance_proposals','automatic_mask_refine']},tracking=dict(model='sam2.1-hiera-tiny',revision='de431c4043854a71d8101e17995dfe596bf101a5',all_up_to_six_candidates=True,uses_future_frames=True,mask_iou=.8,min_joint_frames=5,min_match_fraction=.8,merge='complete-link to prevent transitive identity collapse')))
    board=Image.new('RGB',(1200,5*310),'#142231');font=ImageFont.truetype(FONT,19)
    for k,c in enumerate(CLIPS):
        name='hot3d_clip-'+c;src=OLD/'inputs'/name;loc=OLD/'locators'/name/'report.json';hp=OLD/'meshes'/name/'hawor/report.json'
        m=json.loads((src/'rgb_manifest.json').read_text());l=json.loads(loc.read_text());h=json.loads(hp.read_text())
        assert m['annotation_payloads_read'] is False and l['gt_inputs_used'] is False and h['gt_inputs_used'] is False
        assert h['manifest_sha256']==l['manifest_sha256']==sha(src/'rgb_manifest.json')
        assert h['locator_sha256']==sha(loc)
        dst=ROOT/c;(dst/'input').mkdir(parents=True);(dst/'locator').mkdir()
        shutil.copyfile(src/'rgb_manifest.json',dst/'input/rgb_manifest.json');shutil.copyfile(loc,dst/'locator/report.json')
        for i,r in enumerate(m['frames']):
            assert r['image']==f'{i:06d}.png'
            p=src/r['image'];assert not p.is_symlink() and sha(p)==r['input_sha256']
            assert l['frames'][i]['input_sha256']==r['input_sha256']
            shutil.copyfile(p,dst/'input'/r['image'])
        dump(dst/'hand_link.json',dict(rgb_manifest_sha256=sha(dst/'input/rgb_manifest.json'),hand_report=str(hp),hand_report_sha256=sha(hp),locator_sha256=sha(loc),same_rgb_verified=True,world_alignment_verified=False,gt_used=False))
        for j,i in enumerate([0,49,99,149]):
            im=Image.open(dst/'input'/f'{i:06d}.png');tile=ImageOps.contain(im,(296,275));board.paste(tile,(j*300,k*310+30))
            ImageDraw.Draw(board).text((j*300+4,k*310+3),f'{c} RGB {i} / 开发集',font=font,fill='white')
    board.save(ROOT/'inputs.jpg',quality=93);print('PREPARED',len(CLIPS),flush=True)
def perceive(c):
    assert c in CLIPS
    case=ROOT/c
    from perception import category_free_candidates as cat
    cat.ROOT=case;cat.OUT=case/'category_free_v1'
    frames=[i for i in [0,30,60,90,120,149] if not (cat.OUT/f'{i:06d}/report.json').exists()]
    if frames:invoke(cat,['--frames']+list(map(str,frames)))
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
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','perceive','batch','tracks']);p.add_argument('--clip',choices=CLIPS);a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='perceive':
        if not a.clip:raise ValueError('clip required')
        perceive(a.clip)
    elif a.stage=='tracks':
        for c in CLIPS:
            with open(ROOT/c/'tracking.log','a') as log:
                r=subprocess.run([sys.executable,'-m','perception.dev_identity_tracks','--clip',c],stdout=log,stderr=subprocess.STDOUT)
            print('TRACKS',c,r.returncode,flush=True)
            if r.returncode:raise RuntimeError('Read preserved tracking log: '+c)
    else:
        for c in CLIPS:
            with open(ROOT/c/'perception.log','a') as log:
                r=subprocess.run([sys.executable,'-m','perception.dev_identity_pipeline','perceive','--clip',c],stdout=log,stderr=subprocess.STDOUT)
            print('PERCEPTION',c,r.returncode,flush=True)
            if r.returncode:raise RuntimeError('Read preserved log: '+c)
if __name__=='__main__':main()
