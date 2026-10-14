"""Final read-only artifact, provenance and video verification for this baseline."""
import json,subprocess,sys,zipfile,hashlib
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
import av
from PIL import Image
from perception.dev_identity_pipeline import sha,dump
from perception.dev_success_round import ROOT
from perception.dev_full_episodes import ROOT as FULL

class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('src','href','poster') and v:self.links.append(v)

def main():
    summary=json.loads((ROOT/'delivery_summary.json').read_text());rows=[];videos=set();missing=[]
    case_files={sha(p):p for root in [ROOT,FULL] for p in root.rglob('case.json')}
    parser=Links();parser.feed((ROOT/'index.html').read_text())
    for s in parser.links:
        if urlparse(s).scheme or s.startswith('#'):continue
        p=(ROOT/unquote(s.split('#')[0])).resolve()
        if not p.exists():missing.append(str(p));continue
        if p.suffix=='.mp4':videos.add(p)
        if p.suffix.lower() in ('.png','.jpg','.jpeg'):
            with Image.open(p) as im:im.verify()
    for r in summary['complete_trials']:
        p=Path(r['report']).parent;protocol=json.loads((p/'protocol.json').read_text());case=protocol['case'];source_valid=[]
        for src in case['sources']:
            f=Path(src['path']);source_valid.append(f.exists() and sha(f)==src['sha256'])
        original=case_files.get(protocol['case_sha256']);case_matches=original is not None and json.loads(original.read_text())==case
        row=dict(trial=str(p),all_case_sources_match=all(source_valid),geometry_matches=sha(case['geometry']['path'])==case['geometry']['sha256'],recorded_case_matches=case_matches,case_path=str(original),entry_snapshot_matches=sha(p/'entry_source.py')==protocol['entry_source_sha256'],contact_qualified=r['contact_qualified'])
        # Some early development snapshots were written after mid-run edits; a
        # matching saved-file hash alone cannot certify the loaded source version.
        row['snapshot_loaded_version_certified']=r['trial'].startswith(('physics_robot_repaired','physics_perturb','physics_load_friction'))
        rows.append(row)
        if r['contact_qualified']:
            assert row['all_case_sources_match'] and row['geometry_matches'] and row['entry_snapshot_matches'] and row['recorded_case_matches']
            for phase in r['phases']:videos.add((p/(phase+'.mp4')).resolve())
            videos.add((p/'continuous.mp4').resolve())
    decoded=[]
    for p in sorted(videos):
        with av.open(str(p)) as container:n=sum(1 for _ in container.decode(video=0))
        assert n>0;decoded.append(dict(path=str(p),frames=n,sha256=sha(p)))
    lock=json.loads((FULL/'perturbation_execution_lock.json').read_text());lock_checks={p:Path(p).exists() and sha(p)==h for p,h in lock['files'].items()};assert all(lock_checks.values())
    stress_lock=json.loads((FULL/'load_friction_plan_v1/execution_lock.json').read_text());stress_checks={p:Path(p).exists() and sha(p)==h for p,h in stress_lock['files'].items()};assert all(stress_checks.values())
    bundle=ROOT/'baseline_isaac_assets.zip';package=json.loads((ROOT/'baseline_asset_package.json').read_text());assert sha(bundle)==package['zip_sha256'];archive_checks=[]
    with zipfile.ZipFile(bundle) as archive:
        assert archive.testzip() is None
        for record in json.loads(archive.read('manifest.json')):
            for item in record['files']:
                name=record['clip']+'/'+item['name'];ok=hashlib.sha256(archive.read(name)).hexdigest()==item['sha256'];assert ok;archive_checks.append(dict(name=name,sha256_matches=ok))
    inputs=[];unique=set()
    for root in [ROOT,FULL]:
        for p in sorted((root/'source').glob('*/input/rgb_manifest.json')):
            m=json.loads(p.read_text());assert not m['gt_inputs_used'];good=all(sha(p.parent/r['image'])==r['input_sha256'] for r in m['frames']);assert good
            unique.update(r['input_sha256'] for r in m['frames']);inputs.append(dict(path=str(p),frames=len(m['frames']),all_rgb_hashes_match=good))
    report=dict(missing_page_links=missing,completed_trial_integrity=rows,fully_decoded_videos=decoded,video_count=len(decoded),decoded_frames=sum(v['frames'] for v in decoded),pre_perturbation_lock_checks=lock_checks,pre_load_friction_lock_checks=stress_checks,asset_archive_checks=archive_checks,rgb_inputs=inputs,total_rgb_records=sum(i['frames'] for i in inputs),unique_rgb_file_hashes=len(unique),strict_goal_certified=False,implementation_sha256=sha(__file__))
    dump(ROOT/'verification.json',report);assert not missing;print('VERIFIED',len(decoded),'videos',report['decoded_frames'],'frames',len(unique),'unique RGB hashes',flush=True)

if __name__=='__main__':main()
