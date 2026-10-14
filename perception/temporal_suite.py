"""Apply fixed pilot side-review rules to the unchanged fifteen examples."""
import subprocess,sys,json
from pathlib import Path
from perception.expanded_summary import names
BASE=Path('artifacts/rgb_only/hand_bench/expanded_v1');ROOT=Path('artifacts/rgb_only/hand_bench/temporal_v1')
rows=[]
for n in names():
 out=ROOT/'locators'/n/'report.json'
 if not out.exists():subprocess.run([sys.executable,'-m','perception.hand_temporal_labels','--input',str(BASE/'locators'/n/'report.json'),'--output',str(out)],check=True)
 r=json.loads(out.read_text());s=r['side_review'];rows.append({'example':n,'changed_labels':s['changed_labels'],'conflict_frames_before':s['same_side_multi_frames_before'],'conflict_frames_after':s['same_side_multi_frames_after'],'detector_output_frames_unchanged':r['summary']['frames_with_predictions']})
 if not (ROOT/'label_reviews'/n/'labels_before_after.mp4').exists():subprocess.run([sys.executable,'-m','perception.temporal_label_review','--example',n],check=True)
(ROOT/'suite_metrics.json').write_text(json.dumps(rows,indent=2));print('FIFTEEN_LABEL_REVIEWS_READY')
