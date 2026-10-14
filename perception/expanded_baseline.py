"""Apply the unchanged old locator to frozen new inputs for a paired comparison."""
import json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from perception.hand_benchmark import MediaPipeRunner,load_inputs
ROOT=Path('artifacts/rgb_only/hand_bench/expanded_v1')
runner=MediaPipeRunner()
for p in sorted((ROOT/'inputs').glob('*/rgb_manifest.json')):
 out=ROOT/'baseline'/p.parent.name/'report.json'
 if out.exists():continue
 manifest=load_inputs(p.parent);rows=[]
 for row in manifest['frames']:
  path=p.parent/row['image'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['input_sha256'];t=time.perf_counter();hs=runner(Image.open(path).convert('RGB'));rows.append({'image':row['image'],'input_sha256':row['input_sha256'],'hands':hs,'latency_ms':(time.perf_counter()-t)*1000})
 report={'method':'mediapipe','gt_inputs_used':False,'network_finetuned':False,'manifest_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'metadata':runner.meta,'frames':rows}
 out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2));print(p.parent.name,sum(bool(r['hands']) for r in rows),flush=True)
runner.model.close()
