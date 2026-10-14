"""Run the same frozen RGB detector for each prepared example, preserving failures."""
from pathlib import Path
import subprocess,sys,json
ROOT=Path('artifacts/rgb_only/hand_bench/expanded_v1')
for p in sorted((ROOT/'inputs').glob('*/rgb_manifest.json')):
 out=ROOT/'locators'/p.parent.name
 if (out/'report.json').exists():continue
 (ROOT/'logs').mkdir(exist_ok=True)
 with open(ROOT/'logs'/(p.parent.name+'_detector.log'),'w') as log:
  result=subprocess.run([sys.executable,'-m','perception.hand_locator_v2','--input',str(p.parent),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT)
 if result.returncode:print('FAILED',p.parent.name,flush=True)
 else:print(p.parent.name,json.loads((out/'report.json').read_text())['summary'],flush=True)
