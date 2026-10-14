"""Only rerun meshes whose side labels changed; unchanged inputs retain exact cached outputs."""
import sys,json,contextlib,traceback,subprocess
from pathlib import Path
from perception import mesh_benchmark,hawor_benchmark,temporal_mesh_review
ROOT=Path('artifacts/rgb_only/hand_bench/temporal_v1');BASE=Path('artifacts/rgb_only/hand_bench/expanded_v1')
for row in json.loads((ROOT/'suite_metrics.json').read_text()):
 if not row['changed_labels']:continue
 name=row['example']
 for method in ['wilor','hawor']:
  out=ROOT/'meshes'/name/method
  if (out/'report.json').exists() and 'summary' in json.loads((out/'report.json').read_text()):continue
  args=['--source',name,'--input',str(BASE/'inputs'/name),'--locator',str(ROOT/'locators'/name/'report.json'),'--limit','150','--output',str(out)]
  if method=='wilor':args=['--method',method]+args
  import subprocess
  with (ROOT/(name+'_'+method+'.log')).open('w') as f:subprocess.run([sys.executable,'-m','perception.mesh_benchmark' if method=='wilor' else 'perception.hawor_benchmark']+args,stdout=f,stderr=f,check=True)
 subprocess.run([sys.executable,'-m','perception.temporal_mesh_review','--example',name],check=True)
 print('PAIR_READY',name,flush=True)
