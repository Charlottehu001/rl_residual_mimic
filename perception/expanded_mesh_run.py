"""One model worker, cached weights, identical frozen examples; logs each result."""
import argparse,json,sys,time,contextlib,traceback
from pathlib import Path
from perception import mesh_benchmark as mesh
ROOT=Path('artifacts/rgb_only/hand_bench/expanded_v1')
def main():
 p=argparse.ArgumentParser();p.add_argument('--plan',default='selection_plan.json');p.add_argument('--method',required=True,choices=['hamer','wilor','hamba','mobrecon','hawor']);a=p.parse_args()
 if a.method=='hawor':
  from perception.hawor_benchmark import main as run
 else:
  run=mesh.main;load=mesh.load_model;cache={}
  def cached(method):
   if method not in cache:cache[method]=load(method)
   return cache[method]
  mesh.load_model=cached
 (ROOT/'logs').mkdir(exist_ok=True)
 # Wait for frozen input and detector, bounded to20min; acquisition keeps running separately.
 plan=json.loads((ROOT/a.plan).read_text())
 names=['hot3d_'+n for n in plan['hot3d']]+[f'oakink2_{i:02d}' for i in range(1,6)]+['epic_'+n for n in plan['epic_kitchens']]
 for name in names:
  src=ROOT/'inputs'/name;loc=ROOT/'locators'/name/'report.json';out=ROOT/'meshes'/name/a.method
  if (out/'report.json').exists() and 'summary' in json.loads((out/'report.json').read_text()):continue
  deadline=time.monotonic()+1200
  while not loc.exists():
   if time.monotonic()>deadline:print('WAIT_TIMEOUT',name,flush=True);break
   time.sleep(3)
  if not loc.exists():continue
  args=['--source',name,'--input',str(src),'--locator',str(loc),'--limit','150','--output',str(out)]
  if a.method!='hawor':args=['--method',a.method]+args
  sys.argv=['mesh_worker']+args
  with open(ROOT/'logs'/(name+'_'+a.method+'.log'),'w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
   try:run()
   except Exception:traceback.print_exc();print('FAILED',file=sys.__stdout__,flush=True);continue
  print('COMPLETED',a.method,name,json.loads((out/'report.json').read_text())['summary'],flush=True)
if __name__=='__main__':main()
