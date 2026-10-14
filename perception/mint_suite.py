"""MINT with one cached official model; same fifteen frozen inputs and immediate artifacts."""
import sys,json,contextlib,traceback
from pathlib import Path
from functools import lru_cache
from perception.expanded_summary import names
from perception import mint_rgb_benchmark as bench,mint_rgb_review as review
sys.path.insert(0,str(bench.MINT/'eval/model_effect'))
from inference import engine
Original=engine.StudentEngine;cache={}
def cached(*args,**kwargs):
 key=(str(args),str(sorted(kwargs.items())))
 if key not in cache:cache[key]=Original(*args,**kwargs)
 return cache[key]
engine.StudentEngine=cached;bench.sha=lru_cache(maxsize=10000)(bench.sha)
root=bench.REPO/'artifacts/rgb_only/hand_bench/mint_v1';root.mkdir(exist_ok=True);logs=root/'logs';logs.mkdir(exist_ok=True)
for n in names():
 out=root/(n+'_w32')
 try:
  with (logs/(n+'.log')).open('a') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
   if not (out/'report.json').exists():sys.argv=['mint','--example',n];bench.main()
   if not (out/'review/complete.json').exists():sys.argv=['review','--example',n];review.main()
  print('READY',n,json.loads((out/'report.json').read_text())['summary'],flush=True)
 except Exception:
  print('FAILED',n,traceback.format_exc(),flush=True)
print('SUITE_END',flush=True)
