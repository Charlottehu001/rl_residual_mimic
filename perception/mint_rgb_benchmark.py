"""Official MINT inference on our allow-listed RGB PNGs only; no dataset loaders/UI."""
import argparse,hashlib,json,sys,time,platform,subprocess,traceback
from pathlib import Path
import numpy as np,torch
from PIL import Image
from perception.hand_benchmark import load_inputs
REPO=Path(__file__).resolve().parents[1];MINT=REPO/'tools/wuji-ego-mint'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--example',default='epic_P03_02');p.add_argument('--window',type=int,default=32);a=p.parse_args();out=REPO/f'artifacts/rgb_only/hand_bench/mint_v1/{a.example}_w{a.window}';out.mkdir(parents=True,exist_ok=False)
 src=REPO/'artifacts/rgb_only/hand_bench/expanded_v1/inputs'/a.example;m=load_inputs(src);checkpoint=MINT/'checkpoints/model.safetensors';config=MINT/'configs/training/mint_step2.yaml'
 assert sha(checkpoint)=='7b2f0aa5dfd00c271bb2f12c841ccfcc70e81e4052d413eacb5fb42a1bcc36c8'
 protocol={'method':'MINT','gt_inputs_used':False,'network_finetuned':False,'target_optimization':False,'input_manifest_sha256':sha(src/'rgb_manifest.json'),'checkpoint_sha256':sha(checkpoint),'code_commit':subprocess.check_output(['git','-C',str(MINT),'rev-parse','HEAD'],text=True).strip(),'config_sha256':sha(config),'window':a.window,'official_training_window':32,'window_variant':a.window!=32,'hand_mode':'hard; no smoothing or gap filling','camera':'Predicted by network from RGB; no camera JSON; world estimates not evaluated','scale':'Predicted, not verified metric truth','pretraining_overlap':'EPIC-KITCHENS used for pretraining; exact clip overlap unknown','runtime':{'python':platform.python_version(),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'total_vram':torch.cuda.get_device_properties(0).total_memory,'note':'existing isolated hand_mesh_env Python3.11; author setup targets Python3.10'},'frames':[]}
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));frames=[]
 for f in m['frames']:
  assert sha(src/f['image'])==f['input_sha256'];frames.append(np.asarray(Image.open(src/f['image']).convert('RGB')))
 sys.path.insert(0,str(MINT/'eval/model_effect'));from inference.engine import StudentEngine
 torch.set_num_threads(4)
 try:
  engine=StudentEngine(str(config),str(checkpoint),device='cuda:0',window=a.window)
  from safetensors import safe_open
  with safe_open(checkpoint,framework='pt',device='cpu') as f:keys=set(f.keys())
  learned=set(dict(engine.model.named_parameters()));assert not learned-keys, sorted(learned-keys)
  protocol['missing_learned_keys']=[];torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
  prediction=engine.predict(np.stack(frames),cam_mode='chunked',window_batch_size=1,hand_mode='hard',on_step=lambda i,n:print('WINDOW',i,n,flush=True))
  elapsed=time.perf_counter()-t
  for k in ['hand','pose_enc','hand_confidence']:assert np.isfinite(prediction[k]).all()
  np.savez_compressed(out/'prediction.npz',**{k:v for k,v in prediction.items() if isinstance(v,np.ndarray)})
  counts=(prediction['hand_confidence']>=.5).sum(1);protocol['summary']={'frames':len(frames),'output_frames':int((counts>0).sum()),'hands':int(counts.sum()),'elapsed_seconds':elapsed,'peak_allocated_vram_GiB':torch.cuda.max_memory_allocated()/1024**3,'accuracy':None}
  protocol['inference_timings']=prediction.get('_timings',{})
  for i,row in enumerate(m['frames']):protocol['frames'].append({**row,'hand_count':int(counts[i]),'presence_confidence':prediction['hand_confidence'][i].tolist()})
  (out/'report.json').write_text(json.dumps(protocol,indent=2));print(protocol['summary'],flush=True)
 except Exception as e:
  protocol['failure']={'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()};(out/'failure.json').write_text(json.dumps(protocol,indent=2));raise
if __name__=='__main__':main()
