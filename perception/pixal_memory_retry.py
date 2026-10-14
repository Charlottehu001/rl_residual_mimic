"""Memory-only replay of the locked Pixal3D runner; records adaptation separately."""
import argparse,json,os,sys,time
from pathlib import Path
from perception.multiobject_frozen import sha,check,ROOT
def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--output',type=Path,required=True);a,_=p.parse_known_args()
    if a.output.exists():raise FileExistsError('Do not overwrite prior run')
    check()
    locked=json.loads((ROOT/'pixal_implementation_lock.json').read_text())
    for name,expected in locked['source_hashes'].items():
        if sha(name)!=expected:raise ValueError(f'Original Pixal implementation changed: {name}')
    os.environ['SPARSE_BACKEND']='torchsparse';os.environ['ATTN_BACKEND']='flash_attn';os.environ['XFORMERS_IGNORE_FLASH_VERSION_CHECK']='1'
    sys.path.insert(0,str(Path('tools/Pixal3D-paper').resolve()))
    from perception.pixal_block_memory import install
    install()
    stamp=dict(created_at_unix=time.time(),memory_only_adapter='query-independent block-score reduction, chunk2048, exact synthetic top-k equality',network_settings_unchanged=True,source_hashes={p:sha(p) for p in ['perception/pixal3d_run.py','perception/pixal_block_memory.py','perception/pixal_memory_retry.py']})
    a.output.with_suffix('.implementation.json').write_text(json.dumps(stamp,indent=2))
    from perception.pixal3d_run import main as run
    run()
    # Metadata belongs to this new run; old predictions and locks are untouched.
    for p in [a.output/'report.json',*a.output.glob('*/report.json')]:
        d=json.loads(p.read_text());d['memory_execution_adaptation']=stamp;p.write_text(json.dumps(d,indent=2))
if __name__=='__main__':main()
