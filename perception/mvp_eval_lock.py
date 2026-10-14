"""Seal all five completed predictions before any GT evaluator can start."""
import json
from datetime import datetime,timezone
import numpy as np
from perception.mvp_eval_prepare import ROOT,METHODS,sha

def main():
    assert not (ROOT/'prediction_lock.json').exists()
    protocol=json.loads((ROOT/'protocol.json').read_text())
    inputs=json.loads((ROOT/'inputs.json').read_text());files={}
    for name,digest in json.loads((ROOT/'input_lock.json').read_text()).items():assert sha(ROOT/name)==digest
    for method in METHODS:
        folder=ROOT/'predictions'/method;report=json.loads((folder/'report.json').read_text())
        assert report['complete'] and report['gt_read'] is False and len(report['clips'])==5
        for clip in protocol['clips']:
            expected=[r['id'] for r in inputs['instances'] if r['clip']==clip]
            with np.load(folder/f'{clip}.npz',allow_pickle=False) as z:
                assert list(z['ids'])==expected and np.isfinite(z['joints']).all() and np.isfinite(z['vertices']).all()
        for p in folder.glob('*'):
            if p.suffix in ['.npz','.json']:files[str(p.relative_to(ROOT))]=sha(p)
    for p in ['protocol.json','inputs.json','input_lock.json','evaluation_contract.json']:files[p]=sha(ROOT/p)
    lock=dict(methods=METHODS,files=files,locked_utc=datetime.now(timezone.utc).isoformat(),gt_payloads_read_before_lock=False)
    (ROOT/'prediction_lock.json').write_text(json.dumps(lock,indent=2));print('LOCKED',len(files),'files')

if __name__=='__main__':main()
