"""Scoring math and a hard prediction-completion gate, no GT IO here."""
import json
import numpy as np
from perception.mvp_eval_prepare import ROOT, METHODS, sha

def require_prediction_lock(root=ROOT):
    lock=json.loads((root/'prediction_lock.json').read_text())
    assert set(lock['methods'])==set(METHODS)
    for file,digest in lock['files'].items():
        if sha(root/file)!=digest:raise ValueError('Prediction changed after lock: '+file)
    for method in METHODS:
        report=json.loads((root/'predictions'/method/'report.json').read_text())
        assert report['complete'] and report['gt_read'] is False and len(report['clips'])==5
    return lock

def root_relative(j): return j-j[...,0:1,:]

def acceleration(t,x):
    t=np.asarray(t,float);x=np.asarray(x,float)
    dt=np.diff(t)
    if np.any(dt<=0):raise ValueError('Non-increasing timestamps')
    v=np.diff(x,axis=0)/dt.reshape((-1,)+(1,)*(x.ndim-1))
    return np.diff(v,axis=0)/((dt[:-1]+dt[1:])/2).reshape((-1,)+(1,)*(x.ndim-1))

def similarity_error(p,g):
    # Diagnostic only: removes rotation/translation/scale, cannot validate contact.
    p=p-p.mean(0);g=g-g.mean(0)
    u,s,vt=np.linalg.svd(p.T@g);d=np.ones(3);d[-1]=np.linalg.det(u@vt)
    rotation=(u*d)@vt;scale=(s*d).sum()/max((p*p).sum(),1e-12)
    return np.linalg.norm(scale*p@rotation-g,axis=-1).mean()
