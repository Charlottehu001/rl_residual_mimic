"""Validate the saved static alignment run and plot its measured errors."""
import json
from pathlib import Path
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    out=Path('artifacts/hot3d/MVP-001/isaac_check')
    report=json.loads((out/'alignment_report.json').read_text())
    trials=report['trials'];assert len(trials)==3
    assert report['object_kinematic'] and not report['object_collision_enabled']
    assert not report['grasp_success_validated']
    errors=np.array([r['pad_center_error_m']*1000 for r in trials])
    gaps=np.array([r['measured_gap_m']*1000 for r in trials])
    assert np.isfinite(errors).all() and np.isfinite(gaps).all()
    assert trials[-1]['static_center_and_gap_pass']
    assert errors[-1]<2 and abs(gaps[-1]-trials[-1]['desired_gap_m']*1000)<2
    reader=imageio.get_reader(out/'alignment.mp4')
    assert reader.count_frames()==320
    assert reader.get_data(319).shape==(480,640,3)
    reader.close()
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    labels=['Human approach','Table-aware','Table-aware + feedback']
    ax[0].bar(labels,errors);ax[0].set(ylabel='Pad center error (mm)',title='Static alignment error')
    ax[0].axhline(2,color='red',ls='--',label='2 mm check');ax[0].legend()
    ax[1].bar(labels,gaps);ax[1].set(ylabel='Estimated pad opening (mm)',title='Visual pad geometry measurement')
    ax[1].axhline(trials[-1]['desired_gap_m']*1000,color='red',ls='--',label='67.55 mm target');ax[1].legend()
    for a in ax:a.tick_params(axis='x',labelrotation=15)
    fig.suptitle('Isaac static pre-grasp check: fixed object, object collision OFF')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    result={'video_frames':320,'fps':20,'duration_s':16,'resolution':[640,480],
        'static_checks_passed':True,'physical_grasp_validated':False,
        'checks':['finite measurements','three trials','kinematic object and disabled object collisions disclosed','final pad center and opening errors <2 mm','full video frame count and last frame decoded']}
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
