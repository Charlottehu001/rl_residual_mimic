"""Synchronize existing visual phase estimates with geometry evidence, not control."""
import json
from pathlib import Path
from datetime import datetime, timezone
import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path('artifacts/hot3d/MVP-001/teaching/phases')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    root=Path('artifacts/hot3d/MVP-001')
    manifest=json.loads((root/'manifest.json').read_text())
    rows=json.loads(Path('artifacts/hot3d/clip-001889/geometry.json').read_text())
    contacts=json.loads((root/'contact/contacts.json').read_text())
    frames=np.array([r['frame'] for r in contacts])
    assert np.array_equal(frames,np.arange(15,86))
    bounds=manifest['phase_boundaries_source_frames']
    assert bounds==[15,30,40,61,69,86]
    names=['Approach','Grasp?','Transfer?','Release?','Withdraw']
    colors=['#dceaf7','#ffe2ad','#daf0db','#f8d7da','#e6e6e6']
    positions=np.array([r['objects']['30'][0]['pose']['translation_xyz'] for r in rows])
    times=np.array([r['time_s'] for r in rows])
    assert (np.diff(times)>0).all()
    speed=np.linalg.norm(np.gradient(positions,times,axis=0),axis=1)*1000
    distances=np.array([r['minimum_distances_m'] for r in contacts])*1000
    persistent=np.array([r['stable_candidate'] for r in contacts])
    raw=np.array([r['candidate'] is not None for r in contacts])
    assert np.isfinite(distances).all() and np.isfinite(speed).all()
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    for ax in axes:
        for j in range(5):ax.axvspan(bounds[j],bounds[j+1],color=colors[j],alpha=.6)
        ax.grid(alpha=.25);ax.set_xlim(15,85)
    axes[0].plot(frames,speed[frames],color='navy')
    axes[0].set_ylabel('Object speed (mm/s)')
    for j in range(5):axes[0].text((bounds[j]+bounds[j+1])/2,.9,names[j],ha='center',transform=axes[0].get_xaxis_transform(),fontsize=9)
    axes[1].plot(frames,distances[:,0],label='Thumb surface')
    axes[1].plot(frames,distances[:,3],label='Ring-finger surface')
    axes[1].axhline(5,color='black',ls='--',label='5 mm proximity threshold')
    axes[1].set_yscale('symlog',linthresh=1)
    axes[1].set_ylim(bottom=0)
    axes[1].set_ylabel('Unsigned distance (mm)');axes[1].legend(fontsize=8,loc='upper left')
    axes[2].step(frames,raw.astype(int),where='post',label='Geometric candidate',color='orange')
    axes[2].step(frames,persistent.astype(int),where='post',label='5-frame persistent',color='green')
    axes[2].set(yticks=[0,1],ylim=(-.1,1.4),ylabel='Candidate flag',xlabel='Source video frame')
    axes[2].legend(fontsize=8,loc='upper left')
    fig.suptitle('Phase boundaries: existing HUMAN visual estimates, NOT force truth\nMotion / proximity / candidate evidence are separate; no robot commands',fontsize=11)
    fig.tight_layout();fig.savefig(OUT/'evidence_timeline.png',dpi=150)
    cursors=[ax.axvline(15,color='red',lw=2) for ax in axes]
    thumbnails=[]
    with imageio.get_reader(root/'pick_place.mp4') as reader, imageio.get_writer(OUT/'phase_evidence.mp4',fps=10,codec='libx264') as writer:
        assert reader.count_frames()==len(frames)
        for frame in frames:
            crop=reader.get_data(int(frame-15))[:,640:1280,:3]
            for cursor in cursors:cursor.set_xdata([frame,frame])
            fig.canvas.draw();chart=np.asarray(fig.canvas.buffer_rgba())[:,:,:3]
            chart=cv2.resize(chart,(912,640))
            writer.append_data(np.concatenate([crop,chart],axis=1))
            if frame in [25,35,50,65,75]:thumbnails.append(cv2.resize(crop,(320,320)))
    imageio.imwrite(OUT/'phase_frames.png',np.concatenate(thumbnails,axis=1));plt.close(fig)
    with imageio.get_reader(OUT/'phase_evidence.mp4') as reader:
        count=reader.count_frames();assert count==71
        assert reader.get_data(70).shape==(640,1552,3)
    transfer=(frames>=40)&(frames<61);release=(frames>=61)&(frames<69)
    summary={'created_utc':datetime.now(timezone.utc).isoformat(),
        'source':'HOT3D clip-001889 annotations and existing source RGB crop',
        'phase_boundaries_source':'existing manual visual estimates, unchanged',
        'boundaries':bounds,'phase_labels':names,'frames':count,'fps':10,'duration_s':7.1,
        'visual_transfer_frames_without_persistent_candidate':frames[transfer&~persistent].tolist(),
        'visual_release_frames_with_persistent_candidate':frames[release&persistent].tolist(),
        'speed_method':'unsmoothed central differences of annotated object origin / source timestamps',
        'distance_method':'existing unsigned distal hand mesh to object surface distance',
        'automatic_phase_detector_implemented':False,'robot_commands_sent':False,
        'limitations':['Manual boundaries are uncertain; disagreement does not determine which signal is wrong.',
            'Object motion is not proof of grasp or table-normal lift.',
            'Surface proximity and persistence are not force or release sensing.',
            'Uses offline annotation, not online RGB inference.']}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
