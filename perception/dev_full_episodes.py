"""Complete native-rate RGB episodes; preserve initial fixed development windows.

Extends two existing identities to include release and adds one fixed existing RGB
transfer window. Development-only RGB review, not a new unseen-object test.
"""
import argparse,json,os,shutil,subprocess,sys,gc
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
import imageio.v2 as imageio
from perception.dev_identity_pipeline import sha,dump,FONT
from perception.dev_success_round import ROOT as SHORT

ROOT=Path('artifacts/rgb_only/DEV-FULL-EPISODES-2026-10-10')
INPUT=ROOT/'source';DEV=ROOT/'perception'
WINDOWS=[('D01','P0001_10a27bf7',24.,32.),('D03','P0002_016222d1',68.,76.),('D04','P0001_10a27bf7',0.,10.)]
CLIPS=[r[0] for r in WINDOWS]

def prepare():
    import av
    ROOT.mkdir(exist_ok=False);dump(ROOT/'protocol.json',dict(windows=WINDOWS,gt_used=False,network_training=False,split='development only',selection='RGB-reviewed source windows; extend same two identities to include release, plus initial transfer in existing video',new_unique_object_count_not_assumed=True,prefix='D01/D03 first150 files reused byte-for-byte; no old results replaced',fps=30.,detector='same generic prompt, fixed first150-frame proposal schedule; no target-category text',implementation_sha256=sha(__file__)))
    for clip,video,start,end in WINDOWS:
        out=INPUT/clip/'input';out.mkdir(parents=True);source=Path('artifacts/rgb_only/hot3d_long_v1')/video/'official_rgb_preview.mp4';video_sha=sha(source);rows=[]
        prefix=SHORT/'source'/clip/'input';old=json.loads((prefix/'rgb_manifest.json').read_text())['frames'] if prefix.exists() else []
        with av.open(source) as container:
            stream=container.streams.video[0];container.seek(int(start/stream.time_base),stream=stream)
            for frame in container.decode(stream):
                if frame.time is None or frame.time<start-1e-6:continue
                if frame.time>=end-1e-6:break
                i=len(rows);dest=out/f'{i:06d}.png'
                if i<len(old):
                    original=prefix/old[i]['image'];assert sha(original)==old[i]['input_sha256'];assert abs(frame.time-old[i]['source_time_seconds'])<1e-6
                    # Verify decoded RGB equivalence too, not just timestamp correspondence.
                    im=frame.to_image().convert('RGB').resize((960,960),Image.Resampling.LANCZOS)
                    assert np.array_equal(np.array(im),np.array(Image.open(original)))
                    os.link(original,dest)
                else:frame.to_image().convert('RGB').resize((960,960),Image.Resampling.LANCZOS).save(dest,compress_level=1)
                rows.append(dict(image=dest.name,input_sha256=sha(dest),source_time_seconds=float(frame.time),source_pts=int(frame.pts),prefix_reused=i<len(old)))
        assert len(rows)==round((end-start)*30)
        dump(out/'rgb_manifest.json',dict(protocol='RGB_ONLY_ZERO_SHOT_V1',annotation_payloads_read=False,camera_parameters_used=False,gt_inputs_used=False,metric_scale_known=False,sequence_contiguous=True,playback_fps=30.,source_is_preview=True,source_video=str(source),source_video_sha256=video_sha,frames=rows,selection='development RGB-only reviewed native-rate window'))
        print('EPISODE',clip,len(rows),flush=True)

def hands():
    py='tools/hand_mesh_env/bin/python'
    for clip in CLIPS:
        c=INPUT/clip;n=len(json.loads((c/'input/rgb_manifest.json').read_text())['frames'])
        for mod,args,out in [('perception.hand_locator_v2',['--input',str(c/'input'),'--output',str(c/'locator')],c/'locator'),('perception.hawor_benchmark',['--source',clip,'--input',str(c/'input'),'--locator',str(c/'locator/report.json'),'--output',str(c/'hawor'),'--limit',str(n)],c/'hawor')]:
            if (out/'report.json').exists():continue
            with open(c/(out.name+'.log'),'a') as log:subprocess.run([py,'-m',mod,*args],stdout=log,stderr=subprocess.STDOUT,check=True)
            print('EPISODE_HANDS',clip,out.name,flush=True)
        dump(c/'hand_link.json',dict(rgb_manifest_sha256=sha(c/'input/rgb_manifest.json'),hand_report=str(c/'hawor/report.json'),hand_report_sha256=sha(c/'hawor/report.json'),locator_sha256=sha(c/'locator/report.json'),same_rgb_verified=True,world_alignment_verified=False,gt_used=False))

def detect():
    from perception import dev_whole_round1 as w
    w.DEV=DEV;w.OLD=INPUT;w.CLIPS=CLIPS;w.detect()
    p=DEV/'protocol.json';r=json.loads(p.read_text());r.update(source='three native-rate extended development RGB episodes; proposal frames limited to first150',adapter_sha256=sha(__file__));dump(p,r)

def render(c,masks):
    m=json.loads((c/'input/rgb_manifest.json').read_text());out=c/'identity_tracks';font=ImageFont.truetype(FONT,20)
    with imageio.get_writer(out/'identity.mp4',fps=30,codec='libx264',macro_block_size=1) as writer:
        board=Image.new('RGB',(1440,720),'#142231')
        for f,r in enumerate(m['frames']):
            im=Image.open(c/'input'/r['image']).convert('RGB').resize((640,640));arr=np.array(im)
            if len(masks):
                mask=cv2.resize(masks[0,f].astype(np.uint8),(640,640),interpolation=cv2.INTER_NEAREST)>0;arr[mask]=(.65*arr[mask]+.35*np.array([0,255,130])).astype(np.uint8)
            canvas=Image.new('RGB',(1280,720),'#142231');canvas.paste(im,(0,50));canvas.paste(Image.fromarray(arr),(640,50));d=ImageDraw.Draw(canvas);d.text((10,5),f'{c.name} / {r["source_time_seconds"]:.2f}s / RGB 与同一目标跟踪（不是接触真值）',font=font,fill='white');writer.append_data(np.array(canvas))
            sample=list(np.linspace(0,len(m['frames'])-1,6,dtype=int))
            if f in sample:
                j=sample.index(f);board.paste(Image.fromarray(arr).resize((470,320)),(j%3*480,j//3*360+30));ImageDraw.Draw(board).text((j%3*480+3,j//3*360+3),f'{r["source_time_seconds"]:.2f}s / frame{f}',font=font,fill='white')
        board.save(out/'timeline.jpg',quality=93)

def tracks():
    import torch
    from transformers import Sam2VideoProcessor,Sam2VideoModel
    from perception.dev_identity_tracks import evidence
    torch.set_num_threads(4);torch.manual_seed(0);cv2.setNumThreads(4)
    local=Path('tools/rgb_models/huggingface/models--facebook--sam2.1-hiera-tiny/snapshots/de431c4043854a71d8101e17995dfe596bf101a5');proc=Sam2VideoProcessor.from_pretrained(local,local_files_only=True);model,info=Sam2VideoModel.from_pretrained(local,local_files_only=True,output_loading_info=True,use_safetensors=True);assert not info.get('missing_keys') and not info.get('unexpected_keys');model=model.cuda().eval().requires_grad_(False)
    for clip in CLIPS:
        c=DEV/clip;out=c/'identity_tracks';out.mkdir(exist_ok=False);manifest=json.loads((c/'input/rgb_manifest.json').read_text());entries=json.loads((c/'automatic_refined_inputs_v1/manifest.json').read_text())['entries'];N=len(manifest['frames']);masks=np.zeros((len(entries),N,352,352),bool)
        images=[Image.open(c/'input'/r['image']).convert('RGB') for r in manifest['frames']]
        for k,e in enumerate(entries):
            seed=c/'automatic_refined_inputs_v1'/(Path(e['image']).stem+'_mask.png');assert sha(seed)==e['refinement']['mask_sha256'];fi=e['source']['frame']
            for order in [list(range(fi,N)),list(range(fi,-1,-1))]:
                session=proc.init_video_session(inference_device='cuda',inference_state_device='cuda',dtype=torch.float32)
                with torch.inference_mode():
                    for step,f in enumerate(order):
                        im=images[f];inputs=proc(images=im,device='cuda',return_tensors='pt').to('cuda')
                        if step==0:proc.add_inputs_to_inference_session(inference_session=session,frame_idx=0,obj_ids=1,input_masks=np.asarray(Image.open(seed))>0,original_size=(960,960))
                        pred=model(inference_session=session,frame=inputs.pixel_values[0]);mask=proc.post_process_masks([pred.pred_masks],original_sizes=inputs.original_sizes,binarize=False)[0][0,0].cpu().numpy()>0;masks[k,f]=cv2.resize(mask.astype(np.uint8),(352,352),interpolation=cv2.INTER_NEAREST)>0
                del session;gc.collect();torch.cuda.empty_cache()
            path=out/f'track_{k:02d}.npz';np.savez_compressed(path,masks=masks[k]);dump(path.with_suffix('.json'),dict(rgb_manifest_sha256=sha(c/'input/rgb_manifest.json'),candidate_manifest_sha256=sha(c/'automatic_refined_inputs_v1/manifest.json'),implementation_sha256=sha(__file__),mask_npz_sha256=sha(path)))
        report=evidence(c,masks,entries);report.update(variable_length_frames=N,tracking_code_sha256=sha(__file__));dump(out/'report.json',report);render(c,masks);print('EPISODE_TRACKED',clip,N,flush=True)

def batch():
    for stage in ['hands','detect','tracks']:
        with open(ROOT/(stage+'.log'),'a') as log:subprocess.run(['tools/hand_mesh_env/bin/python','-m','perception.dev_full_episodes',stage],stdout=log,stderr=subprocess.STDOUT,check=True)
        print('EPISODE_STAGE',stage,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','hands','detect','tracks','batch']);a=p.parse_args();globals()[a.stage]()
