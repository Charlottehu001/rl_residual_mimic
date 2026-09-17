"""Small RGB-only hand baseline. One method/input per invocation, no GT."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import time
import subprocess
import zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import imageio.v2 as imageio

EDGES = [(0,s) for s in (1,5,9,13,17)] + [(s+i,s+i+1) for s in (1,5,9,13,17) for i in range(3)]
COLORS = ['#ff5555','#ffbf40','#55ee77','#40bbff','#df70ff']


def fetch_onnx(url):
    root = Path('tools/rgb_models/rtmpose'); root.mkdir(parents=True, exist_ok=True)
    target = root/(url.rsplit('/',1)[-1].removesuffix('.zip')+'.onnx')
    if target.exists(): return str(target)
    archive = target.with_suffix('.verified.zip')
    # urllib reads were truncated in this host; curl fails on incomplete transfer.
    subprocess.run(['curl','--fail','--location','--retry','2','--max-time','120',
                    url+'?rgb_hand_benchmark=1','--output',str(archive)],check=True)
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.endswith('/end2end.onnx')]
        if len(names)!=1: raise ValueError('Ambiguous model archive')
        target.write_bytes(z.read(names[0]))  # ZIP CRC verified; no paths extracted.
    return str(target)


def load_inputs(root):
    manifest = json.loads((root/'rgb_manifest.json').read_text())
    if manifest.get('protocol') != 'RGB_ONLY_ZERO_SHOT_V1' or manifest.get('annotation_payloads_read') is not False:
        raise ValueError('Requires isolated RGB-only inputs')
    for row in manifest['frames']:
        name = row['image']; path = root/name
        if not re.fullmatch(r'[0-9]{6}\.png', name) or path.is_symlink() or path.resolve().parent != root.resolve():
            raise ValueError('Unsafe image path')
    return manifest


class MediaPipeRunner:
    def __init__(self):
        import mediapipe as mp
        self.mp = mp; path = Path('tools/rgb_models/hand_landmarker.task')
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=4,
            min_hand_detection_confidence=.5, min_hand_presence_confidence=.5)
        self.model = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.meta = {'weights_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'source':'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
            'version':importlib.metadata.version('mediapipe'), 'mode':'independent IMAGE; no temporal tracking',
            'max_hands':4, 'detection_threshold':.5, 'presence_threshold':.5,
            'output':'21 2D landmarks and hand-local predicted 3D; no mesh, no object/world alignment'}
    def __call__(self, im):
        result = self.model.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.array(im)))
        hands = []
        for i, landmarks in enumerate(result.hand_landmarks):
            hands.append({'xy':[[p.x*im.width,p.y*im.height] for p in landmarks],
                'normalized_xyz':[[p.x,p.y,p.z] for p in landmarks],
                'hand_local_xyz':[[p.x,p.y,p.z] for p in result.hand_world_landmarks[i]],
                'handedness':result.handedness[i][0].category_name,
                'handedness_score':result.handedness[i][0].score,
                'point_scores':None, 'display_valid':[True]*21})
        return hands


class RTMPoseRunner:
    def __init__(self):
        from rtmlib import Hand
        import onnxruntime as ort
        mode = Hand.MODE['lightweight']; paths = {}
        for k in ('det','pose'):
            paths[k] = fetch_onnx(mode[k])
        self.model = Hand(det=paths['det'],pose=paths['pose'],backend='onnxruntime',device='cpu')
        # Limit threads explicitly rather than monopolizing all server CPUs.
        opts = ort.SessionOptions(); opts.intra_op_num_threads = 4; opts.inter_op_num_threads = 1
        for k, obj in [('det',self.model.det_model),('pose',self.model.pose_model)]:
            obj.session = ort.InferenceSession(paths[k], sess_options=opts, providers=['CPUExecutionProvider'])
        self.meta = {'version':importlib.metadata.version('rtmlib'), 'sources':{k:mode[k] for k in paths},
            'weights_sha256':{k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in paths.items()},
            'output':'21 2D landmarks only; NO 3D or mesh', 'display_point_threshold':.43,
            'empty_detection_policy':'return no hands; disable RTMLib default full-image fallback',
            'detector': 'RTMDet-nano hand', 'detection_threshold':.3, 'threads':4}
    def __call__(self, im):
        bgr = np.array(im)[:,:,::-1].copy(); boxes = self.model.det_model(bgr)
        if len(boxes) == 0: return []
        points, scores = self.model.pose_model(bgr, bboxes=boxes)
        return [{'xy':p.tolist(), 'point_scores':s.tolist(), 'display_valid':(s>=.43).tolist(),
                 'predicted_box':b.tolist(), 'handedness':'unknown'} for p,s,b in zip(points,scores,boxes)]


def draw_prediction(im, hands):
    canvas = im.copy(); d = ImageDraw.Draw(canvas); width = max(2, im.width//300)
    for h in hands:
        points = h['xy']; valid = h['display_valid']
        for a,b in EDGES:
            if valid[a] and valid[b]:
                d.line([tuple(points[a]),tuple(points[b])],fill=COLORS[(b-1)//4],width=width)
        for j,(x,y) in enumerate(points):
            if valid[j]: d.ellipse((x-width,y-width,x+width,y+width),fill='white')
    return canvas


def render(im, hands, title):
    canvas = draw_prediction(im, hands)
    # Fixed-size paired views, preserve aspect ratio.
    pair = Image.new('RGB',(1200,640),'#141a24'); draw = ImageDraw.Draw(pair)
    draw.text((12,10),title,fill='white')
    draw.text((12,32),'LEFT: RGB input | RIGHT: prediction | no GT | finger colors, not confidence',fill='white')
    for i, img in enumerate((im,canvas)):
        scaled = ImageOps.contain(img,(590,565)); pair.paste(scaled,(i*600+(600-scaled.width)//2,62+(565-scaled.height)//2))
    if not hands: draw.text((620,60),'NO HAND DETECTED (failure retained)',fill='#ff5555')
    return pair


def main():
    p = argparse.ArgumentParser(); p.add_argument('--method',choices=['mediapipe','rtmpose'],required=True)
    p.add_argument('--input',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    args = p.parse_args(); manifest = load_inputs(args.input)
    if args.output.exists(): raise ValueError('Refusing to overwrite experiment')
    runner = MediaPipeRunner() if args.method=='mediapipe' else RTMPoseRunner()
    args.output.mkdir(parents=True); records = []; tiles = []
    # Warmup on first frozen sample; no result-dependent selection.
    runner(Image.open(args.input/manifest['frames'][0]['image']).convert('RGB'))
    sequence=manifest.get('sequence_contiguous',False)
    fps=manifest['playback_fps'] if sequence else 12
    preview_indices=set(np.linspace(0,len(manifest['frames'])-1,min(6,len(manifest['frames'])),dtype=int)) if sequence else set(range(len(manifest['frames'])))
    with imageio.get_writer(args.output/'review.mp4', fps=fps, codec='libx264', macro_block_size=1) as video:
        for frame_index,row in enumerate(manifest['frames']):
            path = args.input/row['image']; im = Image.open(path).convert('RGB')
            if 'input_sha256' in row and hashlib.sha256(path.read_bytes()).hexdigest()!=row['input_sha256']:
                raise ValueError('Frozen input changed')
            start = time.perf_counter(); hands = runner(im); ms = (time.perf_counter()-start)*1000
            for h in hands:
                if np.asarray(h['xy']).shape!=(21,2) or not np.isfinite(h['xy']).all(): raise ValueError('Invalid predicted points')
            record = {'image':row['image'],'source':row['source_rgb_member'],
                'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'latency_ms':ms,'hands':hands}
            records.append(record)
            mode_label='consecutive frames; independent inference' if sequence else 'SLIDESHOW, not tracking'
            pair = render(im,hands,f'{args.method} | frame {path.stem} | hands={len(hands)} | {ms:.1f} ms | '+mode_label)
            pair.save(args.output/(path.stem+'_overlay.png'))
            for _ in range(1 if sequence else 12): video.append_data(np.array(pair))
            if frame_index in preview_indices: tiles.append(pair.resize((600,320)))
            print(json.dumps({'frame':path.stem,'hands':len(hands),'ms':round(ms,2)}),flush=True)
    preview = Image.new('RGB',(1200,320*((len(tiles)+1)//2)),'#141a24')
    for i,tile in enumerate(tiles): preview.paste(tile,((i%2)*600,(i//2)*320))
    preview.save(args.output/'overview.png')
    result = {'method':args.method,'metadata':runner.meta,'gt_inputs_used':False,'network_finetuned':False,
        'camera_parameters_used':False,'pretraining_overlap':'unknown; NOT claimed unseen',
        'dataset':manifest.get('dataset','HOT3D familiar development clip'),
        'manifest_sha256':hashlib.sha256((args.input/'rgb_manifest.json').read_bytes()).hexdigest(),
        'sequence_contiguous':sequence,'playback_fps':fps,'cadence_note':manifest.get('cadence_note','slideshow only'),
        'frames':records,'summary':{'images':len(records),'images_with_predictions':sum(bool(r['hands']) for r in records),
        'predicted_hands':sum(len(r['hands']) for r in records),'median_latency_ms':float(np.median([r['latency_ms'] for r in records]))},
        'limits':['Detection count is NOT accuracy or recall.','Slideshow does not measure tracking quality.',
                  'Models use different detectors and outputs; not an isolated pose-regressor ranking.',
                  'No verified 3D contact, metric scale or world trajectory.']}
    (args.output/'report.json').write_text(json.dumps(result,indent=2))
    with imageio.get_reader(args.output/'review.mp4') as reader:
        assert reader.count_frames()==(1 if sequence else 12)*len(records)
    print('[RESULT]',json.dumps(result['summary']),flush=True)
    if args.method == 'mediapipe': runner.model.close()


if __name__=='__main__': main()
