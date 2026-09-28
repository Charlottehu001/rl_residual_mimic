"""Staged, RGB-only HandFlow integration using official inference modules.

No world trajectory is produced. Camera intrinsics are an explicit assumption.
"""
import argparse
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'tools/HandFlow'
SOURCE = ROOT / 'artifacts/rgb_only/contact_cylinder_v1/input'
OUT = ROOT / 'artifacts/rgb_only/handflow_baseline_v1'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def setup():
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    os.environ['HAMER_CKPT'] = str(ROOT/'tools/hamer/_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    os.environ['DETECTOR_CKPT'] = str(ROOT/'tools/WiLoR/pretrained_models/detector.pt')
    os.environ['HANDFLOW_NORMALIZATION_STATS'] = str(REPO/'weights/normalization_stats.npz')
    os.environ['MANO_ROOT'] = str(ROOT/'tools/mano')
    if not hasattr(inspect, 'getargspec'):
        inspect.getargspec = inspect.getfullargspec
    for k, v in {'bool':bool, 'int':int, 'float':float, 'complex':complex, 'object':object, 'str':str, 'unicode':str}.items():
        if k not in np.__dict__:
            setattr(np, k, v)
    sys.path.insert(0, str(ROOT/'tools/handflow_deps'))
    sys.path.insert(0, str(ROOT/'tools/handflow_manopth'))
    sys.path.insert(0, str(REPO))
    torch.set_num_threads(4)
    torch.manual_seed(20260925)
    np.random.seed(20260925)


def load_frontend(hamer_ckpt, detector_ckpt, device):
    from hamer.configs import get_config
    from hamer.models.hamer import HAMER
    from ultralytics import YOLO
    cfg = get_config(str(ROOT/'tools/hamer/_DATA/hamer_ckpts/model_config.yaml'))
    cfg.defrost()
    cfg.MANO.MODEL_PATH = str(ROOT/'tools/mano')
    cfg.MANO.DATA_DIR = str(ROOT/'tools/mano')
    cfg.MANO.MEAN_PARAMS = str(ROOT/'tools/hamer/_DATA/data/mano_mean_params.npz')
    cfg.MODEL.BBOX_SHAPE = [192,256]
    cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS', None)
    cfg.MODEL.pop('PRETRAINED_WEIGHTS_INIT_REGRESSION', None)
    cfg.freeze()
    model = HAMER(cfg, init_renderer=False)
    state = torch.load(hamer_ckpt, map_location='cpu', weights_only=False, mmap=True)['state_dict']
    result = model.load_state_dict(state, strict=False)
    if set(dict(model.named_parameters())).intersection(result.missing_keys):
        raise RuntimeError('Missing learned HaMeR weights')
    detector = YOLO(detector_ckpt).to(device)
    return detector, model.to(device).eval(), cfg


def validate_rgb_paths(source, manifest):
    """Reject non-RGB payloads before opening any referenced file."""
    if manifest.get('annotation_payloads_read') is not False:
        raise ValueError('Expected an explicit RGB-only manifest')
    names=[r['image'] for r in manifest['frames']]
    if len(names)!=150 or len(set(names))!=150:
        raise ValueError('Expected 150 unique frames')
    if any(not re.fullmatch(r'\d{6}\.png',name) for name in names):
        raise ValueError('Only numbered PNG images are allowed')
    paths=[source/name for name in names]
    if any(p.is_symlink() or p.resolve().parent!=source.resolve() for p in paths):
        raise ValueError('RGB paths must stay within the input directory')
    return paths


def prepare():
    from utils.online_hamer import OnlineHaMeRPipeline
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'frontend.pt').exists():
        raise FileExistsError('Prepared features already exist')
    manifest_path = SOURCE/'rgb_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['annotation_payloads_read'] is False
    rows = manifest['frames']
    assert len(rows) == 150
    paths = validate_rgb_paths(SOURCE, manifest)
    for p, r in zip(paths, rows):
        assert p.parent == SOURCE and sha(p) == r['input_sha256']
    protocol = dict(source=str(SOURCE.relative_to(ROOT)), frames=[dict(image=p.name,sha256=sha(p)) for p in paths],
                    source_manifest_sha256=sha(manifest_path), side='right', seed=20260925,
                    code_commit=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
                    checkpoint_sha256=sha(REPO/'weights/handflow_denoiser.pt'),
                    stats_sha256=sha(REPO/'weights/normalization_stats.npz'),
                    checkpoint_revision='3ca50e4afececc8a7bc361b74954c77307bd0a5f',
                    annotation_inputs=False, training=False, camera='Assumed fx=fy=hypot(W,H); principal point=image center',
                    world_trajectory=False, scope='150-frame right-hand integration; no GT score or five-model ranking update',
                    preprocessing='Official online frontend with predicted detector boxes; differs from prior shared-crop evaluation',
                    missing_frames='Official model may generate motion for absent detections; report detection mask separately')
    if (OUT/'protocol.json').exists():
        assert json.loads((OUT/'protocol.json').read_text()) == protocol
    else:
        dump(OUT/'protocol.json', protocol)  # Freeze before image/model inference.
    frames = [cv2.imread(str(p)) for p in paths]
    h,w = frames[0].shape[:2]
    intr = np.array([np.hypot(w,h)]*2+[w/2,h/2], dtype=np.float32)
    OnlineHaMeRPipeline._setup_models = staticmethod(load_frontend)
    online = OnlineHaMeRPipeline(device='cuda', hamer_batch_size=4)
    with torch.inference_mode():
        data = online.process_sequence(frames, [intr]*len(frames), target_side='right')
    torch.save(data, OUT/'frontend.pt')
    np.save(OUT/'intrinsics.npy', intr)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
    board = Image.new('RGB',(1280,850),'#152332');d=ImageDraw.Draw(board)
    d.text((16,10),'HandFlow 输入检查：原图 → 图像预测手框 → 实际手部裁剪',font=font)
    for row, fi in enumerate([0,75,149]):
        im=Image.fromarray(cv2.cvtColor(frames[fi],cv2.COLOR_BGR2RGB));di=ImageDraw.Draw(im)
        if data['detection_valid'][fi]:
            di.rectangle(data['bbox_xyxy'][fi].tolist(),outline='lime',width=4)
        im.thumbnail((790,240));board.paste(im,(16,55+row*260))
        crop=data['crop_images'][fi].permute(1,2,0).numpy()
        board.paste(Image.fromarray(crop).resize((240,240)),(820,55+row*260))
        d.text((1080,80+row*260),f'帧 {fi}\n预测右手\n256×256',font=font)
    board.save(OUT/'input_crops.jpg',quality=95)
    dump(OUT/'input_report.json',dict(frames=150, detected=int(data['detection_valid'].sum()),
         frontend_sha256=sha(OUT/'frontend.pt'), intrinsics=intr.tolist(), annotation_inputs=False))
    print('PREPARED', OUT, flush=True)


def camera_variant():
    """Author default camera sensitivity check, frozen before new predictions."""
    base=ROOT/'artifacts/rgb_only/handflow_baseline_v1'
    old=json.loads((base/'input_report.json').read_text())
    assert sha(base/'frontend.pt')==old['frontend_sha256']
    OUT.mkdir(parents=True,exist_ok=False)
    data=torch.load(base/'frontend.pt',map_location='cpu',weights_only=False)
    intr=np.load(base/'intrinsics.npy').copy()
    ratio=600.0/intr[:2]
    data['crop_intrinsics'][:,:2]*=torch.from_numpy(ratio)
    intr[:2]=600.0
    protocol=json.loads((base/'protocol.json').read_text())
    protocol.update(camera='Author demo default fx=fy=600; image center',
                    parent_protocol_sha256=sha(base/'protocol.json'),
                    intervention='Only focal assumption and derived crop focal changed; RGB features, keypoints, boxes unchanged',
                    selection='Fixed official demo default, not optimized to RGB or GT')
    dump(OUT/'protocol.json',protocol)
    torch.save(data,OUT/'frontend.pt');np.save(OUT/'intrinsics.npy',intr)
    dump(OUT/'input_report.json',dict(old,frontend_sha256=sha(OUT/'frontend.pt'),intrinsics=intr.tolist()))
    print('CAMERA VARIANT FROZEN',OUT)


def infer():
    from omegaconf import OmegaConf
    import model.feature_extractors.hamer_extractor as he
    he._HAMER_ROOT=ROOT/'tools/hamer'
    from model.flow_matching.denoiser import HandPoseDenoiser
    from utils.inference_utils import split_sequence_into_windows, run_fm_inference_with_overlap
    from utils.mano_utils import MANOForwardKinematics
    result_path=OUT/'predictions.npz'
    if result_path.exists():
        raise FileExistsError(result_path)
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert sha(REPO/'weights/handflow_denoiser.pt')==protocol['checkpoint_sha256']
    assert sha(REPO/'weights/normalization_stats.npz')==protocol['stats_sha256']
    assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==protocol['code_commit']
    report=json.loads((OUT/'input_report.json').read_text())
    assert sha(OUT/'frontend.pt')==report['frontend_sha256']
    cfg=OmegaConf.merge(OmegaConf.load(REPO/'configs/model.yaml'),OmegaConf.load(REPO/'configs/inference.yaml'))
    # The official overlap path consumes cached image tokens; backbone is not called.
    cfg.model.hamer.checkpoint=None
    den=HandPoseDenoiser(cfg)
    state=torch.load(REPO/'weights/handflow_denoiser.pt',map_location='cpu',weights_only=True)
    state=state.get('module',state)
    state={k.removeprefix('module.'):v for k,v in state.items()}
    loaded=den.load_state_dict(state,strict=False)
    missing=[k for k in loaded.missing_keys if not k.startswith('hamer_backbone.')]
    if missing or loaded.unexpected_keys:
        raise RuntimeError(str((missing,loaded.unexpected_keys)))
    # Prevent accidental use of uninitialized backbone; features came from checked frontend.
    class ForbiddenBackbone(torch.nn.Module):
        def forward(self,*args,**kwargs):
            raise RuntimeError('Use frozen cached frontend features only')
    den.hamer_backbone=ForbiddenBackbone()
    den=den.cuda().eval().requires_grad_(False)
    data=torch.load(OUT/'frontend.pt',map_location='cpu',weights_only=False)
    t=len(data['sides'])
    with torch.inference_mode():
        tokens=den.frame_compressor(data['backbone_features'].cuda().unsqueeze(0)).squeeze(0)
        batch={'mano_params':torch.zeros(1,t,48),'mano_trans':torch.zeros(1,t,3),'mano_betas':torch.zeros(1,10),
               'padding_mask':torch.zeros(1,t,dtype=torch.bool),'images':data['crop_images'].unsqueeze(0),
               'hamer_landmarks':data['hamer_landmarks'].unsqueeze(0),'crop_intrinsics':data['crop_intrinsics'].unsqueeze(0),
               'hamer_confidence':data['hamer_confidence'].unsqueeze(0),'image_tokens':tokens.unsqueeze(0),
               'side':['right'],'source':['custom']}
        win,_=split_sequence_into_windows(batch,16,14,'cuda')
        win={k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in win.items()}
        pose,trans,betas=run_fm_inference_with_overlap(den,den,win,16,2,3,'cuda',overlap_method='vblend')
        fk=MANOForwardKinematics(str(ROOT/'tools/mano'),torch.device('cuda'))
        vertices=fk.verts(pose,betas,trans,['right']*len(pose)).cpu().numpy()/1000
        assert len(vertices)>=t and np.isfinite(vertices).all()
        np.savez_compressed(result_path,vertices=vertices[:t],pose=pose.cpu().numpy()[:t],
                            translation=trans.cpu().numpy()[:t],betas=betas.cpu().numpy()[:t],
                            faces=fk.get_faces('right'),detected=data['detection_valid'].numpy())
    dump(OUT/'prediction_lock.json',dict(predictions_sha256=sha(result_path),protocol_sha256=sha(OUT/'protocol.json'),
         frontend_sha256=sha(OUT/'frontend.pt'),frames=t,raw_output_frames=len(vertices),
         missing_learned_keys=missing,unexpected_keys=loaded.unexpected_keys,world_trajectory=False))
    print('PREDICTIONS LOCKED',t,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','camera_variant','infer'])
    parser.add_argument('--author-camera',action='store_true')
    args=parser.parse_args()
    if args.author_camera:
        OUT=ROOT/'artifacts/rgb_only/handflow_baseline_f600_v1'
    if args.stage=='prepare' and args.author_camera:
        parser.error('Use camera_variant to preserve the original frozen frontend')
    if args.stage=='camera_variant' and not args.author_camera:
        parser.error('camera_variant requires --author-camera')
    setup()
    {'prepare':prepare,'camera_variant':camera_variant,'infer':infer}[args.stage]()
