"""Learned stereo matching (FoundationStereo, arXiv 2501.09898, tools/FoundationStereo) on the rectified pairs written by
perception/mv/stereo_depth.py --save. No ground truth. Left-right consistency check invalidates occluded / unmatched pixels.
Run with tools/foundationstereo_env/bin/python:
    python perception/mv/stereo_learned.py artifacts/mv/<case>/stereo [--model 23-51-11] [--iters 32] [--lr_px 1.0]
Writes <frame>_depth_learned.png (uint16 mm, 0 = invalid).
"""
import argparse, glob, os, sys, time
import cv2, numpy as np, torch
FS = os.path.abspath('tools/FoundationStereo'); sys.path.insert(0, FS)
from omegaconf import OmegaConf
from core.utils.utils import InputPadder
from core.foundation_stereo import FoundationStereo

ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--model', default='23-51-11'); ap.add_argument('--iters', type=int, default=32)
ap.add_argument('--lr_px', type=float, default=1.0); a = ap.parse_args()
ck = f'{FS}/pretrained_models/pretrained_models/{a.model}/model_best_bp2.pth'
cfg = OmegaConf.load(os.path.dirname(ck) + '/cfg.yaml')
if 'vit_size' not in cfg: cfg['vit_size'] = 'vitl'
cfg['valid_iters'] = a.iters
torch.autograd.set_grad_enabled(False)
model = FoundationStereo(cfg); model.load_state_dict(torch.load(ck, weights_only=False)['model']); model.cuda().eval()

def disp_of(l, r):
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x)).cuda().float()[None].permute(0, 3, 1, 2)
    i0, i1 = t(l), t(r); pad = InputPadder(i0.shape, divis_by=32, force_square=False); i0, i1 = pad.pad(i0, i1)
    with torch.amp.autocast('cuda', enabled=True):
        d = model.forward(i0, i1, iters=a.iters, test_mode=True)
    return pad.unpad(d.float())[0, 0].cpu().numpy()

for f in sorted(glob.glob(a.dir + '/*_rgb.png')):
    n = f[:-8]; t0 = time.time()
    l = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); r = cv2.imread(n + '_right.png')
    r = cv2.cvtColor(r, cv2.COLOR_BGR2RGB)
    cam = np.load(n + '_cam.npz'); fpx, b = cam['K'][0, 0], float(cam['baseline_m'])
    dl = disp_of(l, r)
    dr = disp_of(r[:, ::-1], l[:, ::-1])[:, ::-1]            # disparity of the right view (mirror trick)
    H, W = dl.shape; xs = np.arange(W)[None].repeat(H, 0); xr = xs - dl
    ok = (dl > 0.5) & (xr >= 0)
    drs = cv2.remap(dr, xr.astype(np.float32), np.arange(H, dtype=np.float32)[:, None].repeat(W, 1), cv2.INTER_LINEAR)
    ok &= np.abs(drs - dl) < a.lr_px
    ok &= cv2.remap((r.sum(2) > 0).astype(np.float32), xr.astype(np.float32), np.arange(H, dtype=np.float32)[:, None].repeat(W, 1), cv2.INTER_NEAREST) > 0
    depth = np.where(ok, fpx * b / np.maximum(dl, 0.5), 0)
    cv2.imwrite(n + '_depth_learned.png', np.clip(depth * 1000, 0, 65535).astype(np.uint16))
    print(os.path.basename(n), 'valid %.0f %%' % (100 * ok.mean()), '%.1f s' % (time.time() - t0), flush=True)
