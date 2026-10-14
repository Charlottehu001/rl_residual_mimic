"""Class-free short-window point-motion audit. No object identity/contact claims."""
import argparse
import json
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from perception.category_free_candidates import ROOT, OUT, FONT, sha

DEST = ROOT / 'interaction_motion_v1'

def hand_distance(points, boxes):
    if not len(points) or not boxes:
        return float('inf')
    distances = []
    for box in boxes:
        dx = np.maximum(np.maximum(box[0] - points[:, 0], points[:, 0] - box[2]), 0)
        dy = np.maximum(np.maximum(box[1] - points[:, 1], points[:, 1] - box[3]), 0)
        distances.append(float(np.median(np.hypot(dx, dy))))
    return min(distances)

def outside_hands(points, boxes):
    keep = np.ones(len(points), dtype=bool)
    for b in boxes:
        keep &= ~((points[:, 0] >= b[0] - 10) & (points[:, 0] <= b[2] + 10) &
                  (points[:, 1] >= b[1] - 10) & (points[:, 1] <= b[3] + 10))
    return keep

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, required=True, choices=[0, 30, 60, 90, 120])
    args = parser.parse_args()
    cv2.setNumThreads(4)
    cv2.setRNGSeed(0)
    start = args.start
    folder = DEST / f'{start:06d}'
    folder.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((ROOT / 'input/rgb_manifest.json').read_text())
    loc = json.loads((ROOT / 'locator/report.json').read_text())
    assert manifest['annotation_payloads_read'] is False and loc['gt_inputs_used'] is False
    assert loc['manifest_sha256'] == sha(ROOT / 'input/rgb_manifest.json')
    proposal_path = OUT / f'{start:06d}/report.json'
    proposal = json.loads(proposal_path.read_text())
    assert proposal['selected_target'] is None
    protocol = dict(start=start, length=30, class_prompt=False, manual_target=False,
        manual_hand=False, input_window_previously_manual=True, gt_used=False, network_training=False,
        uses_future_frames=True, prediction_source_sha256=sha(proposal_path),
        frame_size=[704, 704], minimum_points=6, forward_backward_px=1.5,
        motion_residual_px=2., hand_distance_px=50., min_evidence_frames=5,
        background_method='RANSAC homography on tracked points outside either predicted hand box',
        limitations=['2D residual is not 3D object motion; parallax and lens distortion remain',
                     'Points are not replenished; loss is retained; hands can be ranked as candidates',
                     'Offline window ranking uses future frames, not online recognition',
                     'Candidate IDs are per-window, not persistent object identities'])
    (folder / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    frames, gray, boxes = [], [], []
    for i in range(start, start + 30):
        row = manifest['frames'][i]
        assert row['image'] == f'{i:06d}.png'
        p = ROOT / 'input' / row['image']
        assert not p.is_symlink() and sha(p) == row['input_sha256']
        assert loc['frames'][i]['input_sha256'] == row['input_sha256']
        rgb = np.asarray(Image.open(p).convert('RGB'))
        assert rgb.shape[0] == rgb.shape[1], 'Do not nonuniformly stretch images'
        scale = 704 / rgb.shape[1]
        rgb = cv2.resize(rgb, (704, 704))
        frames.append(rgb)
        gray.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        boxes.append([np.array(h['predicted_box']) * scale for h in loc['frames'][i]['hands']])
    pts = cv2.goodFeaturesToTrack(gray[0], maxCorners=2500, qualityLevel=.005, minDistance=4, blockSize=5)
    if pts is None:
        raise RuntimeError('No points; cannot infer motion')
    pts = pts.reshape(-1, 2)
    histories = [pts.copy()]
    live = np.ones(len(pts), dtype=bool)
    lives = [live.copy()]
    residuals = [np.full(len(pts), np.nan)]
    background = []
    memberships = []
    for item in proposal['candidates']:
        p = proposal_path.parent / item['mask']
        assert sha(p) == item['mask_sha256']
        mask = cv2.resize(np.asarray(Image.open(p)), (704, 704), interpolation=cv2.INTER_NEAREST) > 0
        xy = np.rint(pts).astype(int).clip(0, 703)
        memberships.append(mask[xy[:, 1], xy[:, 0]])
    lk = dict(winSize=(25, 25), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    for step in range(1, 30):
        ids = np.flatnonzero(live)
        current = histories[-1].copy()
        residual = np.full(len(pts), np.nan)
        stats = dict(frame=start + step, homography_valid=False, support=0, inliers=0)
        if len(ids):
            a = current[ids].astype(np.float32).reshape(-1, 1, 2)
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(gray[step - 1], gray[step], a, None, **lk)
            back, sb, _ = cv2.calcOpticalFlowPyrLK(gray[step], gray[step - 1], nxt, None, **lk)
            b = nxt.reshape(-1, 2)
            ok = (st.ravel() == 1) & (sb.ravel() == 1) & (np.linalg.norm(back - a, axis=2).ravel() < 1.5)
            ok &= np.isfinite(b).all(1) & (b >= 0).all(1) & (b < 704).all(1)
            live[ids[~ok]] = False
            ids = ids[ok]
            source = a.reshape(-1, 2)[ok]
            dest = b[ok]
            current[ids] = dest
            bg = outside_hands(source, boxes[step - 1]) & outside_hands(dest, boxes[step])
            stats['support'] = int(bg.sum())
            if bg.sum() >= 30:
                H, inliers = cv2.findHomography(source[bg], dest[bg], cv2.RANSAC, 2.)
                if H is not None and np.isfinite(H).all() and inliers.sum() >= 20:
                    projected = cv2.perspectiveTransform(source[None], H)[0]
                    residual[ids] = np.linalg.norm(dest - projected, axis=1)
                    stats.update(homography_valid=True, inliers=int(inliers.sum()))
        histories.append(current)
        lives.append(live.copy())
        residuals.append(residual)
        background.append(stats)
    summaries = []
    for cid, membership in enumerate(memberships):
        records = []
        for step in range(1, 30):
            valid = membership & lives[step] & np.isfinite(residuals[step])
            count = int(valid.sum())
            motion = float(np.median(residuals[step][valid])) if count >= 6 else None
            distance = hand_distance(histories[step][valid], boxes[step]) if count >= 6 else float('inf')
            evidence = motion is not None and motion >= 2 and distance <= 50
            records.append(dict(frame=start + step, points=count, median_residual_px=motion,
                                hand_distance_px=distance if np.isfinite(distance) else None, evidence=bool(evidence)))
        n = sum(r['evidence'] for r in records)
        summaries.append(dict(candidate_id=cid, seed_points=int(membership.sum()), evidence_frames=n,
                              supported_frames=sum(r['median_residual_px'] is not None for r in records),
                              passes_exploratory_gate=n >= 5, records=records))
    ranked = sorted(summaries, key=lambda r: (-r['evidence_frames'], -r['supported_frames'], r['candidate_id']))
    top = ranked[:4]
    colors = [(0, 255, 140), (255, 180, 30), (50, 190, 255), (255, 80, 200)]
    font = ImageFont.truetype(FONT, 18)
    panels = []
    with imageio.get_writer(folder / 'motion.mp4', fps=30, codec='libx264', macro_block_size=1) as writer:
        for step, rgb in enumerate(frames):
            canvas = Image.new('RGB', (1104, 780), '#152331')
            overlay = rgb.copy()
            for rank, item in enumerate(top):
                cid = item['candidate_id']
                points = histories[step][memberships[cid] & lives[step]]
                for point in points:
                    cv2.circle(overlay, tuple(np.rint(point).astype(int)), 3, colors[rank], -1)
            canvas.paste(Image.fromarray(overlay), (0, 76))
            d = ImageDraw.Draw(canvas)
            d.text((12, 8), f'帧{start + step}：全候选短窗运动诊断；未指定操作对象', font=font, fill='white')
            d.text((12, 38), '彩点=存活纹理点，不是物体轮廓；排序使用整个30帧窗口', font=font, fill='#ffdf91')
            for rank, item in enumerate(top):
                d.text((720, 100 + rank * 130), f'候选 #{item["candidate_id"]}\n运动+近手证据 {item["evidence_frames"]}/29\n初始点 {item["seed_points"]}', font=font, fill=colors[rank])
            d.text((715, 650), '二维运动不证明真实接触\n背景视差/手臂仍可能误选\n窗口之间尚未关联身份', font=font, fill='white')
            writer.append_data(np.asarray(canvas))
            if step in [0, 14, 29]:
                canvas.save(folder / f'frame_{start + step:06d}.jpg', quality=92)
                panels.append(canvas.resize((736, 520)))
    with imageio.get_reader(folder / 'motion.mp4') as reader:
        decoded = sum(1 for _ in reader)
    assert decoded == 30
    board = Image.new('RGB', (736 * 3, 520))
    for i, panel in enumerate(panels):
        board.paste(panel, (i * 736, 0))
    board.save(folder / 'overview.jpg', quality=92)
    report = dict(protocol=protocol, candidates=ranked, background=background, decoded_frames=decoded,
                  accepted_object_identity=None, initial_points=len(pts), final_points=int(live.sum()))
    (folder / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(start=start, candidates=len(ranked), passing=sum(r['passes_exploratory_gate'] for r in ranked),
                         top=[{k:v for k,v in r.items() if k != 'records'} for r in top], decoded=decoded)), flush=True)

if __name__ == '__main__':
    main()
