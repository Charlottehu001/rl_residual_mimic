"""Display locked HandFlow versus existing HaWoR; no GT, fitting or robot commands."""
import argparse
import json
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from perception.handflow_baseline import ROOT, SOURCE, OUT, sha, dump


def overlay(im, vertices, faces, intr):
    if not np.isfinite(vertices).all() or np.any(vertices[:,2] <= 0):
        return im.copy(), False
    uv=vertices[:,:2]/vertices[:,2:3]*intr[:2]+intr[2:]
    if not np.isfinite(uv).all() or np.max(np.abs(uv))>1e6:
        return im.copy(), False
    polys=np.round(uv[faces]).astype(np.int32)
    arr=np.array(im);mask=np.zeros(arr.shape[:2],np.uint8)
    for poly in polys:
        cv2.fillConvexPoly(mask,poly,255)
    arr[mask>0]=(arr[mask>0]*.55+np.array([45,180,255])*.45).astype(np.uint8)
    for poly in polys[::3]:
        cv2.polylines(arr,[poly],True,(45,170,240),1,cv2.LINE_AA)
    return Image.fromarray(arr),True


def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--video',action='store_true');parser.add_argument('--author-camera',action='store_true');args=parser.parse_args()
    if args.author_camera:
        OUT=ROOT/'artifacts/rgb_only/handflow_baseline_f600_v1'
    lock=json.loads((OUT/'prediction_lock.json').read_text())
    assert sha(OUT/'predictions.npz')==lock['predictions_sha256']
    data=np.load(OUT/'predictions.npz',allow_pickle=False)
    intr=np.load(OUT/'intrinsics.npy',allow_pickle=False)
    protocol=json.loads((OUT/'protocol.json').read_text())
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
    rows=json.loads((ROOT/'artifacts/rgb_only/contact_cylinder_v1/inputs.json').read_text())['instances']
    boxes={r['frame']:r['predicted_box'] for r in rows if r['side']=='Right'}
    out=OUT/'review';out.mkdir(exist_ok=True)
    fps=float(json.loads((SOURCE/'rgb_manifest.json').read_text())['playback_fps'])
    video_name='synchronized_30fps.mp4'
    writer=imageio.get_writer(out/video_name,fps=fps,codec='libx264',macro_block_size=1) if args.video else None
    records=[]
    for fi in (range(150) if args.video else [0,75,149]):
        p=SOURCE/protocol['frames'][fi]['image'];assert sha(p)==protocol['frames'][fi]['sha256']
        im=Image.open(p).convert('RGB')
        path=ROOT/'artifacts/rgb_only/contact_cylinder_v1/hawor_native_crop'/f'{fi:06d}_predicted_mesh.npz'
        old=np.load(path,allow_pickle=False);idx=np.flatnonzero(old['right']==1);assert len(idx)==1
        v=old['vertices'][idx[0]]+old['camera_translation'][idx[0]]
        pics=[im,overlay(im,v,old['faces'],np.load(ROOT/'artifacts/rgb_only/handflow_baseline_v1/intrinsics.npy'))[0],overlay(im,data['vertices'][fi],data['faces'],intr)[0]]
        b=np.asarray(boxes[fi]);center=(b[:2]+b[2:])/2;size=max(b[2:]-b[:2])*2.2
        crop=tuple(np.r_[center-size/2,center+size/2].astype(int))
        board=Image.new('RGB',(1440,560),'#152332');d=ImageDraw.Draw(board)
        for col,(pic,label) in enumerate(zip(pics,['原图 / 右手','HaWoR / 作者裁剪','HandFlow / 作者裁剪'])):
            tile=ImageOps.contain(pic.crop(crop),(470,470));board.paste(tile,(col*480+5,45))
            d.text((col*480+8,8),label,font=font)
        d.text((10,524),f'帧 {fi} | 蓝色是预测网格；各自预设相机；无标注输入、无位置拟合；不代表接触准确',font=font)
        if fi in [0,75,149]:board.save(out/f'{fi:06d}.jpg',quality=95)
        if writer:writer.append_data(np.array(board))
        records.append(dict(frame=fi,hawor_sha256=sha(path),positive_depth=bool((data['vertices'][fi,:,2]>0).all())))
    if writer:
        writer.close()
        with imageio.get_reader(out/video_name) as r:
            count=sum(1 for _ in r)
        assert count==150
        dump(out/'report_30fps.json',dict(decoded_frames=count,fps=fps,frame_count=150,
             interpretation='Qualitative projection only; distinct author crops, assumed intrinsics; no GT accuracy claim',frames=records))
    print('REVIEW READY',str(out))


if __name__=='__main__':main()
