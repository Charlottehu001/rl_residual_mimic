"""Camera-frame MINT decoding and identical translucent rasterization for all methods."""
import argparse,json,sys
from pathlib import Path
import numpy as np,cv2,torch,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageOps,ImageFont
from perception.hand_benchmark import load_inputs
REPO=Path(__file__).resolve().parents[1];MINT=REPO/'tools/wuji-ego-mint'
def overlay(im,vertices,faces,K):
 arr=np.asarray(im).copy();mask=np.zeros(arr.shape[:2],np.uint8)
 for v in vertices:
  proj=v@K.T;z=proj[:,2];uv=proj[:,:2]/np.maximum(z[:,None],1e-6);valid=(z[faces]>.01).all(1)&np.isfinite(uv[faces]).all((1,2))
  for tri in uv[faces[valid]]:
   # Avoid integer overflows for far outside-image predictions.
   cv2.fillConvexPoly(mask,np.clip(tri,-100000,100000).astype(np.int32),255)
 keep=mask>0;arr[keep]=(arr[keep]*.6+np.array([80,200,245])*.4).astype(np.uint8);contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(arr,contours,-1,(0,235,245),2);return Image.fromarray(arr)
def main():
 p=argparse.ArgumentParser();p.add_argument('--example',default='epic_P03_02');a=p.parse_args();root=REPO/'artifacts/rgb_only/hand_bench';base=root/'expanded_v1';src=base/'inputs'/a.example;out=root/'mint_v1'/(a.example+'_w32');review=out/'review';review.mkdir(exist_ok=True);m=load_inputs(src);pred=np.load(out/'prediction.npz');sys.path.insert(0,str(MINT/'eval/model_effect'))
 # Point author decoder at the user's already licensed MANO files; no new download.
 from visualization.reproj_core import mano,geometry
 mano._MANO_RIGHT_DIR=REPO/'tools/mano';mano._MANO_LEFT_DIR=REPO/'tools/mano';mano._MANO_DIR=REPO/'tools/mano'
 from inference.engine import _ensure_model_train_on_path
 _ensure_model_train_on_path();from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
 frames=pred['hand'].shape[0];assert frames==150;present=pred['hand_confidence']>=.5;v_all=[];j_all=[]
 for side in range(2):
  h=pred['hand'][:,side*109:(side+1)*109];assert np.isfinite(h).all();dec=mano.decode_hand_6d(h[:,:3],h[:,3:9],h[:,9:99],h[:,99:],bool(side));v,j=mano.run_mano(dec['trans'],dec['rot'],dec['hand_pose'],dec['betas'],bool(side));assert np.isfinite(v).all();v_all.append(v);j_all.append(j)
 vertices=np.stack(v_all,axis=1);joints=np.stack(j_all,axis=1);im0=Image.open(src/'000000.png');W,H=im0.size
 _,K=pose_encoding_to_extri_intri(torch.from_numpy(pred['pose_enc'])[None],image_size_hw=(H,W));K=K[0].numpy();faces=mano._get_mano_model(True).faces
 np.savez_compressed(out/'decoded_camera_meshes.npz',vertices=vertices,joints=joints,present=present,K=K,faces=faces);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',23)
 for i in range(150):
  if present[i].any():np.savez_compressed(out/f'{i:06d}_predicted_mesh.npz',vertices=vertices[i,present[i]],camera_translation=np.zeros((int(present[i].sum()),3)),right=np.flatnonzero(present[i]),faces=faces,K=K[i])
 with imageio.get_writer(review/'comparison.mp4',fps=m['playback_fps'],codec='libx264',macro_block_size=1) as video:
  for i in range(150):
   im=Image.open(src/f'{i:06d}.png').convert('RGB');pics=[im];labels=['RGB input']
   for method in ['wilor','hawor']:
    candidate=root/'temporal_v1/meshes'/a.example/method;folder=candidate if (candidate/'report.json').exists() and 'summary' in json.loads((candidate/'report.json').read_text()) else base/'meshes'/a.example/method;mp=folder/f'{i:06d}_predicted_mesh.npz';pic=im.copy();n=0
    if mp.exists():
     with np.load(mp) as z:
      f=float(z['focal_length']);k=np.array([[f,0,W/2],[0,f,H/2],[0,0,1]]);v=z['vertices']+z['camera_translation'][:,None,:];pic=overlay(im,v,z['faces'],k);n=len(v)
    pics.append(pic);labels.append(method+(' + label review' if folder==candidate else ' baseline')+f': {n} hands')
   pics.append(overlay(im,vertices[i,present[i]],faces,K[i]));labels.append('MINT: '+str(int(present[i].sum()))+' hands')
   board=Image.new('RGB',(1600,1050),'#14202e');d=ImageDraw.Draw(board)
   for k,(pic,label) in enumerate(zip(pics,labels)):
    tile=ImageOps.contain(pic,(790,440));x=k%2*800;y=k//2*500;board.paste(tile,(x+(800-tile.width)//2,y+55));d.text((x+12,y+14),label+f' | {i}',font=font,fill='white')
   d.text((12,1010),'Same translucent renderer. Predicted contours, not ground truth. No verified physical scale.',font=font,fill='white');video.append_data(np.asarray(board))
   if i in [0,49,75,94,99,105,139,149]:board.save(review/f'{i:06d}.png')
   if i==99:
    # ROI from pre-existing RGB detector for display only, never passed to MINT.
    loc=json.loads((base/'locators'/a.example/'report.json').read_text());hs=loc['frames'][i]['hands'];tiles=[]
    for h in sorted(hs,key=lambda h:h['predicted_box'][0])[:2]:
     b=np.array(h['predicted_box']);c=(b[:2]+b[2:])/2;s=max(b[2:]-b[:2])*1.5;roi=tuple(np.r_[c-s/2,c+s/2].astype(int));strip=Image.new('RGB',(1600,450),'#14202e');dr=ImageDraw.Draw(strip)
     for n,(pic,label) in enumerate(zip(pics,labels)):
      tile=ImageOps.contain(pic.crop(roi),(390,390));strip.paste(tile,(n*400,55));dr.text((n*400+5,10),label.split(':')[0],font=font,fill='white')
     tiles.append(strip)
    if tiles:
     detail=Image.new('RGB',(1600,450*len(tiles)))
     for n,t in enumerate(tiles):detail.paste(t,(0,n*450))
     detail.save(review/'hand_closeups_frame99.png')
 with imageio.get_reader(review/'comparison.mp4') as r:assert r.count_frames()==150
 (review/'complete.json').write_text(json.dumps({'frames_verified':150,'geometry_finite':True,'camera_intrinsics':'per-frame predicted FoV from MINT, image center; no calibration file','roi':'baseline RGB-predicted detector boxes for display only'}));print('MINT_REVIEW_READY',review)
if __name__=='__main__':main()
