"""Export all motion-gated regions, including failures, without selecting a class."""
import json
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps
from perception.category_free_candidates import ROOT, OUT, FONT, sha
from perception.interaction_motion_audit import DEST

def main():
    output=ROOT/'object_mesh_inputs_v1'
    output.mkdir(exist_ok=False)
    manifest=json.loads((ROOT/'input/rgb_manifest.json').read_text())
    font=ImageFont.truetype(FONT,17)
    entries=[];tiles=[]
    for start in [0,30,60,90,120]:
        motion_path=DEST/f'{start:06d}/report.json'
        motion=json.loads(motion_path.read_text())
        candidate_path=OUT/f'{start:06d}/report.json'
        assert sha(candidate_path)==motion['protocol']['prediction_source_sha256']
        candidates=json.loads(candidate_path.read_text())
        p=ROOT/'input'/f'{start:06d}.png'
        assert sha(p)==manifest['frames'][start]['input_sha256']==candidates['rgb_sha256']
        rgb=np.asarray(Image.open(p).convert('RGB'))
        for c in motion['candidates']:
            if not c['passes_exploratory_gate']:continue
            source=candidates['candidates'][c['candidate_id']]
            mask_path=candidate_path.parent/source['mask']
            assert sha(mask_path)==source['mask_sha256']
            mask=cv2.resize(np.asarray(Image.open(mask_path)),(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)>0
            ys,xs=np.where(mask)
            assert len(xs)>0
            # Bounding crop and transparent padding are automatic, no geometric prior.
            crop=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
            rgba=Image.fromarray(np.concatenate([rgb,(mask*255).astype(np.uint8)[...,None]],axis=2)).crop(crop)
            side=max(rgba.size);margin=max(2,round(.1*side))
            square=Image.new('RGBA',(side+2*margin,side+2*margin),(255,255,255,0))
            square.paste(rgba,((square.width-rgba.width)//2,(square.height-rgba.height)//2))
            name=f'{start:06d}_candidate_{c["candidate_id"]:03d}.png'
            square.save(output/name)
            entry=dict(frame=start,candidate_id=c['candidate_id'],image=name,sha256=sha(output/name),
                       original_rgb_sha256=sha(p),mask_sha256=sha(mask_path),motion_sha256=sha(motion_path),
                       crop_xyxy=crop,network_ready=False,quality_approved=False,selection='all motion-gated regions; no manual rejection')
            entries.append(entry)
            tile=Image.new('RGB',(300,340),'#142231')
            white=Image.new('RGBA',square.size,'white');white.alpha_composite(square)
            preview=ImageOps.contain(white.convert('RGB'),(290,285))
            tile.paste(preview,((300-preview.width)//2,45))
            ImageDraw.Draw(tile).text((6,8),f'帧{start} 候选{c["candidate_id"]} 待审查',font=font,fill='white')
            tiles.append(tile)
    board=Image.new('RGB',(1500,340*max(1,(len(tiles)+4)//5)),'#142231')
    for i,tile in enumerate(tiles):board.paste(tile,(i%5*300,i//5*340))
    board.save(output/'inputs.jpg',quality=92)
    report=dict(entries=entries,count=len(entries),manual_class=False,manual_geometry=False,gt_used=False,
                network_trained=False,mesh_generated=False,
                warning='Unverified regions include hands, parts and duplicates. Not unique objects or approved reconstruction inputs.')
    (output/'manifest.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(count=len(entries),mesh_generated=False)))

if __name__=='__main__':main()
