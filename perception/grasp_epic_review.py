"""Review existing fixed EPIC RGB windows without reading annotations."""
import json
from PIL import Image, ImageDraw, ImageOps
from perception.grasp_candidate_review import ROOT, sha, f


def main():
    inputs=ROOT.parent/'hand_bench/expanded_v1/inputs'
    names=['epic_P01_01','epic_P02_01_t210','epic_P03_02','epic_P04_01_t090','epic_P05_01']
    frames=[0,30,60,90,120,149]
    board=Image.new('RGB',(1800,5*270),'#14202e');draw=ImageDraw.Draw(board)
    records=[]
    for row,name in enumerate(names):
        draw.text((12,row*270+5),name+' | 既有150帧窗口，六帧预览',font=f(22),fill='white')
        for col,i in enumerate(frames):
            p=inputs/name/f'{i:06d}.png'
            with Image.open(p) as im:tile=ImageOps.contain(im.convert('RGB'),(294,210))
            board.paste(tile,(col*300,row*270+40))
            draw.text((col*300+5,row*270+242),str(i),font=f(18),fill='white')
            records.append({'path':str(p),'sha256':sha(p),'frame':i})
    board.save(ROOT/'teaching/epic_fixed_windows.jpg',quality=92)
    (ROOT/'teaching/epic_review_inputs.json').write_text(json.dumps({
        'scope':'six RGB frames from each existing fixed150-frame window; not full original videos',
        'gt_used':False,'frames':records},indent=2))


if __name__=='__main__':main()
