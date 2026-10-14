"""Real RGB evidence for the side-vote experiment; predictions are never GT."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps,ImageFont
import numpy as np,imageio.v2 as imageio
from perception.hand_benchmark import load_inputs
from perception.hand_temporal_labels import overlap

def main():
 p=argparse.ArgumentParser();p.add_argument('--example',default='epic_P03_02');a=p.parse_args();base=Path('artifacts/rgb_only/hand_bench/expanded_v1');root=Path('artifacts/rgb_only/hand_bench/temporal_v1');src=base/'inputs'/a.example;manifest=load_inputs(src);old=json.loads((base/'locators'/a.example/'report.json').read_text());new=json.loads((root/'locators'/a.example/'report.json').read_text());out=root/'label_reviews'/a.example;out.mkdir(parents=True,exist_ok=True);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
 with imageio.get_writer(out/'labels_before_after.mp4',fps=manifest['playback_fps'],codec='libx264',macro_block_size=1) as video:
  for i,row in enumerate(manifest['frames']):
   im=Image.open(src/row['image']).convert('RGB');board=Image.new('RGB',(1600,600),'#14202e');d=ImageDraw.Draw(board)
   for j,report in enumerate([old,new]):
    pic=im.copy();dr=ImageDraw.Draw(pic)
    for h in report['frames'][i]['hands']:
     b=h['predicted_box'];color='#55ddff' if h['handedness']=='Left' else '#ffaa55';changed=h.get('raw_handedness',h['handedness'])!=h['handedness'];label=h['handedness']+(' * temporal correction' if changed else '')
     dr.rectangle(b,outline=color,width=4);dr.text((b[0],max(0,b[1]-26)),label,font=font,fill=color,stroke_width=1,stroke_fill='black')
    tile=ImageOps.contain(pic,(790,470));board.paste(tile,(j*800+(800-tile.width)//2,70));d.text((j*800+12,20),('Original per-frame labels' if j==0 else 'Offline track vote')+f' | frame {i}',font=font,fill='white')
   d.text((12,555),'Same boxes, same frames. No added hand. Cyan=Left; orange=Right. Labels are predictions.',font=font,fill='white');video.append_data(np.asarray(board))
   if i in [75,94,99,105,139]:board.save(out/f'{i:06d}.png')
 with imageio.get_reader(out/'labels_before_after.mp4') as v:assert v.count_frames()==150
 print(out)
if __name__=='__main__':main()
