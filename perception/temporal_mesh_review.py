"""Before/after meshes, same frozen RGB, two existing networks unchanged."""
from pathlib import Path
import json,argparse
from PIL import Image,ImageOps,ImageDraw,ImageFont
import numpy as np,imageio.v2 as imageio

def main():
 p=argparse.ArgumentParser();p.add_argument('--example',default='epic_P03_02');a=p.parse_args();old=Path('artifacts/rgb_only/hand_bench/expanded_v1');new=Path('artifacts/rgb_only/hand_bench/temporal_v1');out=new/'comparisons'/a.example;out.mkdir(parents=True,exist_ok=True);src=old/'inputs'/a.example;manifest=json.loads((src/'rgb_manifest.json').read_text());reports={(m,k):json.loads((root/'meshes'/a.example/m/'report.json').read_text()) for m in ['wilor','hawor'] for k,root in [('before',old),('after',new)]};font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
 with imageio.get_writer(out/'mesh_before_after.mp4',fps=manifest['playback_fps'],codec='libx264',macro_block_size=1) as video:
  for i in range(150):
   board=Image.new('RGB',(1800,1000),'#14202e');d=ImageDraw.Draw(board)
   for row,m in enumerate(['wilor','hawor']):
    rgb=Image.open(src/f'{i:06d}.png');pics=[rgb]+[Image.open(root/'meshes'/a.example/m/f'{i:06d}_viz.png').crop((700,65,1400,545)) for root in [old,new]]
    labels=['RGB input',f'{m} BEFORE: '+str(reports[m,'before']['frames'][i]['hand_count'])+' hands',f'{m} AFTER: '+str(reports[m,'after']['frames'][i]['hand_count'])+' hands']
    for col,(im,label) in enumerate(zip(pics,labels)):
     tile=ImageOps.contain(im,(590,435));board.paste(tile,(col*600+(600-tile.width)//2,row*500+55));d.text((col*600+10,row*500+15),label+f' | {i}',font=font,fill='white')
   video.append_data(np.asarray(board))
   if i in [0,75,94,99,105,139,149]:board.save(out/f'{i:06d}.png')
 with imageio.get_reader(out/'mesh_before_after.mp4') as v:assert v.count_frames()==150
 metrics={m:{k:reports[m,k]['summary'] for k in ['before','after']} for m in ['wilor','hawor']};(out/'metrics.json').write_text(json.dumps(metrics,indent=2));print(metrics)
if __name__=='__main__':main()
