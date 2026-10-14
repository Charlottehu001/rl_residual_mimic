"""Raw RGB-only content review, never prediction- or annotation-driven selection."""
import tarfile,io
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFont
from perception.rgb_input import RGB_MEMBER,read_rgb_member
ROOT=Path('artifacts/rgb_only/hand_bench/expanded_v1')
paths=sorted(Path('tools/hot3d_data').glob('clip-*.tar'));board=Image.new('RGB',(1600,270*((len(paths)+3)//4)),'#14202e')
for i,p in enumerate(paths):
 with tarfile.open(p) as tar:
  names=sorted(n for n in tar.getnames() if RGB_MEMBER.fullmatch(n));im,_=read_rgb_member(tar,names[len(names)//2]);im=im.transpose(Image.Transpose.ROTATE_270)
 tile=ImageOps.contain(im,(390,240));x=i%4*400;y=i//4*270;board.paste(tile,(x+(400-tile.width)//2,y+28));ImageDraw.Draw(board).text((x+10,y+8),p.stem,fill='white')
board.save(ROOT/'hot3d_raw_selection.png',compress_level=1)
print('RAW_REVIEW',len(paths),flush=True)
