"""Freeze two pre-grasp RGB references before object inference."""
import json
import hashlib
import shutil
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps,ImageFont

ROOT=Path('artifacts/rgb_only/hot3d_long_v1/P0001_10a27bf7/raw_v1')


def main():
    src=ROOT/'mouse_input';out=ROOT/'object_input_v1';out.mkdir(exist_ok=False)
    m=json.loads((src/'rgb_manifest.json').read_text());rows=[]
    board=Image.new('RGB',(1200,680),'#14202e');d=ImageDraw.Draw(board)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
    for j,i in enumerate([0,30]):
        r=m['frames'][i]
        assert hashlib.sha256((src/r['image']).read_bytes()).hexdigest()==r['input_sha256']
        shutil.copyfile(src/r['image'],out/r['image']);rows.append(r)
        im=ImageOps.contain(Image.open(src/r['image']),(590,590));board.paste(im,(j*600,50))
        d.text((j*600+10,10),f'原始RGB {r["source_time_seconds"]:.3f}s',font=font,fill='white')
    d.text((10,645),'参考帧在物体推理前固定；文字提示 a computer mouse.，无人工框或标注',font=font,fill='white')
    board.save(out/'references.jpg',quality=93)
    m.update(frames=rows,sequence_contiguous=False,sampling='two fixed RGB references, source indices0 and30',
             object_prompt='a computer mouse.',selection='assistant selected pre-grasp RGB frames; fixed before object detection/mesh inference')
    (out/'rgb_manifest.json').write_text(json.dumps(m,indent=2))
    print('FROZEN_OBJECT_REFERENCES',len(rows))


if __name__=='__main__':main()
