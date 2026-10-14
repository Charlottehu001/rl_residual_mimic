"""RGB-only raw/preview alignment audit before any perception inference."""
import json
import hashlib
import importlib.metadata
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain
from projectaria_tools.core.stream_id import StreamId

ROOT=Path('artifacts/rgb_only/hot3d_long_v1/P0001_10a27bf7')


def main():
    out=ROOT/'raw_v1/rgb_check';out.mkdir(exist_ok=False)
    provider=data_provider.create_vrs_data_provider(str(ROOT/'raw_v1/recording.vrs'))
    stream=StreamId('214-1')
    assert provider.get_label_from_stream_id(stream)=='camera-rgb'
    timestamps=np.asarray(provider.get_timestamps_ns(stream,TimeDomain.DEVICE_TIME),dtype=np.int64)
    relative=(timestamps-timestamps[0])*1e-9
    assert np.all(np.diff(timestamps)>0)
    rows=[];board=Image.new('RGB',(1440,4*430),'#14202e');draw=ImageDraw.Draw(board)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
    with av.open(str(ROOT/'official_rgb_preview.mp4')) as c:
        s=c.streams.video[0]
        for j,t in enumerate([45.,47.5,49.5,50.2]):
            i=int(np.argmin(np.abs(relative-t)))
            data,_=provider.get_image_data_by_index(stream,i)
            raw=Image.fromarray(data.to_numpy_array()).convert('RGB')
            c.seek(int(t/s.time_base),stream=s)
            for frame in c.decode(s):
                if frame.time is not None and frame.time>=t:
                    preview=frame.to_image().convert('RGB');preview_time=float(frame.time);break
            target=np.asarray(preview.resize((128,128)),dtype=float)/255
            # Only RGB pixels choose display orientation. No camera calibration.
            scores=[]
            for k in range(4):
                sample=np.asarray(raw.rotate(k*90).resize((128,128)),dtype=float)/255
                scores.append(float(np.mean((sample-target)**2)))
            k=int(np.argmin(scores));aligned=raw.rotate(k*90)
            raw.save(out/f'raw_{j}.png',compress_level=1)
            aligned.save(out/f'oriented_{j}.png',compress_level=1)
            preview.save(out/f'preview_{j}.jpg',quality=95)
            for col,(im,label) in enumerate([(preview,'官方预览'),(aligned,'原始RGB，仅旋转显示')]):
                tile=ImageOps.contain(im,(700,380));x=col*720;y=j*430
                board.paste(tile,(x+(720-tile.width)//2,y+45))
                draw.text((x+8,y+5),f'{label} | {t:.2f}s',font=font,fill='white')
            rows.append({'requested_preview_s':t,'preview_s':preview_time,'raw_index':i,
                         'raw_device_timestamp_ns':int(timestamps[i]),'raw_relative_s':float(relative[i]),
                         'raw_size':list(raw.size),'preview_size':list(preview.size),
                         'ccw_rotation_degrees':k*90,'rgb_mse_by_rotation':scores,
                         'raw_sha256':hashlib.sha256((out/f'raw_{j}.png').read_bytes()).hexdigest()})
    board.save(out/'raw_vs_preview.jpg',quality=94)
    report={'raw_frame_count':len(timestamps),'raw_duration_s':float(relative[-1]),
            'raw_median_fps':float(1/np.median(np.diff(relative))),
            'reader_version':importlib.metadata.version('projectaria-tools'),
            'stream':'214-1 camera-rgb','timestamp_origin':'first RGB device timestamp',
            'preview_alignment':'assumed shared zero, tested visually and via pixel differences at four fixed times; no annotation time mapping',
            'camera_calibration_used':False,'gt_used':False,
            'provider_config_note':'reader may internally parse recording configuration; no calibration/pose API outputs requested or used',
            'rows':rows}
    (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
