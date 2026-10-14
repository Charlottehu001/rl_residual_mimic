"""Freeze the previously selected 180 RGB frames; no pose/calibration APIs."""
import json
import hashlib
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageOps,ImageDraw,ImageFont
from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain
from projectaria_tools.core.stream_id import StreamId
from perception.hot3d_raw_rgb_check import ROOT


def main():
    audit=json.loads((ROOT/'raw_v1/rgb_check/audit.json').read_text())
    assert all(r['ccw_rotation_degrees']==270 and min(r['rgb_mse_by_rotation'])<.001 for r in audit['rows'])
    out=ROOT/'raw_v1/mouse_input';out.mkdir(exist_ok=False)
    provider=data_provider.create_vrs_data_provider(str(ROOT/'raw_v1/recording.vrs'));stream=StreamId('214-1')
    assert provider.get_label_from_stream_id(stream)=='camera-rgb'
    ts=np.array(provider.get_timestamps_ns(stream,TimeDomain.DEVICE_TIME),dtype=np.int64)
    rel=(ts-ts[0])*1e-9;rows=[]
    # Match nominal preview 45–51 seconds at 30Hz, validated at four RGB anchors.
    ids=range(1350,1530)
    with imageio.get_writer(out/'input.mp4',fps=30,codec='libx264',macro_block_size=1) as video:
        for j,i in enumerate(ids):
            data,_=provider.get_image_data_by_index(stream,i)
            im=Image.fromarray(data.to_numpy_array()).convert('RGB').transpose(Image.Transpose.ROTATE_270)
            name=f'{j:06d}.png';im.save(out/name,compress_level=1)
            rows.append({'image':name,'input_sha256':hashlib.sha256((out/name).read_bytes()).hexdigest(),
                         'raw_rgb_index':i,'device_timestamp_ns':int(ts[i]),'source_time_seconds':float(rel[i]),
                         'source_rgb_member':f'recording.vrs#214-1#index={i}'})
            video.append_data(np.asarray(im.resize((960,960))))
    manifest={'protocol':'RGB_ONLY_ZERO_SHOT_V1','dataset':'HOT3D Aria raw RGB',
              'annotation_payloads_read':False,'camera_parameters_used':False,'metric_scale_known':False,
              'sequence_contiguous':True,'playback_fps':30,'sampling':'180 consecutive RGB records 1350..1529',
              'selection':'fixed mouse window selected by RGB preview before hand/object inference',
              'orientation':'lossless clockwise90 from raw; verified with preview pixels, no camera calibration',
              'resize':'none for input PNG; display video960x960','timestamp_origin':'first RGB device timestamp',
              'temporal_alignment_note':'nominal preview45–51; actual device-relative timestamps retained',
              'raw_vrs_sha1':json.loads((ROOT/'raw_v1/download_audit.json').read_text())['official_sha1_verified'],
              'frames':rows}
    (out/'rgb_manifest.json').write_text(json.dumps(manifest,indent=2))
    board=Image.new('RGB',(1440,860),'#14202e');d=ImageDraw.Draw(board)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
    for j,i in enumerate([0,45,75,105,135,160]):
        im=Image.open(out/rows[i]['image']);im.thumbnail((470,380));x=j%3*480;y=j//3*430
        board.paste(im,(x+(480-im.width)//2,y+40));d.text((x+8,y+5),f"原始RGB {rows[i]['source_time_seconds']:.3f}s",font=font,fill='white')
    board.save(out/'stages.jpg',quality=94)
    with imageio.get_reader(out/'input.mp4') as r:assert sum(1 for _ in r)==180
    print('RAW_INPUT_VERIFIED',len(rows),rows[0]['source_time_seconds'],rows[-1]['source_time_seconds'],flush=True)


if __name__=='__main__':main()
