"""Strict RGB-member allowlist. This is an input contract, not an OS sandbox."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from PIL import Image, ImageDraw

RGB_MEMBER = re.compile(r'^[0-9]{6}\.image_214-1\.jpg$')


def read_rgb_member(archive, name):
    if not RGB_MEMBER.fullmatch(name):
        raise ValueError('Forbidden non-RGB member: '+name)
    member = archive.getmember(name)
    if not member.isfile():
        raise ValueError('RGB member must be a regular file')
    payload = archive.extractfile(member).read()
    image = Image.open(io.BytesIO(payload)); image.load()
    return image.convert('RGB'), hashlib.sha256(payload).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    records=[];tiles=[]
    with tarfile.open(args.archive) as archive:
        # Inspect names only; never decode JSON, mesh, cameras or other sidecars.
        names=sorted(n for n in archive.getnames() if RGB_MEMBER.fullmatch(n))
        if not names:raise ValueError('No allowed RGB frames')
        indices=sorted(set([0,len(names)//5,2*len(names)//5,3*len(names)//5,4*len(names)//5,len(names)-1]))
        for index in indices:
            name=names[index];im,digest=read_rgb_member(archive,name)
            im=im.transpose(Image.Transpose.ROTATE_270)
            output=args.output/(name[:6]+'.png');im.save(output)
            tile=im.resize((384,384));ImageDraw.Draw(tile).text((10,10),'RGB only | frame '+name[:6],fill='white')
            tiles.append(tile);records.append({'image':output.name,'source_rgb_member':name,'rgb_sha256':digest})
    preview=Image.new('RGB',(384*3,384*2))
    for i,tile in enumerate(tiles):preview.paste(tile,((i%3)*384,(i//3)*384))
    preview.save(args.output/'input_preview.png')
    manifest={'protocol':'RGB_ONLY_ZERO_SHOT_V1','read_member_allowlist':RGB_MEMBER.pattern,
        'sampling':'six deterministic uniform index samples; no GT selection',
        'transform':'90 degree clockwise display rotation; no undistortion or calibration',
        'annotation_payloads_read':False,'camera_parameters_used':False,'metric_scale_known':False,
        'prior_clip_familiarity':'existing development clip reused; NOT an unseen evaluation set',
        'frames':records}
    (args.output/'rgb_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
