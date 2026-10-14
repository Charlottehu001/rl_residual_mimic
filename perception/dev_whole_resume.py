"""RGBA framing adapter; preserve foreground pixels and author's prepared input exactly."""
import os,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from perception.dev_identity_pipeline import sha,dump
from perception.dev_whole_round1 import DEV
ROOT=Path('artifacts/rgb_only/WHOLE-OBJECT-ROUND1-CROP')

def prepared(im):
    fg=im.crop(im.getchannel('A').getbbox());edge=int(max(fg.size)/.85);p=Image.new('RGBA',(edge,edge),(0,0,0,0));p.paste(fg,((edge-fg.width)//2,(edge-fg.height)//2));return np.array(p)

def main():
    os.environ['XFORMERS_IGNORE_FLASH_VERSION_CHECK']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    from perception import dev_round1 as r,instantmesh_run as m
    r.ROOT=ROOT;r.DEV=DEV
    if sys.argv[-1]=='post':
        from perception import dev_whole_round1 as w
        w.ROUND=ROOT;w.post();return
    r.prepare();manifest=json.loads((ROOT/'inputs/manifest.json').read_text());records=[]
    for e in manifest['entries']:
        p=ROOT/'inputs'/e['image'];im=Image.open(p).convert('RGBA');before=sha(p);b=im.getchannel('A').getbbox();margin=max(2,round(max(b[2]-b[0],b[3]-b[1])*.15));box=(b[0]-margin,b[1]-margin,b[2]+margin,b[3]+margin);cropped=im.crop(box)
        assert np.array_equal(prepared(im),prepared(cropped));cropped.save(p);e['sha256']=sha(p);records.append(dict(image=e['image'],source_rgba_sha256=before,cropped_sha256=sha(p),author_preprocessed_pixels_identical=True,crop=box))
    dump(ROOT/'inputs/manifest.json',manifest);dump(ROOT/'input_adapter.json',dict(reason='full-frame tiny alpha below generic validation threshold; crop predicted alpha bbox plus15% margin, no mask changes',records=records,source_sha256=sha(__file__),gt_used=False))
    import huggingface_hub as hub
    models=Path('tools/rgb_models/InstantMesh').resolve();revs=json.loads((models/'revisions.json').read_text())
    def local(repo,revision=None,**kw):
        assert revs[repo]==revision
        return str(models/('dino' if repo=='facebook/dino-vitb16' else 'zero123plus'))
    hub.snapshot_download=local;m.validate_source=r.validate
    sys.argv=['instantmesh_run','--input',str(ROOT/'inputs'),'--output',str(ROOT/'meshes_completed'),'--mesh-variant','--limit','16','--steps','75'];m.main()

if __name__=='__main__':main()
