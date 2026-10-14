"""Record the actual frozen experiment implementation and checkpoint bytes."""
import hashlib,importlib.metadata,json,subprocess,time
from pathlib import Path
from perception.multiobject_frozen import ROOT,check,sha

def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    check()
    packages={}
    for name in ['torch','torchvision','diffusers','transformers','torchsparse','natten','flash-attn','xformers','trimesh','pyvista','vtk','safetensors']:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    repos={}
    for name in ['Pixal3D-paper','NAF','torchsparse','InstantMesh','dinov2']:
        repos[name]=subprocess.check_output(['git','-C',f'tools/{name}','rev-parse','HEAD'],text=True).strip()
    checkpoints={}
    for p in sorted(Path('tools/rgb_models/Pixal3D-D').rglob('*')):
        if p.is_file() and p.suffix in ['.safetensors','.json']:
            checkpoints[str(p)]=dict(bytes=p.stat().st_size,sha256=file_hash(p))
    source_names=['perception/multiobject_frozen.py','perception/pixal3d_run.py','perception/pixal_block_memory.py','perception/pixal_memory_retry.py','perception/pixal3d_delivery.py','perception/multiobject_delivery.py','tools/Pixal3D-paper/pixal3dpipeline.py']
    record=dict(recorded_at_unix=time.time(),protocol_sha256=sha(ROOT/'protocol.json'),packages=packages,repositories=repos,checkpoint_files=checkpoints,source_hashes={s:sha(s) for s in source_names},runtime_compatibility_switch='XFORMERS_IGNORE_FLASH_VERSION_CHECK=1',training=False,finetuning=False,metric_scale_known=False,pretraining_overlap='unknown',scope='execution provenance, not an accuracy certification')
    record['delivered_predictions']={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=file_hash(p)) for c in check()['clips'] for model in ['instantmesh','pixal3d','pixal3d_memory'] for p in sorted((ROOT/c/model).glob('*/*')) if p.name in ['mesh.ply','mesh.glb','report.json','input_rgba.png']}
    record['rgb_sources']={c:dict(rgb_manifest_sha256=sha(ROOT/c/'input/rgb_manifest.json'),source_rgb_sha256=[r['source_sha256'] for r in json.loads((ROOT/c/'input/rgb_manifest.json').read_text())['frames']],note='Only the recorded JPEG hashes; non-RGB archive member payloads are not read by this audit') for c in check()['clips']}
    (ROOT/'implementation.json').write_text(json.dumps(record,indent=2))
    print('Recorded',len(checkpoints),'checkpoint/config files and',len(source_names),'implementation files',flush=True)

if __name__=='__main__':main()
