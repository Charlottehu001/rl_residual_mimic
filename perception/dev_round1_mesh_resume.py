"""Resume only neural decoding of the original 16 predicted views; no resampling."""
import json,os,sys
from pathlib import Path
from perception.dev_round1 import ROOT,validate
from perception.dev_identity_pipeline import sha,dump

def main():
    os.environ['XFORMERS_IGNORE_FLASH_VERSION_CHECK']='1'
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    import huggingface_hub as hub
    models=Path('tools/rgb_models/InstantMesh').resolve()
    revisions=json.loads((models/'revisions.json').read_text())
    def local_snapshot(repo,revision=None,**kw):
        assert revisions[repo]==revision
        folder=models/('dino' if repo=='facebook/dino-vitb16' else 'zero123plus')
        if repo=='facebook/dino-vitb16':assert (folder/'pytorch_model.bin').is_file()
        else:assert repo=='sudo-ai/zero123plus-v1.2'
        return str(folder)
    hub.snapshot_download=local_snapshot
    from perception import instantmesh_run as runner
    runner.validate_source=validate
    dump(ROOT/'mesh_resume_protocol.json',dict(reason='offline hub path returned incomplete global snapshot instead of the complete project local_dir',adapter='only resolve pinned local checkpoint directories; network unchanged',source_sha256=sha(__file__),runner_sha256=sha('perception/instantmesh_run.py'),dino_weights_sha256=sha(models/'dino/pytorch_model.bin'),reuse_views={str(p):sha(p) for p in sorted((ROOT/'meshes').glob('*/predicted_views.png'))},resampled=False,gt_used=False))
    sys.argv=['instantmesh_run','--input',str(ROOT/'inputs'),'--output',str(ROOT/'meshes_completed'),'--mesh-variant','--limit','16','--steps','75','--reuse-views',str(ROOT/'meshes')]
    runner.main()

if __name__=='__main__':main()
