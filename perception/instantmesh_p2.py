"""InstantMesh (the project's existing mesh baseline) on the P2 dev inputs, for the charter's
SAM 3D vs InstantMesh comparison. Runs perception/instantmesh_run.py unchanged (its file is hashed by
an older frozen protocol); only the input-directory check is replaced for artifacts/sam3d_v1/instantmesh_inputs.

usage (repo root, tools/object_mesh_env python, XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 HF_HUB_OFFLINE=1):
    python -m perception.instantmesh_p2 --input artifacts/sam3d_v1/instantmesh_inputs --output OUT --mesh-variant --limit 4
"""
import hashlib
import json
from pathlib import Path

from perception import instantmesh_run as R

INPUT = Path("artifacts/sam3d_v1/instantmesh_inputs").resolve()


def validate_source(source):
    source = Path(source)
    assert source.resolve() == INPUT and not source.is_symlink()
    manifest = json.loads((source / "manifest.json").read_text())
    assert manifest["gt_used"] is False
    for e in manifest["entries"]:
        p = source / e["image"]
        assert not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest() == e["sha256"]
    return manifest["entries"]


def _local(orig):
    """Offline: resolve to the project-pinned local_dir copy instead of the user HF cache."""
    def f(*a, local_dir=None, filename=None, **kw):
        if local_dir is not None:
            p = Path(local_dir) / filename if filename else Path(local_dir)
            if p.exists():
                return str(p)
        return orig(*a, local_dir=local_dir, **({"filename": filename} if filename else {}), **kw)
    return f


R.validate_source = validate_source
import huggingface_hub  # noqa: E402
huggingface_hub.snapshot_download = _local(huggingface_hub.snapshot_download)
huggingface_hub.hf_hub_download = _local(huggingface_hub.hf_hub_download)

if __name__ == "__main__":
    R.main()
