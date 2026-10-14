from pathlib import Path
import sys
import numpy as np
import pytest
from PIL import Image
from perception.triposg_run import validate_rgba
from perception.instantmesh_run import validate_source

def test_input_directory_allowlist(tmp_path):
    with pytest.raises(ValueError,match='explicitly approved'):
        validate_source(tmp_path)

def test_rgba_rejects_empty(tmp_path):
    p=tmp_path/'empty.png';Image.new('RGBA',(64,64),(0,0,0,0)).save(p)
    with pytest.raises(ValueError):validate_rgba(p)

def test_rgba_rejects_opaque(tmp_path):
    p=tmp_path/'opaque.png';Image.new('RGBA',(64,64),(10,20,30,255)).save(p)
    with pytest.raises(ValueError):validate_rgba(p)

def test_chunked_cube_mlp_equivalence():
    import torch
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'tools/InstantMesh'))
    from src.models.renderer.synthesizer_mesh import OSGDecoder
    torch.manual_seed(7)
    model=OSGDecoder(n_features=4).eval()
    x=torch.randn(1,3,37,4)
    indices=torch.randint(0,37,(32775,8))
    flat=x.permute(0,2,1,3).reshape(1,37,12)
    with torch.no_grad():
        expected=model.net_weight(flat[:,indices.reshape(-1)].reshape(1,len(indices),96))*.1
        sdf,deformation,actual=model.get_geometry_prediction(x,indices)
    assert actual.shape==expected.shape
    assert torch.allclose(actual,expected,atol=1e-6,rtol=1e-5)
    assert torch.isfinite(sdf).all() and torch.isfinite(deformation).all()
