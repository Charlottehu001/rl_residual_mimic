"""Projection at active coordinates equals full grid then gather; no test RGB."""
import os,sys
from pathlib import Path
os.environ['XFORMERS_IGNORE_FLASH_VERSION_CHECK']='1'
os.environ['SPARSE_BACKEND']='torchsparse'
import torch
sys.path.insert(0,str(Path('tools/Pixal3D-paper').resolve()))
from pixal3d.models.conditional_encoders.dinov2_project_grid import ProjGrid

def test_selected_projection_equivalence():
    torch.manual_seed(17)
    for res in [8,16,32]:
        proj=ProjGrid(res)
        x=torch.randn(1,37,37,9)
        angle=torch.tensor([.2]);distance=torch.tensor([5.14]);scale=torch.tensor([.9])
        idx=torch.cat([torch.tensor([0,res**3-1]),torch.randperm(res**3)[:63]])
        full=proj(x,angle,distance,scale)
        points=proj.grid_points
        proj.grid_points=points[idx]
        selected=proj(x,angle,distance,scale)
        torch.testing.assert_close(selected,full[:,idx],rtol=1e-5,atol=1e-6)

def test_cuda_block_score_adapter_matches_official():
    if not torch.cuda.is_available():return
    from pixal3d.modules.sparse import SparseTensor
    from pixal3d.modules.sparse.attention.spatial_sparse_attention.module import spatial_sparse_attention as module
    from perception.pixal_block_memory import install
    torch.manual_seed(7)
    xyz=torch.cartesian_prod(torch.arange(16),torch.arange(16),torch.arange(16))[:1025].cuda()
    cxyz=torch.cartesian_prod(torch.arange(8),torch.arange(8),torch.arange(8))[:128].cuda()
    coords=torch.cat([torch.zeros(len(xyz),1,device='cuda',dtype=torch.long),xyz],1).int()
    ccoords=torch.cat([torch.zeros(len(cxyz),1,device='cuda',dtype=torch.long),cxyz],1).int()
    q=SparseTensor(torch.randn(1025,4,32,device='cuda',dtype=torch.float16),coords)
    k=SparseTensor(torch.randn(128,2,32,device='cuda',dtype=torch.float16),ccoords)
    lse=torch.ones(4,1025,device='cuda');cu=torch.tensor([0,1025],device='cuda',dtype=torch.int32);ck=torch.tensor([0,128],device='cuda',dtype=torch.int32)
    args=(q,k,lse,16,2,4,8,cu,ck,cu[1:],ck[1:],None)
    original=module.get_block_score
    expected=original(*args)
    try:
        install();actual=module.get_block_score(*args)
        for x,y in zip(actual,expected):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:module.get_block_score=original
