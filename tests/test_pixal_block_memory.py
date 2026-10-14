import torch
from perception.pixal_block_memory import reduced_topk

def test_query_chunking_matches_original_reduction():
    torch.manual_seed(2026)
    scores=torch.rand(2,4101,43);indices=torch.randint(0,32,(43,));unique=indices.unique()
    reference=torch.scatter_reduce(torch.zeros(2,4101,32),dim=2,index=indices[None,None,:].expand_as(scores),src=scores,reduce='sum')
    expected=reference[...,unique].topk(8,dim=-1).indices.sort(-1).values
    actual,real=reduced_topk(scores,indices,32,8)
    assert real==8
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)

def test_missing_blocks_and_topk_clamping():
    scores=torch.ones(1,3,4);indices=torch.tensor([2,2,7,7])
    actual,real=reduced_topk(scores,indices,8,16,chunk=2)
    assert actual.shape==(1,3,2) and real==2
    torch.testing.assert_close(actual,torch.tensor([[[0,1],[0,1],[0,1]]]))
