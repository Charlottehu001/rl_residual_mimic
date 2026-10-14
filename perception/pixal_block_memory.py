"""Query-independent score reduction in fixed chunks; no network setting changes."""
import torch

def reduced_topk(scores,indices,block_count,topk,chunk=2048):
    unique=indices.unique();real=min(topk,len(unique));outputs=[]
    for start in range(0,scores.shape[1],chunk):
        src=scores[:,start:start+chunk]
        dest=torch.zeros((src.shape[0],src.shape[1],block_count),device=src.device,dtype=src.dtype)
        dest.scatter_reduce_(2,indices.long()[None,None,:].expand_as(src),src,reduce='sum')
        outputs.append(dest[...,unique].topk(real,dim=-1).indices.sort(-1).values)
    return torch.cat(outputs,dim=1),real

def install():
    from pixal3d.modules.sparse.attention.spatial_sparse_attention.ops import compressed_attention as impl
    from pixal3d.modules.sparse.attention.spatial_sparse_attention.module import spatial_sparse_attention as module
    def memory_score(q,compressed_k,lse,resolution,kernel_stride,block_size,topk,cu_seqlens,compressed_cu_seqlens,seqlens,compressed_seqlens,sm_scale=None):
        if len(cu_seqlens)!=2:raise ValueError('Validated memory adapter supports single-image batch only')
        scores=impl._get_attention_score(q.feats,compressed_k.feats,lse.exp().log2(),cu_seqlens,compressed_cu_seqlens,seqlens.max().item(),compressed_seqlens.max().item(),sm_scale)
        heads=scores.shape[0];block_res=resolution//block_size
        result=torch.full((heads,int(cu_seqlens[-1]),topk),-1,device=q.device,dtype=torch.int32)
        if block_size==kernel_stride:
            real=min(topk,int(compressed_cu_seqlens[-1]));chosen=scores.topk(real,dim=-1).indices.sort(-1).values
        else:
            coords=compressed_k.coords[:,1:]//(block_size//kernel_stride)
            flat=coords[:,0]*block_res**2+coords[:,1]*block_res+coords[:,2]
            chosen,real=reduced_topk(scores,flat,block_res**3,topk)
        result[:,:,:real]=chosen
        coords=q.coords[:,1:]//block_size;flat=coords[:,0]*block_res**2+coords[:,1]*block_res+coords[:,2]
        bins=torch.histc(flat,bins=block_res**3,min=0,max=block_res**3-1);counts=bins[bins>0]
        cu_blocks=torch.tensor([0,len(counts)],device=q.device,dtype=torch.int32)
        cu_tokens=torch.cat([torch.zeros(1,device=q.device,dtype=torch.int32),torch.cumsum(counts,0)]).to(torch.int32)
        return result,cu_blocks,cu_tokens
    module.get_block_score=memory_score

