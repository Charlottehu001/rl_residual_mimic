"""Explicit compatibility adapters; no target training or hidden model substitution."""
from pathlib import Path
import ast
import torch
import torch.nn.functional as F
from einops import repeat,rearrange


def install_hamba_reference_scan(root):
    source=Path(root)/'tools/mamba_reference/selective_scan_interface.py'
    tree=ast.parse(source.read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='selective_scan_ref')
    namespace={'torch':torch,'F':F,'repeat':repeat,'rearrange':rearrange}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
    ref=namespace['selective_scan_ref']
    class ReferenceScan:
        @staticmethod
        def apply(u,delta,A,B,C,D=None,delta_bias=None,delta_softplus=False,nrows=1,backnrows=1,oflex=True):
            return ref(u,delta,A,B,C,D,delta_bias=delta_bias,delta_softplus=delta_softplus)
    import hamba.models.backbones.vmamba.vmamba as module
    for name in ['SelectiveScanMamba','SelectiveScanCore','SelectiveScanOflex']:
        setattr(module,name,ReferenceScan)
    # Independent scalar recurrence checks group-to-channel mapping and bias/softplus.
    gen=torch.Generator().manual_seed(1907)
    u=torch.randn(2,4,5,generator=gen);dt=torch.randn(2,4,5,generator=gen)
    A=-torch.rand(4,2,generator=gen);B=torch.randn(2,2,2,5,generator=gen);C=torch.randn(2,2,2,5,generator=gen)
    D=torch.randn(4,generator=gen);bias=torch.randn(4,generator=gen)
    expected=torch.empty_like(u)
    for b in range(2):
        for d in range(4):
            x=torch.zeros(2)
            for t in range(5):
                step=F.softplus(dt[b,d,t]+bias[d])
                x=torch.exp(step*A[d])*x+step*B[b,d//2,:,t]*u[b,d,t]
                expected[b,d,t]=(x*C[b,d//2,:,t]).sum()+D[d]*u[b,d,t]
    actual=ReferenceScan.apply(u,dt,A,B,C,D,bias,True)
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
    return float((actual-expected).abs().max())


def load_mobrecon(root):
    import sys,pickle,numpy as np
    from types import SimpleNamespace
    from yacs.config import CfgNode
    repo=Path(root)/'tools/HandMesh';sys.path.insert(0,str(repo))
    from cmr.models.mobrecon_densestack import MobRecon
    from utils.utils import preprocess_spiral,to_sparse
    from utils.vis import registration
    with open(repo/'template/transform.pkl','rb') as f:template=pickle.load(f,encoding='latin1')
    spirals=[preprocess_spiral(template['face'][i],9,template['vertices'][i],1) for i in range(len(template['face'])-1)]
    up=[]
    for a in template['up_transform']:
        t=to_sparse(a);up.append((*t._indices(),t._values()))
    net=MobRecon(SimpleNamespace(out_channels=[32,64,128,256],dsconv=False),spirals,up)
    ckpt=repo/'mobrecon_densestack.pt';net.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True),strict=True)
    reg=np.load(repo/'template/j_reg.npy')
    cfg=CfgNode({'MODEL':{'IMAGE_SIZE':128,'IMAGE_MEAN':[.5,.5,.5],'IMAGE_STD':[.5,.5,.5],'BBOX_SHAPE':[128,128]},'EXTRA':{'FOCAL_LENGTH':500}})
    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__();self.net=net;self.mano=SimpleNamespace(faces=template['face'][0]);self.alignment_success=[]
        def forward(self,batch):
            out=self.net(batch['img']);raw=out['mesh_pred'];raw=raw[0] if isinstance(raw,list) else raw
            v=raw*.20;vertices=[];cams=[];weak=[]
            for j in range(len(v)):
                vv=v[j].detach().cpu().numpy();uv=out['uv_pred'][j].detach().cpu().numpy()*128
                aligned,success=registration(vv,uv,reg,np.array([[500.,0,64.],[0,500.,64.],[0,0,1.]]),128)
                t=(aligned-vv).mean(0);self.alignment_success.append(bool(success))
                vertices.append(vv);cams.append(t);weak.append([1000/(128*t[2]),t[0],t[1]])
            return {'pred_vertices':torch.tensor(np.array(vertices),device=v.device), 'pred_cam_t':torch.tensor(np.array(cams),device=v.device),'pred_cam':torch.tensor(np.array(weak),device=v.device)}
    return Adapter().eval().cuda(),cfg,ckpt
