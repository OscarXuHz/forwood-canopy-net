"""单一的二维打分器与逐层读出。输入输出没有树号，也没有标签。"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from ._polar import SCALE,N,extract,read_laz
SEEDS=(1228021,1228022,1228023)

def deterministic():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

class Row(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.d=d
        self.lin=nn.Linear(3*24,24)
        self.norm=nn.LayerNorm(24)
        self.drop=nn.Dropout(.08)
    def forward(self,h,mask):
        n=h.shape[1]
        a=F.pad(h,(0,0,self.d,self.d))
        u=torch.cat([a[:,:n],h,a[:,2*self.d:]],-1)
        return (h+.58*self.drop(F.silu(self.norm(self.lin(u)))))*mask

class PolarNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Conv2d(32,8,1),nn.SiLU())
        self.short=nn.Sequential(nn.Conv2d(8,8,(3,5),padding=(1,2)),nn.SiLU())
        self.wide=nn.Sequential(nn.Conv2d(8,8,3,dilation=(3,2),padding=(3,2)),nn.SiLU())
        self.out=nn.Conv2d(8,1,1)
        self.profile=nn.Sequential(nn.Linear(8+8+8+5,24),nn.LayerNorm(24),nn.SiLU())
        self.context=nn.ModuleList(Row(d) for d in (1,3,7,2,1))
        self.read=nn.Linear(24,2)
        self.register_buffer('scale',torch.tensor(SCALE,dtype=torch.float32))
    def forward(self,X,valid):
        mask=valid.unsqueeze(-1)
        gate=mask[:,None,:,:]
        f=X[:,:,0,22]
        s=self.embed(X.permute(0,3,1,2))*gate
        s=(s+self.short(s))*gate
        s=(s+self.wide(s))*gate
        score=self.out(s).squeeze(1)
        # 全谱可学习。浅层参考仅为软先验，低段峰不作点估计。
        local=X[:,:,:,16]
        low=X[:,:,:,18]
        broad=X[:,:,:,19]
        prior=2.7*low+3.4*broad+1.5*local
        logp=F.log_softmax(score+prior,-1)
        p=logp.exp()
        d0=(p*self.scale).sum(-1)
        var=(((self.scale-d0[:,:,None])/50).square()*p).sum(-1)
        unc=torch.sqrt(var+1.e-4)
        basal=(F.softmax(5.*low+3.*broad,-1)*self.scale).sum(-1)
        d=f*d0
        moments=torch.stack([d/300.,(d0-300.)/150.,(d0-basal)/50.,unc,p.amax(-1)],-1)
        avg=(p.unsqueeze(-1)*X[:,:,:,:16].reshape(*p.shape,2,8).mean(-2)).sum(2)
        code=(p[:,None]*s).sum(-1).transpose(1,2)
        h=self.profile(torch.cat([X[:,:,0,22:30],moments,avg,code],-1))*mask
        for block in self.context:
            h=block(h,mask)
        move,reliability=self.read(h).unbind(-1)
        # 分层期望向局部上下文有界借力，权重随同模型一起学。
        w=(.05+torch.sigmoid(reliability))*valid
        filt=torch.tensor([.16,.5,1.,.5,.16],dtype=X.dtype)[None,None,:]
        def pool(a):
            return F.conv1d(a[:,None],filt,padding=2).squeeze(1)
        nearby=pool(w*d0)/pool(w).clamp(min=.01)
        pred=f*(.42*d0+.58*nearby)+26.*torch.tanh(move/3.)*torch.clamp(f*4.,max=1.)
        return pred*valid,d,logp

def build():
    return PolarNet().to(memory_format=torch.channels_last)

def decreasing(arr):
    # 等权单调回归，合并相邻逆序块。
    stack=[]
    for d in arr:
        stack.append((float(d),1))
        while len(stack)>1 and stack[-2][0]<stack[-1][0]:
            v,n=stack.pop()
            a,k=stack.pop()
            stack.append(((v*n+a*k)/(n+k),n+k))
    return np.maximum(np.array([v for v,n in stack for _ in range(n)]),1.)

def load_models(directory):
    from pathlib import Path
    models=[]
    for seed in SEEDS:
        blob=torch.load(Path(directory)/f'{seed}.pt',map_location='cpu',weights_only=True)
        assert blob['seed']==seed
        net=build()
        net.load_state_dict(blob['state'])
        models.append(net.eval())
    return models

@torch.no_grad()
def profile(models,feat):
    x=torch.from_numpy(feat['x'])[None]
    valid=torch.ones(x.shape[:2],dtype=torch.float32)
    v=np.mean([m(x,valid)[0].squeeze(0).double().numpy() for m in models],axis=0)
    assert len(models)==3 and np.isfinite(v).all()
    H=float(feat['H'])
    z=np.r_[.6,1.3,np.arange(2.,max(61,np.ceil(H)+2))]
    y=np.interp(z,np.r_[feat['z'],H],np.r_[decreasing(v),0.])/1000
    return np.column_stack([z,y])

def infer(laz_bytes, source, model_dir):
    """单次无标签接口。source 只能是 FI、NO、SE，返回米制二维表。"""
    return profile(load_models(model_dir),extract(read_laz(laz_bytes,source),source))
