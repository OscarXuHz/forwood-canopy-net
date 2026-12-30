"""Shared temporal representation and event heads. Deployment needs only one scan."""
from .common import *
import torch
import torch.nn as nn
import torch.nn.functional as F

def deterministic():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

class Temporal(nn.Module):
    def __init__(self,channels,dilation):
        super().__init__()
        self.norm=nn.LayerNorm(channels)
        self.conv=nn.Conv1d(channels,channels,5,dilation=dilation,padding=2*dilation)
        self.out=nn.Conv1d(channels,channels,1)
        self.dropout=nn.Dropout1d(.09)
    def forward(self,x):
        h=self.norm(x.transpose(1,2)).transpose(1,2)
        return x+self.out(self.dropout(F.silu(self.conv(h))))
class Whorl(nn.Module):
    def __init__(self,nfeatures):
        super().__init__()
        self.stem=nn.Sequential(nn.Dropout1d(.070),nn.Conv1d(nfeatures,48,1))
        self.stack=nn.Sequential(*[Temporal(48,j) for j in (1,2,4,8,16,32,64,1)])
        self.norm=nn.LayerNorm(48)
        self.head=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,4))
    def forward(self,x):
        h=self.stem(x.transpose(1,2))
        return self.head(self.norm(self.stack(h).transpose(1,2)))
def model_bytes(net):
    b=io.BytesIO()
    np.savez(b,**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
    return b.getvalue()
def restore(path,channels):
    net=Whorl(channels)
    with np.load(path,allow_pickle=False) as p:
        net.load_state_dict({k:torch.from_numpy(p[k]) for k in p.files},strict=True)
    return net.eval()
@torch.no_grad()
def prob(net,x):
    net.eval()
    p=net(torch.from_numpy(x).unsqueeze(0))[0,:,0].sigmoid().numpy()
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and len(p)==len(x)
    return p
