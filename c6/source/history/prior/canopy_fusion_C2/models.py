"""Three fixed hypotheses. Outputs are logits on the 1 cm grid."""
from torch import nn
from torch.nn import functional as F
import torch
def block(ci,co,k=1,d=1,p=0.):
    return nn.Sequential(nn.Conv1d(ci,co,k,padding=(k//2)*d,dilation=d,bias=False),
                         nn.BatchNorm1d(co),nn.SiLU(),nn.Dropout1d(p))
class Resid(nn.Module):
    def __init__(self,w,d):
        super().__init__()
        self.f=nn.Sequential(block(w,w,5,d,.095),nn.Conv1d(w,w,1,bias=False),nn.BatchNorm1d(w))
        nn.init.constant_(self.f[-1].weight,.35)
    def forward(self,x):return x+self.f(x)
class Detector(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.kind=m
        if m=='B':
            self.body=nn.Sequential(nn.BatchNorm1d(296),block(296,48,p=.13),block(48,24,p=.08),nn.Conv1d(24,1,1))
            return
        w=32
        if m=='D':
            self.branch=nn.Sequential(nn.AvgPool1d(3,2,1),nn.BatchNorm1d(18),block(18,12,5),
                            block(12,12,5,2),block(12,12,3,4))
        self.front=nn.Sequential(nn.BatchNorm1d(104),block(104,w,1,p=.07))
        self.body=nn.Sequential(block(w+(24 if m=='D' else 0),w,5),
            *(Resid(w,d) for d in ([1,2,4,8,16,32,8,2,1] if m=='C' else [1,2,4,8,16,4,1])),
            block(w,24,5),nn.Conv1d(24,2 if m=='D' else 1,1))
    def forward(self,x,a=None):
        if self.kind=='B':return self.body(x)
        x=self.front(x)
        if self.kind=='D':
            b,c,s,l=a.shape
            z=self.branch(a.transpose(1,2).reshape(b*s,c,l))
            z=z.view(b,s,12,-1)
            z=torch.cat((z.amax(1),z.mean(1)),dim=1)
            z=F.interpolate(z,size=l,mode='linear',align_corners=False)
            x=torch.cat((z,x),dim=1)
        return self.body(x)
def tensors(feat,m):
    return tuple(torch.from_numpy(feat[k]) for k in {'B':['b'],'C':['x'],'D':['x','a']}[m])
@torch.no_grad()
def predict(model,inp):
    model.eval()
    if inp is None:return torch.empty(0).numpy()
    return model(*(t[None] for t in inp))[0,0].sigmoid().numpy().copy()
