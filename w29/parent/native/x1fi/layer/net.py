"""Dilated reference networks plus a recurrent multiscale encoder-decoder."""
from .models import Detector,block,tensors,predict
from .views import variants,restore
import torch
from torch import nn
from torch.nn import functional as fn
import numpy as np
class ContextNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.sectors=nn.Sequential(nn.AvgPool1d(3,2,1),nn.BatchNorm1d(18),
                        block(18,12,5),block(12,12,5,2),block(12,12,3,4))
        self.input=nn.Sequential(nn.BatchNorm1d(104),block(104,32,p=.08),block(32,32,5))
        self.middle=nn.Sequential(block(56,48,5,p=.08),block(48,48,5,2))
        self.deep=nn.Sequential(block(48,64,5,p=.10),block(64,64,5,2))
        self.bilstm=nn.LSTM(64,32,bidirectional=True,batch_first=True)
        self.up2=nn.Sequential(block(128,48,3,p=.10),block(48,48,5))
        self.up1=nn.Sequential(block(96,40,5,p=.07),block(40,32,5))
        self.head=nn.Sequential(block(64,32,5,p=.05),block(32,24,3),nn.Conv1d(24,2,1))
    def forward(self,x,a):
        b,c,s,l=a.shape
        u=self.sectors(a.transpose(1,2).reshape(b*s,c,l)).reshape(b,s,12,-1)
        x0=self.input(x)
        x1=self.middle(torch.cat([fn.avg_pool1d(x0,3,2,1),u.mean(1),u.amax(1)],1))
        x2=self.deep(fn.avg_pool1d(x1,3,2,1))
        state,_=self.bilstm(fn.avg_pool1d(x2,3,2,1).transpose(1,2).contiguous())
        def skip(saved,coarse):
            return torch.cat([saved,fn.interpolate(coarse,size=saved.shape[-1],mode='linear',align_corners=False)],1)
        y=self.up2(skip(x2,state.transpose(1,2)))
        y=self.up1(skip(x1,y))
        return self.head(skip(x0,y))
def kind(m):return {'B':'B','C':'C','F':'C'}.get(m,'D')
def new(m):
    return ContextNet() if m=='N' else Detector(kind(m))
def curves(m,net,grids,inputs):
    z=grids['O']
    pts={v:predict(net,inputs[v]) for v in variants(m)}
    return np.mean([restore(z,grids[v],pts[v],v) for v in variants(m)],axis=0,dtype='f8').astype('f'),pts
