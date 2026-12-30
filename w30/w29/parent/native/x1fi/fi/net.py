"""Width-32 gated-by-marks temporal convolution. No statistics from other batch rows."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .process import posterior
def settings():
 torch.set_num_threads(1)
 if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
 torch.use_deterministic_algorithms(True)
def normalize(X,mu,sd):
 return np.ascontiguousarray(np.clip((X-mu)/sd,-7.,7.),dtype='f')
class Block(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.norm=nn.LayerNorm(32)
  self.conv=nn.Conv2d(32,32,(1,5),padding=(0,2*d),dilation=(1,d))
  self.proj=nn.Linear(32,32)
  self.drop=nn.Dropout(.10)
 def forward(self,x,mask):
  h=self.norm(x)*mask
  h=self.conv(h.transpose(1,2).unsqueeze(2)).squeeze(2).transpose(1,2)
  return (x+self.drop(self.proj(F.silu(h))))*mask
class Net(nn.Module):
 def __init__(self,F):
  super().__init__()
  self.input=nn.Linear(F,32)
  self.blocks=nn.ModuleList(Block(d) for d in (1,2,4,8,16,32))
  self.output=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,2))
 def forward(self,x,mask):
  x=self.input(x)*mask
  for layer in self.blocks:x=layer(x,mask)
  raw=self.output(x)
  return -3.7+8.*torch.tanh(raw[...,0]/8.),raw[...,1]-1.3
def objective(net,ids,data,K):
 B=len(ids)
 n=[len(data[k][0]) for k in ids]
 L=max(n)
 x=np.zeros((B,L,data[ids[0]][0].shape[1]),'f')
 mask=np.zeros((B,L,1),'f')
 goal=np.zeros((B,2,L),'f')
 for i,k in enumerate(ids):
  x[i,:n[i]],goal[i,:,:n[i]]=data[k][:2]
  mask[i,:n[i],:]=1
 mask=torch.from_numpy(mask)
 u,v=net(torch.from_numpy(x),mask)
 detached=u.detach().numpy()
 grad=np.zeros((B,L),'f')
 val=0.
 for i,k in enumerate(ids):
  x_i=detached[i,:n[i]]
  logZ,m=posterior(x_i,K[data[k][2]],False)
  grad[i,:n[i]]=(m-goal[i,0,:n[i]])/n[i]
  val+=(logZ-float(x_i@goal[i,0,:n[i]]))/n[i]
 # d(log Z)/du = event marginal. Constant pair energy is not a fitted parameter.
 L1=(u*torch.from_numpy(grad)).sum()
 loss=(L1-L1.detach()+val)/B
 aux=F.binary_cross_entropy_with_logits(v,torch.from_numpy(goal[:,1,:]),reduction='none')
 loss=loss+.20*((aux*mask.squeeze(-1)).sum(1)/torch.tensor(n)).mean()
 return loss
@torch.inference_mode()
def emissions(net,X,mu,sd):
 x=torch.from_numpy(normalize(X,mu,sd))[None]
 return net(x,torch.ones((1,x.shape[1],1)))[0].numpy()[0].astype('d')
