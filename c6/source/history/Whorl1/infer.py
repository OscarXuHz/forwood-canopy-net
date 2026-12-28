"""No label/zip dependency at prediction time. Input one whitelisted-by-caller LAZ."""
from pathlib import Path
import json,sys,os
import numpy as np
import torch
from net import Net, settings, emissions
from process import posterior,interval
from inputs.metrics import source
from marks import from_laz
def load_model(directory):
 d=Path(directory)
 with np.load(d/'params.npz',allow_pickle=False) as data:
  params={k:data[k] for k in data.files}
 model=Net(len(params['mu']))
 model.load_state_dict(torch.load(d/'weights.pt',map_location='cpu',weights_only=True))
 model.eval()
 return model,params
def predict_marks(art,k,X,neutral=False):
 model,params=art
 u=emissions(model,X,params['mu'],params['sd'])
 K=params[source(k)]
 def decode(g):
  _,m,p,t=posterior(u,g)
  j=interval(p,t,m.sum())
  assert all(y-x>=11 for x,y in zip(j,j[1:]))
  return p,m,t,j
 p,m,t,j=decode(K)
 out=dict(p=p,event=m,counted=t,log_potential=u,points_cm=np.asarray(j,dtype='i4'))
 if neutral:
  pn,mn,tn,jn=decode(np.ones_like(K))
  out.update(neutral_p=pn,neutral_points_cm=np.asarray(jn,dtype='i4'))
 return out
def predict_laz(art,tree_id,payload):
 X,meta=from_laz(payload,tree_id)
 return predict_marks(art,tree_id,X),meta
def main():
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('--model',required=True)
 p.add_argument('--tree',required=True)
 p.add_argument('--laz',required=True)
 p.add_argument('--out',required=True)
 a=p.parse_args()
 settings()
 out,meta=predict_laz(load_model(a.model),a.tree,Path(a.laz).read_bytes())
 np.savez(a.out,TreeID=np.asarray(a.tree),source=np.asarray(source(a.tree)),
          maxZ=np.float64(meta['maxZ']),z_m=np.arange(len(out['p']))/100.,**out)
 print(json.dumps(dict(TreeID=a.tree,n=len(out['p']),Z_m=(out['points_cm']/100.).tolist())))
if __name__=='__main__':main()
