"""Unlabeled inference. No reference, fold, or training loader is imported."""
import argparse,csv,json,pathlib,io
import numpy as np
import laspy
from metrics import source
from design import maps
from geometry import estimate,baseline
import models as M

class Estimator:
    def __init__(self,weights,model):
        self.weights=json.loads(pathlib.Path(weights).read_text())
        assert self.weights['columns']==M.COLS
        with np.load(model,allow_pickle=False) as f:self.st=dict(f)
        self.nets=M.instantiate(self.st)
    def cloud(self,tid,stream):
        x=laspy.read(stream,laz_backend=laspy.LazBackend.Lazrs).xyz
        d=estimate(x);d['grid'],d['base']=baseline(d);d['npts']=len(x)
        out=M.predict(maps(d,tid),self.st,self.nets)
        w=np.asarray(self.weights['sources'][source(tid)])
        assert np.min(w)>=0 and abs(w.sum()-1)<1e-7
        return d['grid'],out@w,out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',default='delivery/deploy.json')
    p.add_argument('--model',default='fit/all/model.npz')
    p.add_argument('--out',required=True,type=pathlib.Path)
    p.add_argument('cloud',nargs='+',type=pathlib.Path)
    args=p.parse_args()
    assert len({c.stem for c in args.cloud})==len(args.cloud)
    est=Estimator(args.weights,args.model)
    with args.out.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['TreeID','Z','D'])
        for path in args.cloud:
            assert path.suffix.lower()=='.laz'
            z,y,_=est.cloud(path.stem,io.BytesIO(path.read_bytes()))
            w.writerows((path.stem,f'{h:.1f}',f'{v:.12f}') for h,v in zip(z,y))
if __name__=='__main__': main()
