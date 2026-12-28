"""Six orthographic views, independent full-data retraining and raw inference."""
import csv, io, sys, json, time, zipfile, hashlib
from importlib.metadata import version
from statistics import median
from pathlib import Path
import laspy
import torch
import torch.nn as nn
import torch.nn.functional as F

dataset, work, v4, epochs = map(Path,sys.argv[1:])
sys.path.insert(0,str(v4/'v3/base'))
import nested as N
from nested import np,source
from centre import original_centres

def validate():
    assert __debug__ and N.sha(dataset)=='e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461'
    assert N.sha(epochs)=='a062409420994cffcb3bef8c94b3ff482ad111c0d941ad83f45334bb73b63e5a'
    for pkg,want in N.check_sources()['dependencies'].items():
        assert version(pkg)==want,(pkg,version(pkg),want)
    lock=json.loads(epochs.read_text())['views']
    chosen={int(k):int(median(v)) for k,v in lock.items()}
    assert chosen=={5027:11,6027:10,7027:10,8027:12}
    return chosen

def project(archive,path,test):
    a=laspy.read(io.BytesIO(archive.read(path)),laz_backend=laspy.LazBackend.Lazrs).xyz
    k=Path(path).stem
    a[:,:2]-=a[:,:2].mean(0)
    H=max(2.,a[:,2].max()); n=len(np.arange(0,H+.02,.01))-1
    if test: assert N.profile(a)[1].shape[1]==n
    t,axis=original_centres(a,H,source(k)=='NO')
    z=a[:,2]
    x,y=[a[:,j]-np.interp(z,t[:,0],axis[:,j]) for j in range(2)]
    r=np.hypot(x,y);i=np.floor(z*100).astype(int)
    keep=(i>=0)&(i<n)&(r<.72)
    twig=(r-np.interp(z,t[:,0],t[:,1])>=.03)[keep]
    x,y,i=x[keep],y[keep],i[keep]
    V=[]
    for angle in np.deg2rad(np.arange(6)*30):
        c,s=np.cos(angle),np.sin(angle)
        idx=i*36+np.floor((x*c+y*s+.72)*25).astype(int).clip(0,35)
        count=np.bincount(idx,minlength=n*36)
        dep=np.bincount(idx,np.abs(y*c-x*s),minlength=n*36)/np.maximum(1,count)
        out=np.bincount(idx[twig],minlength=n*36)
        V.append(np.stack([count>0,np.log1p(count),dep/.72,np.log1p(out)]).reshape(4,n,36).astype('f2'))
    return np.stack(V)

def prepare():
    root='ST_WhorlDetection_StemEstimation/'
    X={}; D={}
    with zipfile.ZipFile(dataset) as z:
        for row in csv.DictReader(io.StringIO(z.read(root+'train/branch_references.csv').decode('utf-8-sig'))):
            D.setdefault(row['TreeID'],[]).append(float(row['Z']))
        assert len(D)==189 and set(D)==set(N.manifest['groups'])
        for values in D.values(): values.sort()
        for part,expected in [('train',189),('test',64)]:
            files=sorted(n for n in z.namelist() if n.startswith(root+part+'/laz/') and n.endswith('.laz'))
            ids=sorted(Path(n).stem for n in files)
            assert len(set(ids))==len(ids)==expected and set(X).isdisjoint(ids)
            if part=='train': assert sorted(D)==ids
            for j,n in enumerate(files):
                k=Path(n).stem
                X[k]=project(z,n,part=='test')
                if not j%20:print(part,j,time.time())
    return X,D,ids

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(4,8,(5,5),stride=(2,3),padding=2,bias=False),nn.BatchNorm2d(8),nn.SiLU(),nn.Conv2d(8,12,3,padding=1,stride=(1,2),bias=False),nn.BatchNorm2d(12),nn.SiLU(),nn.Conv2d(12,16,3,padding=1,stride=(1,2),bias=False),nn.BatchNorm2d(16),nn.SiLU())
        self.res=nn.ModuleList([nn.Sequential(nn.Conv1d(32,32,5,dilation=i,padding=2*i,bias=False),nn.BatchNorm1d(32),nn.SiLU(),nn.Dropout(.08)) for i in (1,2,4,8,16,1)])
        self.head=nn.Conv1d(32,1,1)
    def forward(self,x):
        y=self.enc(x)
        z=torch.cat([y.mean(3),y.amax(3)],1)
        for m in self.res:z=z+m(z)
        return F.interpolate(self.head(z),scale_factor=2,mode='linear',align_corners=False)[:,0,:x.size(2)]

def run(seed,limit,X,D,outer):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    sub=sorted(D)
    assert len(sub)==189 and set(sub).isdisjoint(outer)
    Y={k:np.exp(-.5*((np.arange(X[k].shape[2])[:,None]+.5-100*np.array(D[k]))/2)**2).max(1).astype('f') for k in sub}
    def batch(keys,aug):
        n=max(X[k].shape[2] for k in keys)
        x=np.zeros((len(keys),4,n,36),'f'); y=np.full((len(keys),n),-1,'f')
        for i,k in enumerate(keys):
            v=X[k][int(rng.integers(6))];l=v.shape[1]
            x[i,:,:l]=v[:,:,::-1] if rng.random()<.5 else v
            y[i,:l]=Y[k]
        return torch.from_numpy(x),torch.from_numpy(y)
    net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,14,eta_min=.00025)
    @torch.no_grad()
    def query(keys):
        net.eval();pred={}
        for k in keys:
            x=torch.from_numpy(X[k].astype('f'))
            pred[k]=net(x).sigmoid().mean(0).numpy().copy()
        return pred
    for ep in range(limit):
        net.train();keys=rng.permutation(sub).tolist()
        for j in range(0,len(keys),6):
            x,y=batch(keys[j:j+6],True)
            logits=net(x);mask=y>=0
            loss=F.binary_cross_entropy_with_logits(logits[mask],y[mask],pos_weight=torch.tensor(5.))
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        sched.step()
        print(seed,ep+1,limit,time.time())
    state={k:t.detach().cpu().numpy() for k,t in net.state_dict().items()}
    np.savez_compressed(work/'models'/f's{seed}.npz',**state)
    prob=query(outer)
    assert sorted(prob)==outer and len(prob)==64
    for k,p in prob.items():
        assert p.shape==(X[k].shape[2],) and np.isfinite(p).all() and 0<=p.min()<=p.max()<=1
    np.savez_compressed(work/'pred'/f's{seed}.npz',**prob)

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    chosen=validate()
    work.mkdir()
    (work/'pred').mkdir();(work/'models').mkdir()
    X,D,outer=prepare()
    for seed,limit in sorted(chosen.items()):
        run(seed,limit,X,D,outer)
    N.write(work/'receipt.json',dict(train=len(D),queries=len(outer),epochs=chosen,cache=False))
