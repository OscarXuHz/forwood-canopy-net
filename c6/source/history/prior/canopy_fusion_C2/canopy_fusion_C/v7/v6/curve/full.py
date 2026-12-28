"""Full-data curve ensemble. Only unlabeled LAZ members are used for prediction."""
import csv, hashlib, io, json, platform, sys, time, zipfile
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from statistics import median

import laspy
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d as gf, uniform_filter1d as box

if not __debug__ or len(sys.argv) != 5:
    raise ValueError("Run via run.sh with assertions enabled")
dataset, work, v4, epochs_file = map(Path, sys.argv[1:])
assert all(p.is_absolute() for p in (dataset, work, v4, epochs_file))
sys.path.insert(0, str(v4 / 'v3/base'))
import nested as N
import branches as B
import whorl_net.train_eval as te
from centre import original_centres
from nested import source

def sample(k, R):
    return B.sample_from_profile_output(k, R[k])


def unroll(k, a, H, n):
    # Only the five radial bands and the surface enter the curve model.
    t,axis=original_centres(a,H,source(k)=='NO')
    z=a[:,2]
    x,y=[a[:,j]-np.interp(z,t[:,0],axis[:,j]) for j in range(2)]
    r=np.hypot(x,y)-np.interp(z,t[:,0],t[:,1])
    b=np.floor((np.arctan2(y,x)%(2*np.pi))*36/np.pi).astype(int)%72
    i=np.floor(z*100).astype(int)
    def count(mask,h=i):
        m=mask&(h>=0)&(h<n)
        return np.bincount(h[m]*72+b[m],minlength=n*72).reshape(n,72).astype('f')
    bands=[count((r>=lo)&(r<hi)) for lo,hi in zip([0,.03,.08,.2,.4],[.03,.08,.2,.4,.8])]
    face=count(abs(r)<.02)
    return np.stack(bands+[face])


def geometry(x):
    # All unroll tensors are height x 72, with circular boundaries.
    def smooth(x,s=1.):return gf(x,s,axis=1,mode='wrap')
    def win(x,n=5):return box(x,n,axis=0,mode='constant')*n
    def peaks(y):
        return (y>np.roll(y,-1,axis=1))&(y>=np.roll(y,1,axis=1))&(y>y.mean(1,keepdims=True)*1.1+.06)
    def contrast(y):
        bg=box(y,41,mode='nearest')
        return (y-bg)/(.04+y+bg)
    assert x.ndim==3 and x.shape[0]==6 and x.shape[2]==72
    layers=x[:5]
    stem=x[5]
    ww=[win(t,5).clip(0) for t in layers]
    near=ww[1]+ww[2];far=ww[3]+ww[4]
    mass=near+far
    visible=(win(stem,11)>.5).mean(1)
    out=[visible,(win(stem,3)>.5).mean(1),contrast(visible),((near>.5)&(win(stem,7)>.5)).mean(1)]
    for a in [ww[1],ww[2],ww[3],ww[4],near]:
        cov=(a>.5).mean(1)
        field=smooth(np.log1p(a),1.15)
        out.extend([cov,contrast(cov),peaks(field).sum(1)/10])
    ext=sum(ww[i]*m for i,m in enumerate([.015,.055,.14,.3,.6]))
    reach=smooth(ext)/(smooth(mass+ww[0])+.25)
    density=smooth(np.log1p(mass+ww[0]))
    dual=peaks(density)&(np.maximum.reduce([np.roll(peaks(reach),j,axis=1) for j in (-1,0,1)]))
    avg=ext.sum(1)/(1+(mass+ww[0]).sum(1))
    out.extend([avg*2,contrast(avg),reach.max(1)*1.6,reach.std(1)*5,reach.mean(1)*3,
                peaks(reach).sum(1)/10,dual.sum(1)/8,contrast(dual.sum(1)/8),
                ((near>.5)&(smooth(far)>.5)).mean(1),((ww[1]>.5)&(smooth(ww[2])>.5)).mean(1)])
    # Compare near-ring z centroids over +/- 8 bins at each azimuth.
    z=np.arange(len(near),dtype='d')[:,None]
    def centroid(arr):
        a=smooth(arr.astype('d'))
        w=win(a,17).clip(0)
        return (win(z*a,17)-z*w)/(w+.05),w
    q,w=centroid(layers[1]);r,v=centroid(layers[2])
    angle=np.arctan((r-q)/8.5)
    support=np.minimum(w,v)
    wt=(support/(support+1.5))*np.sqrt(np.log1p(ww[1]))
    den=wt.sum(1)+.5
    out.extend([(wt*angle).sum(1)/den,(wt*abs(angle)).sum(1)/den,
                (wt*(angle>.25)).sum(1)/den,(wt*(angle<-.25)).sum(1)/den,
                (support>1.).mean(1)])
    a=np.asarray(out,dtype='f')
    assert a.shape==(34,len(near)) and np.isfinite(a).all()
    return a


def train_model(R,X,D,seed,epochs):
    sub=sorted(D)
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    targets={k:te.build_whorl_targets(X[k].shape[1],D[k]) for k in sub}
    weights=te._compute_source_tree_weights([sample(k,R) for k in sub],balance=True)
    model=B.WhorlRingNet1D(replace(B.TrainConfig.cpu_smoke().net_cfg,in_channels=56))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,14,eta_min=.00015)
    criterion=te.WhorlFocalDiceLoss()
    def batch(keys,train):
        L=max(X[k].shape[1] for k in keys)
        feat=np.zeros((len(keys),56,L),dtype='f');m=np.zeros((len(keys),1,L),dtype='f')
        y=np.zeros((3,len(keys),1,L),dtype='f')
        for i,k in enumerate(keys):
            n=X[k].shape[1]
            feat[i,:,:n]=X[k];m[i,0,:n]=1
            if train:
                y[:,i,:,:n]=np.asarray(targets[k]).reshape(3,1,n)
                feat[i,22:]*=(rng.random((34,1))>=.1)/.9
        return torch.from_numpy(feat),torch.from_numpy(m),torch.from_numpy(y)
    @torch.no_grad()
    def query(ids):
        model.eval();p={}
        for j in range(0,len(ids),10):
            keys=ids[j:j+10]
            x,vm,_=batch(keys,False)
            for k,a in zip(keys,model(x,vm).sigmoid().numpy()[:,0]):
                p[k]=a[:X[k].shape[1]].copy()
        return p
    # Keep the original 14-epoch cosine schedule and stop at the locked prefix.
    for e in range(epochs):
        model.train();ids=rng.permutation(sub).tolist()
        for j in range(0,len(ids),10):
            keys=ids[j:j+10]
            x,vm,(target,mask,spatial)=batch(keys,True)
            tw=torch.tensor([weights[k] for k in keys],dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(x,vm),target,mask,spatial,tw)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        sched.step()
        print('trained',seed,e+1,round(time.monotonic()-start,2))
    return model,query


def rebuild(z, files, R, X, part):
    digest = hashlib.sha256()
    for i, k in enumerate(sorted(files), 1):
        assert k not in X
        a = laspy.read(io.BytesIO(z.read(files[k])), laz_backend=laspy.LazBackend.Lazrs).xyz
        a[:, :2] -= a[:, :2].mean(0)
        R[k] = N.profile(a)
        n = R[k][1].shape[1]
        geom = geometry(unroll(k, a, R[k][2], n))
        del a
        s = sample(k, R)
        prev = te.build_density_invariant_features(s.counts, stem=s.stem, height_m=s.height_m, quality=s.quality)
        assert prev.shape == (22, n)
        X[k] = np.vstack((prev, geom))
        assert X[k].shape == (56, n) and np.isfinite(X[k]).all()
        digest.update(k.encode() + b'\0' + X[k].tobytes())
        if i % 20 == 0 or i == len(files):
            print(part, i, round(time.monotonic()-start, 2))
    return digest.hexdigest()


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert platform.python_version() == '3.12.3' and platform.machine() == 'x86_64'
    ref = N.check_sources()
    deps = {k: version(k) for k in ref['dependencies']}
    assert deps == ref['dependencies']
    assert N.sha(dataset) == ref['input_sha256']
    lock = N.sha(epochs_file)
    assert lock == 'a062409420994cffcb3bef8c94b3ff482ad111c0d941ad83f45334bb73b63e5a'
    folds = json.loads(epochs_file.read_text())['curve']
    epochs = {int(k): median(v) for k, v in folds.items()}
    assert epochs == {5027: 13, 6027: 12, 7027: 12, 8027: 11}
    work.mkdir(parents=True, exist_ok=False)
    (work/'models').mkdir()
    (work/'pred').mkdir()
    print('verified inputs', epochs)
    R, X, D, queries = {}, {}, {}, {}
    with zipfile.ZipFile(dataset) as z:
        raw = z.read(N.geometry.TRAIN + 'branch_references.csv')
        labels = hashlib.sha256(raw).hexdigest()
        for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
            D.setdefault(row['TreeID'], []).append(float(row['Z']))
        for heights in D.values():
            heights.sort()
        assert len(D) == 189 and sorted(D) == sorted(N.manifest['groups'])
        train = {k: N.geometry.TRAIN+'laz/'+k+'.laz' for k in D}
        tr_hash = rebuild(z, train, R, X, 'train')
        for seed in sorted(epochs):
            model, queries[seed] = train_model(R, X, D, seed, epochs[seed])
            arrays = {k: t.detach().cpu().numpy() for k, t in sorted(model.state_dict().items())}
            assert arrays and all(np.isfinite(v).all() for v in arrays.values())
            np.savez(work/'models'/f's{seed}.npz', **arrays)
        files = [n for n in z.namelist() if '/test/laz/' in n and n.endswith('.laz')]
        test = {Path(n).stem: n for n in files}
        assert len(test) == len(files) == 64 and set(test).isdisjoint(train)
        assert len(N.no(test)) == 7
        te_hash = rebuild(z, test, R, X, 'inference')
    lengths = {k: R[k][1].shape[1] for k in test}
    for seed, query in queries.items():
        pred = query(sorted(test))
        assert sorted(pred) == sorted(test)
        for k, p in pred.items():
            assert p.shape == (lengths[k],) and p.dtype == np.float32
            assert np.isfinite(p).all() and 0 <= p.min() <= p.max() <= 1
        np.savez(work/'pred'/f's{seed}.npz', **pred)
    N.write(work/'run.json', dict(input=ref['input_sha256'], dependencies=deps, lock=lock,
            labels=labels, train_features=tr_hash, inference_features=te_hash,
            epochs=epochs, train_count=len(D), lengths=lengths))
    print('complete', round(time.monotonic()-start, 2))


if __name__ == '__main__':
    start = time.monotonic()
    main()
