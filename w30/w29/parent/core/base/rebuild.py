"""Reconstruct the retained geometric stem estimator on the official archive."""
from support import *
from nested import profile,trace,blind_feature,blind,infer,weight,split,no,SimpleNamespace,interpolate,grid
import laspy,rescue
from blind import estimate
from predict import design,model_for,kernel,smooth,apply_model
def coefficients(fn):
    # Record digests for all numeric arrays captured by a fitted function.
    pairs={}
    for k,c in zip(fn.__code__.co_freevars,fn.__closure__ or ()):
        v=c.cell_contents
        if isinstance(v,np.ndarray):
            pairs[k]=[list(v.shape),str(v.dtype),sha(v.tobytes())]
        elif callable(v):
            pairs[k]=coefficients(v)
    return pairs

def centered(raw):
    a=laspy.read(io.BytesIO(raw),laz_backend=laspy.LazBackend.Lazrs).xyz
    a[:,:2]-=a[:,:2].mean(axis=0)
    return a
def extract(t):
    guard()
    part=BASE if t in IDS else TEST
    a=centered(member(t,part))
    r=profile(a);track=trace(a,r[2],source(t)=='NO')
    feat=None
    if source(t)=='NO':
        with zipfile.ZipFile(ZIP) as z:feat=blind_feature(z,t,'train' if part==BASE else 'test')
    return r,track,feat
def main():
    with zipfile.ZipFile(ZIP) as z:raw=z.read(BASE+'stem_references.csv')
    assert sha(raw)=='7736748d16940ea26afe97c8be14ce6db69a4a4d36459f39fc2f8cba1d49e349'
    stems={t:[] for t in IDS}
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        if r['D'].strip():stems[r['TreeID']].append((float(r['Z']),float(r['D'])))
    for v in stems.values():
        v.sort()
        assert len(v)>0
    R,T,F={},{},{}
    keys=IDS
    for t,(r,track,feat) in zip(keys,batch(extract,keys),strict=True):
        R[t]=r;T[t]=track
        if feat is not None:F[t]=feat
    guard()
    n=no(IDS)
    limits=rescue.fit(IDS,{k:R[k] for k in IDS},{k:T[k] for k in IDS},stems)
    labels={t:stems[t] for t in n}
    # The existing analytic stacking coefficient uses four training partitions.
    coef=weight(n,split(n,4),({t:R[t] for t in n},{t:T[t] for t in n},{t:F[t] for t in n}),labels)
    w=coef['w']
    save('base/model.json',dict(mix=coef,safeguard=limits))
    fitted={}
    for country in ('FI','NO','SE'):
        rows=subset((country,))
        x={k:design(R[k],T[k],country,'regular') for k in rows}
        data=SimpleNamespace(stems=stems)
        fitted[country]=model_for(rows,data,x,.4,'regular') if country=='SE' else kernel(rows,data,x,.008 if country=='FI' else .06,'regular')
    extra=estimate.fit_residuals(n,F,{k:np.asarray(labels[k]).T for k in n},True)
    store('base/residuals.npz',**{'reg'+str(i):m for i,m in enumerate(extra)})
    save('base/coefficients.json',{s:coefficients(m) for s,m in fitted.items()})
    for required in ['calibration/config.json','stack/model.npz','P/-1.npz','base/model.json']:
        assert Path(required).is_file()
    with Path('TRAINED.sha256').open('x') as log:
        for folder in ('T','P','oof','calibration','stack','base'):
            for p in sorted(Path(folder).rglob('*')):
                if p.is_file():log.write(digest(p)+'  '+str(p)+'\n')
    print('training sealed',digest('TRAINED.sha256'),flush=True)
    # First access to the unlabelled point clouds, after the last fit.
    os.environ['C8_PHASE']='blind'
    regular={};blind_inputs={}
    for t,(r,track,feat) in zip(QUERY,batch(extract,QUERY),strict=True):
        R[t]=r;T[t]=track
        if feat is not None:blind_inputs[t]=feat
        country=source(t)
        m=fitted[country]
        x=design(r,track,country,'regular')
        regular[t]=apply_model(m,x) if country=='SE' else smooth(m,x,.55 if country=='FI' else 1.7)
    backup={k:list(zip(estimate.GRID,u)) for k,u in estimate.apply_residuals(no(QUERY),blind_inputs,extra,True)}
    for t in QUERY:
        curve=regular[t]
        if source(t)=='NO':
            curve=[(h,(1-w)*d+w*interpolate(backup[t],h)) for h,d in regular[t]]
        model=limits.get(source(t))
        a=None
        if model is not None:
            support,gap=rescue._quality(R[t],T[t])
            if support<model['min_good'] or gap>model['gap']:
                a=centered(member(t,TEST))
        pred,_=rescue.apply(a,R[t],T[t],list(curve),limits,source(t))
        z=[float(h) for h,d in pred]
        assert z==grid(z[-1]) and z[-1]>=R[t][2]
        # The geometric parent was serialized at seven decimal places before mixing.
        store('base/'+t+'.npz',z=z,p=[float(f'{float(d):.7f}') for h,d in pred],
              maxZ=float(R[t][2]),regular=np.array(regular[t]),combined=np.array(curve))
if __name__=='__main__':main()
