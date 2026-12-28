"""Load one isolated deployment dependency and process only allowed anonymous LAZ members."""
import os,sys,io,math,json,zipfile,hashlib,resource,shutil,time
from pathlib import Path
from portable import read_zip,digest
from kernel import source,SOURCES,FAMILIES,check_z,check_p,profile
import numpy as np
ROOT=Path(__file__).resolve().parent
PREFIX='ST_WhorlDetection_StemEstimation/test/laz/'
def ids(archive):
    with zipfile.ZipFile(archive) as z:
        names=sorted(Path(p).stem for p in z.namelist() if p.startswith(PREFIX) and p.endswith('.laz'))
    assert len(names)==len(set(names))==64
    return names
def guard():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert len(os.sched_getaffinity(0))==1
    assert not Path('STOP').exists() and not Path('../../STOP').exists()
    assert shutil.disk_usage('.').free>int(os.environ.get('RESERVE_GIB',1))*2**30
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<3584*1024
def scope(name,s,actual):
    if name=='LP':return s in ('FI','SE')
    if name=='Whorl1':return s=='FI'
    if name=='J':return s=='NO'
    key='stem' if name in ('Upper','Target') else s
    return actual['changes'][key] and s in actual['inputs'][name]['sources']
def factory(name,dir):
    if name=='LP':
        from infer_layer import forward
        return lambda raw,k,s,old:forward(raw,k,s)
    if name=='J':
        import method_j,geometry_j
        with np.load(ROOT/'weights/J.npz',allow_pickle=False) as a:model=dict(a)
        def load(raw,k,s,old):
            g=geometry_j.cloud(raw)
            p=method_j.probability(model,*geometry_j.features(g))
            return dict(p=p,z=g['z'],maxZ=g['H'])
        return load
    sys.path.insert(0,str(dir))
    if name=='Whorl1':
        import infer
        infer.settings();model=infer.load_model(dir)
        def run(raw,k,s,old):
            a,_=infer.predict_laz(model,k,raw)
            return dict(p=a['p'])
        return run
    if name=='Point':
        import infer
        return lambda raw,k,s,old:dict(p=infer.infer(raw,s,dir)[0])
    if name=='Field':
        import infer
        infer.one_thread();model=infer.Predictor(dir)
        return lambda raw,k,s,old:dict(p=model.predict(raw)[0])
    if name=='Norway':
        import norway
        model=norway.torch.load(dir/'deploy.pt',map_location='cpu',weights_only=True)
        return lambda raw,k,s,old:norway.infer(io.BytesIO(raw),model)
    if name=='Upper':
        import infer
        model=infer.load_model()
        def run(raw,k,s,old):
            v=infer.infer(raw,k,[(z,d) for z,d,_ in old],model)
            return dict(profile=np.array([(z,float(f'{d:.7f}')) for z,d in v]))
        return run
    if name=='Target':
        import infer
        m,choice=infer.read_bundle(dir/'deploy')
        def run(raw,k,s,old):
            v=infer.profile(infer.infer_bytes(k,raw,m,choice))
            return dict(profile=np.array([(z,float(f'{d:.12f}')) for z,d in v]))
        return run
    raise ValueError(name)
def main(name,prior,out):
    guard()
    actual=json.loads((ROOT/'actual.json').read_text())
    archive=Path(os.environ['DATASET'])
    assert digest(prior)=='3566c64e6acd26cd6539a630a0ee4fd1317f4fdff15697d64e89ad6b26134f41'
    trees=ids(archive);prev=read_zip(prior,trees)
    targets=[k for k in trees if scope(name,source(k),actual)]
    if not targets:return
    model=ROOT/name
    dest=out/name
    dest.mkdir()
    if name=='Point':os.chdir(model)
    run=factory(name,model)
    with zipfile.ZipFile(archive) as z:
        for i,k in enumerate(targets):
            guard()
            raw=z.read(PREFIX+k+'.laz')
            rec=run(raw,k,source(k),prev[1][k])
            if 'profile' in rec:profile(rec['profile'].tolist())
            else:
                check_p(rec['p'] if 'p' in rec else rec['q'],len(rec.get('p',rec.get('q'))))
                if 'z' in rec:check_z(rec['z'],len(rec['z']))
            with (dest/(k+'.npz')).open('xb') as w:np.savez(w,**rec)
            if i%10==0:print(time.strftime('%T'),name,i+1,'of',len(targets),resource.getrusage(0).ru_maxrss,flush=True)
    print(name,'done',len(targets),flush=True)
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
