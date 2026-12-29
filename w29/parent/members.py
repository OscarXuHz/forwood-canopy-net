"""Generate M29 members inside a freshly completed C8 run. No old output directory is accepted."""
from support import *
from assemble import D,B
from pathlib import Path
import math

ROOT=Path(__file__).resolve().parent
TARGET=Path('../members')
C8='249dd095476d7ff2af66923249005e6136eeedc5e56119c839d65a48075ceb54'
TRAIN='113f117ac9de3d49eb1f04daca72833282c1173f36d7578428416bd22e3dc2cb'
PARENT_FILE=Path('canopy_fusion_C8.zip')
def data(name,t):return load(Path(name)/(t+'.npz'))
def put(name,t,**kw):store(TARGET/name/(t+'.npz'),**kw)
def get(name,t):return data(TARGET/name,t)
def curve(a,z):
    a=np.asarray(a,dtype='d')
    assert a.shape==(len(z),2) and np.array_equal(a[:,0],z)
    assert np.isfinite(a).all() and np.all((a[:,1]>=0)&(a[:,1]<2))
    return a[:,1]

@lru_cache(None)
def parent():
    assert os.environ['C8_PHASE']=='blind'
    assert digest('TRAINED.sha256')==TRAIN and digest(PARENT_FILE)==C8
    assert digest('../height_kernel.npy')==read('../fit.json')['height_kernel']
    with zipfile.ZipFile(PARENT_FILE) as z:
        assert z.namelist()==[B,D] and z.testzip() is None
        stem=z.read(D)
        branches=z.read(B)
    assert sha(stem)=='4f03b57ca17128b36877bd0a25b452ce7de786a1256a0411df60b8cb435bcff8'
    rows={t:[] for t in QUERY}
    whorls={t:[] for t in QUERY}
    for r in csv.DictReader(io.StringIO(stem.decode())):
        rows[r['TreeID']].append((float(r['Z']),float(r['D'])))
    for line in branches.splitlines(keepends=True)[1:]:whorls[line.split(b',')[0].decode()].append(line)
    assert sum(map(len,rows.values()))==1709 and all(whorls.values())
    return {k:np.array(v) for k,v in rows.items()},whorls

@lru_cache(None)
def audit():return read('audit/verified.json')['trees']

def inputs(t):
    guard()
    table=parent()[0][t]
    z,d=table.T
    top=float(data('base',t)['maxZ'])
    assert top==audit()[t]['top'] and z[-1]==math.ceil(top)+2
    assert np.array_equal(z,np.r_[.6,1.3,np.arange(2.,z[-1]+1.)])
    raw=member(t,TEST)
    assert sha(raw)==audit()[t]['input']
    return source(t),raw,table,z,d,top

def link_x1():
    parent()
    # X1 shares C8's L weights, Whorl1 weights and full P. Materialize only
    # verified copies from this source and this run. Its V head is never used.
    links=read(ROOT/'x1_reuse.json')
    assert len(links)==34
    for name,(n,h) in links.items():
        p=SRC/n[6:] if n.startswith('@core/') else Path(n)
        assert digest(p)==h,name
        f=Path('../runtime/x1fi')/name
        f.parent.mkdir(parents=True,exist_ok=True)
        with f.open('xb') as out:out.write(p.read_bytes())
        assert digest(f)==h
    print('X1 shared parameter and library digests',len(links),flush=True)

@lru_cache(None)
def first():
    import s1_runtime as S
    S.init_cpu()
    return S,S.load()

def s1_s3(t):
    s,raw,table,z,d,H=inputs(t)
    S,states=first()
    import s3_stem
    f=S.geometry(t,raw)
    p=f[0]
    assert p['src']==s and p['R'][2]==H
    by={i:S.fold(i,f,states[i])[1] for i in range(5)}
    y=curve(S.s1.predict(by),z)
    # Fold checks operate on the measurement features already produced above.
    folds=np.stack([curve(S.s1.predict_fold(i,by[i]),z) for i in range(5)])
    assert np.array_equal(y,[math.fsum(r)/5 for r in folds.T])
    out=curve(s3_stem.predict(table,p['R'],p['T']),z)
    put('s1s3',t,z=z,S1=y,S1_folds=folds,S3=out)
    return len(z)

@lru_cache(None)
def second():
    import s2stage
    from s2stage import api
    s2stage.configure()
    suites=s2stage.load()
    assert len(suites.folds)==5 and all(len(f)==3 for f in suites.folds)
    return api,suites

def s2(t):
    s,raw,table,z,d,H=inputs(t)
    api,suites=second()
    # Same steps as s2stage.profile and predict, with the five fold traces retained.
    features=api._features(s,raw)
    curves=[api._one(suite,features) for suite in suites.folds]
    zs=curves[0][:,0]
    assert all(np.array_equal(c[:,0],zs) for c in curves)
    folds=np.stack([c[:,1] for c in curves])
    avg=np.mean(folds,axis=0,dtype=np.float64)
    result=api._align(np.column_stack((zs,avg)),api._grid(z))
    y=curve(result,z)
    assert np.array_equal(y,np.mean(folds,axis=0,dtype='d')[:len(z)])
    put('s2',t,z=z,S2=y,S2_folds=folds[:,:len(z)],original_grid=zs)
    return len(z)

@lru_cache(None)
def fourth():
    from x2_deploy import X2
    return X2(ROOT/'x2_assets'),np.load('../height_kernel.npy',allow_pickle=False)
def x2_c(t):
    s,raw,table,z,d,H=inputs(t)
    from c_v2.predict import predict
    X,k=fourth()
    if s=='FI':x=X.predict(s,z,d,H,data('FI',t))
    else:
        x=X.predict(s,z,d)
        assert np.array_equal(x,d)
    c=predict(s,z,d,raw,k)
    for v in (x,c):curve(np.column_stack((z,v)),z)
    put('x2c',t,z=z,X2=x,C=c)
    return len(z)

def whorl(t):
    s,raw,table,z,d,H=inputs(t)
    grid=np.arange(math.ceil(H*100)+1)/100.
    aux={}
    if s=='FI':
        import w2fi,x1fi
        w2fi.configure()
        x1fi.configure()
        a=x1fi.components(t,raw)
        lp=data('LP',t)
        w=data('FI',t)
        for name,v in (('z',grid),('L',lp['l']),('P',lp['p']),('W',w['p'])):
            assert np.array_equal(a[name],v),name
        assert np.array_equal(a['C4'],.75*lp['q']+.25*w['p'].astype('d'))
        r=w2fi.from_prior(raw,a)
        q=r['p']
        assert np.array_equal(q,(a['L']+a['P']+a['W']+r['T'])*.25)
        assert np.array_equal(grid,r['z'])
        points=r['points_m']
        aux=dict(T=r['T'],L=a['L'],P=a['P'],W=a['W'])
    elif s=='NO':
        r=data('NO',t)
        assert np.array_equal(grid,r['z'])
        q,points=r['q_B'],r['points']
    else:
        assert s=='SE'
        import se_v2
        a=data('SE',t)
        assert np.array_equal(a['X'],(2*a['LP']+a['T'])/3)
        assert np.array_equal(grid,a['z'])
        r=se_v2.predict(raw,a['X'],se_v2.load_parameters())
        assert r['z0_cm']==0
        q,points=r['p'],np.asarray(r['points_m'])
        aux=dict(X=a['X'])
    assert grid.shape==q.shape and np.all((q>=0)&(q<=1))
    assert points.ndim==1 and len(points)>0 and np.all(np.diff(points)>0)
    assert points[0]>=0 and points[-1]<=H+.010001
    assert np.allclose(points*100,np.rint(points*100),rtol=0,atol=1e-8)
    put('whorl',t,z=grid,p=q,points=points,**aux)
    return len(points)

if __name__=='__main__':
    parent()
    step=sys.argv[1]
    if step=='link':link_x1()
    else:
        fun={'s1s3':s1_s3,'s2':s2,'x2c':x2_c,'whorl':whorl}[step]
        counts=batch(fun,QUERY)
        assert len(counts)==64 and (step=='whorl' or sum(counts)==1709)
        print(step,len(counts),sum(counts),flush=True)
