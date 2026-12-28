"""Point-level variants. No labels used in this module."""
from common import *
import numpy as np, zipfile, io
from geometry import xyz, transform
views={'O':(0.,1.,1.,0)}
for mode in 'RTH':
    for i,sign in enumerate((1,-1),1):
        views[mode+str(i)]=(sign*7.5,1. if mode=='R' else (.84 if i==1 else .71),
                            1.-sign*.025 if mode=='H' else 1.,72130+i)
def variants(m):
    base='H' if m=='N' else m
    return ['O']+([base+'1',base+'2'] if base in ('R','T','H') else [])
def path(k,v):
    return Path('feat' if v=='O' else 'feat'+v)/(k+'.npz')
def cloud(k):
    assert k in ids
    with zipfile.ZipFile(zip_path) as ar:
        return xyz(io.BytesIO(ar.read(train_prefix+'laz/'+k+'.laz')))
def alter(p,v):
    if v=='O':return p
    angle,keep,scale,seed=views[v]
    a=np.deg2rad(angle)
    q=p[np.random.default_rng(seed).random(len(p))<keep] if keep<1. else p.copy()
    q[:,:2]=q[:,:2]@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    q[:,2]*=scale
    return q
def generate(k):
    if guard():raise RuntimeError('guard')
    p=cloud(k)
    sizes={}
    for v in views:
        name=path(k,v)
        if name.exists():continue
        if guard():raise RuntimeError('guard')
        q=alter(p,v)
        f=transform(q,source(k))
        if f is None:raise ValueError('Unexpected empty training cloud '+k)
        sizes[v]=[len(q),len(f['z'])]
        tmp=name.with_suffix('.tmp.npz')
        np.savez(tmp,**{a:f[a] for a in ('x','a','z','b') if a!='b' or v=='O'})
        tmp.replace(name)
        del f,q
    return sizes
def restore(z,zv,prob,v):
    if v=='O':
        assert np.array_equal(z,zv)
        return prob
    return np.interp(z*views[v][2],zv,prob,left=0.,right=0.)
if __name__=='__main__':
    import hashlib,importlib.metadata as md,platform
    assert not guard()
    print(sys.version,platform.platform())
    for pkg in ('numpy','scipy','laspy','lazrs','torch'):print(pkg,md.version(pkg))
    assert zip_path.stat().st_size==959582634
    # Hash the opaque archive. Only the whitelisted train members are opened.
    with zip_path.open('rb') as f:h=hashlib.file_digest(f,'md5').hexdigest()
    assert h=='cb5f0fae16ed0824f964c35e7c91cd70',h
    with zip_path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    print('v2 archive',h,sha)
    Path('input.sha256').write_text(sha+'  '+str(zip_path)+'\n')
    for v in views:path('sample',v).parent.mkdir(exist_ok=True)
    batch(generate,ids,workers=6)
    print('views',len(ids),views)
