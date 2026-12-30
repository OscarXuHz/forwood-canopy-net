"""Expected tree F1 on the centimetre lattice. K's objective is preserved."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
import expected as k
import method_j as j

METHODS=('C','J','S','P','E','JK','JF','JD','ED','ND','BD','M')

def mass(q):
    def blur(a):
        return np.convolve(a,np.ones(11),'same')
    rate=(q+1.e-6)/11
    den=blur(np.ones_like(q))
    for _ in range(24):
        rate*=blur(q/np.maximum(blur(rate),1.e-10))/den
        rate=gaussian_filter1d(rate,.42,mode='nearest')
    return np.maximum(rate,1.e-12)

def law11(q,m):
    cdf=np.r_[0.,np.cumsum(mass(q))]
    n=len(q)
    i=np.arange(n)
    left,right=cdf[(i-5).clip(0,n)],cdf[(i+6).clip(0,n)]
    law=[]
    for top in m['tops']:
        t=cdf[min(n,round(top*(n-1)+30)+1)]
        for factor in (.88,1.,1.12):
            w=max(1.,float(t*m['corr11']*factor))
            law.append((np.minimum(left/t,1.)*w,np.minimum(right/t,1.)*w,w))
    return law

def discrete(q,m):
    law=law11(q,m)
    # k.maximize consults z only for interval spacing. 9.5 original cells < 10.
    surrogate=np.arange(len(q))*(.10/10.5)
    prev=k.predecessors(surrogate)
    assert np.array_equal(prev,np.maximum(0,np.arange(len(q))-10))
    chosen,note=k.maximize(surrogate,law,False)
    assert (np.diff(chosen)>=11).all()
    return chosen,note,law,prev

def gains(law):
    # For a fixed phase u the number of true points is floor(W) + [u < frac(W)].
    rec,hit,active=np.zeros((3,len(law[0][0])))
    for l,r,w in law:
        edges=np.unique([0.,w%1,1.])
        n=np.floor(w)+(edges[:-1]<w%1)
        rec+=k._integrate(edges,1./n,l,r)
        hit+=np.minimum(1.,r-l)
        active+=np.minimum(1.,w-l)
    return rec/len(law),hit/len(law),active/len(law)

def constrained(law,prev,bd,jj):
    rec,hit,active=gains(law)
    top=k.schedule(rec,prev)
    target=min(float(rec[top].sum()),float(rec[jj].sum())+.015)
    candidates=[bd,jj,top]+[k.schedule(hit-p*active/100,prev) for p in range(31)]
    best,score,which=None,-1,None
    seen=set()
    feasible=0
    for u,s in enumerate(candidates):
        assert np.all(np.diff(s)>=11)
        if tuple(s) in seen or rec[s].sum()<target-1.e-12:
            continue
        seen.add(tuple(s))
        feasible+=1
        value=k.objective(law,s)
        if value>score+1.e-12:
            best,score,which=s,float(value),u
    assert best is not None and rec[best].sum()+1.e-12>=target
    info=dict(expected=score,choice=which,feasible_unique=feasible,
              expected_R_J=float(rec[jj].sum()),target=target,expected_R_BD=float(rec[bd].sum()),
              expected_R_M=float(rec[best].sum()))
    return best,info

def positions(indices):
    return (indices/100.).tolist()

def decide(raw,model,all_methods=True):
    z=raw['z']
    n=int(raw['J_n'])
    jj=j.decode(raw['J'][:n])
    pts={'J':jj}
    meta={}
    p=k.calibrated(z,raw['B'],model['whole'])
    values=dict(p=p,z=z)
    if all_methods:
        pts['C']=k.comb_grid(model['J']['comb']).tolist()
        for name in ['S','P','E']:
            pts[name]=j.decode(raw[name][:n])
        pts['JK'],meta['JK'],q=k.decode(z,raw['J'],model['J'],details=True)
        b,rate=k.intensity(z,q)
        m=model['J']
        free=list(k.scenarios(b,rate,m['corr'],m['tops'],z))
        idx,meta['JF']=k.maximize(z,free,False)
        pts['JF']=positions(idx)
    for name in ('J','E','N','B') if all_methods else ('B',):
        q=k.calibrated(z,raw[name],model[name])
        values['q_'+name]=q
        s,meta[name+'D'],law,prev=discrete(q,model[name])
        pts[name+'D']=positions(s)
    sel,meta['M']=constrained(law,prev,s,np.rint(100*np.array(jj)).astype(int))
    pts['M']=positions(sel)
    values['points']=sel/100.
    if all_methods:
        assert set(pts)==set(METHODS)
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    return values,pts,meta
