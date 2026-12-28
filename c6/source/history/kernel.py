"""C5 numerical contract. No data loading, fitting, tuning, or table-dependent weights."""
import math
from statistics import mean
from collections import defaultdict
import numpy as np
from metrics import source,interpolate,f1,SOURCES
FAMILIES={'FI':{'Point':.125,'Field':.125},'SE':{'Point':.125,'Field':.125},'NO':{'Norway':.25}}
def check_p(v,n):
    a=np.asarray(v,dtype=np.float64)
    if a.shape!=(n,) or n<1 or not np.isfinite(a).all() or not ((0<=a)&(a<=1)).all():
        raise ValueError('Invalid or unaligned probability vector')
    return a
def check_z(z,n):
    if not np.array_equal(np.asarray(z),np.arange(n)/100):raise ValueError('Unexpected grid')
def align_j(v,n):
    p=check_p(v,len(v))
    if len(v)==n:return p
    if len(v)+1!=n:raise ValueError('J extension exceeds original grid convention')
    return np.r_[p,0.]
def fuse(old,parts,region):
    w=FAMILIES[region]
    if not set(parts)<=set(w):raise ValueError('Inapplicable branch component')
    old=check_p(old,len(old))
    if not parts:return old.copy()
    result=(1.-sum(w[k] for k in parts))*old
    for k,frac in w.items():
        if k in parts:result+=frac*check_p(parts[k],len(old))
    return check_p(result,len(old))
def pair(old,v):
    return .75*check_p(old,len(old))+.25*check_p(v,len(old))
def check_points(seq):
    p=list(seq)
    if not p or not all(math.isfinite(x) and x>=0 for x in p) or p!=sorted(set(p)):
        raise ValueError('Illegal point list')
    return p
def profile(a):
    seq=[(float(h),float(v)) for h,v in a]
    if not seq or any(h<0 or not math.isfinite(h) or v<0 or not math.isfinite(v) for h,v in seq):
        raise ValueError('Invalid profile')
    if any(t[0]>=u[0] for t,u in zip(seq,seq[1:])):raise ValueError('Non-increasing profile')
    return seq
def stem_rows(region,base,upper=None,target=None):
    u=profile(upper) if upper else []
    t=profile(target) if target else []
    for h,d in profile(base):
        a=interpolate(u,h) if u and h>=15 and region=='FI' else None
        b=interpolate(t,h) if t else None
        x=d if a is None else a
        y=d if b is None else b
        v=d if x==d and y==d else .8*d+.1*x+.1*y
        yield dict(z=h,C4=d,Upper=x,Target=y,C5_raw=v,has_upper=int(a is not None),has_target=int(b is not None))
def stats(a,task,name='C5_raw'):
    if not a:raise ValueError('Empty cell')
    out=dict(n=len(a),trees=len({r['tree'] for r in a}))
    if task=='stem':
        for tag,col in [('base','C4'),('trial',name)]:
            v=[(r[col]-r['ref'])*1000 for r in a]
            out[tag+'_ss']=math.fsum(y*y for y in v)
            out[tag]=math.sqrt(out[tag+'_ss']/len(v))
            out[tag+'_bias']=mean(v)
        out.update(gain=out['base']-out['trial'],gain_ss=out['base_ss']-out['trial_ss'])
    else:
        c=mean(r['comb'] for r in a)
        b=mean(r['C4'] for r in a);t=mean(r[name] for r in a)
        out.update(comb=c,base=b,trial=t,gain=mean(r[name]-r['C4'] for r in a),
                   base_skill=(b-c)/(1-c) if c<1 else None,trial_skill=(t-c)/(1-c) if c<1 else None)
    return out
def by(a,col):
    entries=defaultdict(list)
    for r in a:entries[r[col]].append(r)
    return sorted(entries.items())
def resample(groups,task):
    rng=np.random.default_rng(12272026)
    draws=[]
    for s in SOURCES:
        q=[r for r in groups if r['source']==s]
        if not q:continue
        v=[[r['n'],r['base_ss'],r['trial_ss']] if task=='stem' else [r['n'],r['n']*r['gain']] for r in q]
        draws.append(np.asarray(v)[rng.integers(len(q),size=(20000,len(q)))].sum(1))
    v=np.sum(draws,axis=0)
    a=(np.sqrt(v[:,1]/v[:,0])-np.sqrt(v[:,2]/v[:,0])) if task=='stem' else v[:,1]/v[:,0]
    return dict(seed=12272026,resamples=20000,interval=np.quantile(a,[.025,.5,.975]).tolist(),p_positive=float(np.mean(a>0)))
def gate(a,task):
    overall=stats(a,task)
    folds=[dict(fold=f,**stats(q,task)) for f,q in by(a,'fold')]
    assert [r['fold'] for r in folds]==list(range(5))
    groups=[]
    for g,q in by(a,'group'):
        assert len({r['source'] for r in q})==len({r['fold'] for r in q})==1
        other=stats([r for r in a if r['group']!=g],task)
        groups.append(dict(group=g,source=q[0]['source'],fold=q[0]['fold'],**stats(q,task),
                         remaining_n=other['n'],remaining_base=other['base'],remaining_trial=other['trial'],remaining_gain=other['gain']))
    best=max(groups,key=lambda v:v['gain'])
    worst=min(groups,key=lambda v:v['gain'])
    deletion=min(groups,key=lambda v:v['remaining_gain'])
    up=sum(q['gain']>0 for q in groups);positive=sum(q['gain']>0 for q in folds)
    tests=dict(gain=overall['gain']>=(.10 if task=='stem' else .003),folds=positive>=3,
               groups=2*up>=len(groups),delete=deletion['remaining_gain']>0)
    if task=='stem':
        gains={s:stats(z,task)['gain'] for s,z in by(a,'source')}
        assert set(gains)==set(SOURCES)
        tests.update({s:v>=-.15 for s,v in gains.items()})
        big=max(groups,key=lambda v:v['gain_ss'])
        overall.update(source_gains=gains,top_ss=big['group'],after_top_ss=big['remaining_gain'])
    overall.update(groups=len(groups),up_groups=up,up_folds=positive,best=best['group'],after_best=best['remaining_gain'],
                   worst=worst['group'],min_delete=deletion['remaining_gain'],min_delete_group=deletion['group'],
                   tests=tests,adopt=all(tests.values()),**resample(groups,task))
    return overall,groups,folds
