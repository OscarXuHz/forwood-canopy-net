from train import *
from statistics import mean
from itertools import product
import math
def comb(train):
    grid=[(start+ph,step) for start in [.6,1.,1.4,2.,3.,4.,5.,6.,7.,8.,9.,10.] for step in [.10,.11,.12,.14,.16,.18,.20,.25,.30,.35,.40,.45,.50] for ph in [0,.025,.05,.075]]
    def key(ab):
        p=np.arange(ab[0],50,ab[1]).round(5).tolist()
        return mean(f1(v,p) for v in train.values())
    pair=max(grid,key=key)
    return pair,np.arange(pair[0],50,pair[1]).round(5).tolist()
def decode(k,p,m,R):
    z=B.decode(sample(k,R),p,SimpleNamespace(**m))
    z=[float(f'{v:.6f}') for v in z]
    assert z and all(math.isfinite(v) and v>=0 for v in z) and z==sorted(set(z))
    return z
def fit_rule(R,D,models,slots,rnd):
    assert set(D)==set(sum(slots,[])) and len(D)==len(sum(slots,[]))
    if rnd==1:
        vals={}
        for seed in seeds:
            perf={k:f1(D[k],decode(k,models[j,seed][1][k],models[j,seed][0],R)) for j,slot in enumerate(slots) for k in slot}
            vals[seed]=mean(mean(perf[k] for k in D if source(k)==s) for s in SOURCES)
        return dict(seed=max(seeds,key=vals.get),scores=vals)
    params={}
    pairs=sorted(product([i/100 for i in range(20,61,5)],[.12,.14,.16,.18,.20]),key=lambda x:(round(abs(x[0]-.4)+abs(x[1]-.14),6),x))
    for s in ['FI','SE']:
        ids=sorted(k for k in D if source(k)==s)
        P={k:np.mean([models[j,seed][1][k] for seed in seeds],axis=0) for j,slot in enumerate(slots) for k in slot if source(k)==s}
        samples={k:sample(k,R) for k in ids}
        def metric(x):
            param=SimpleNamespace(prob_threshold=x[0],min_distance_m=x[1])
            return mean(f1(D[k],[round(float(v),6) for v in B.decode(samples[k],P[k],param)]) for k in ids)
        q=max(pairs,key=metric)
        params[s]=dict(prob_threshold=q[0],min_distance_m=q[1])
    return params
def predict(k,R,M,rule,rnd):
    if rnd==1:return decode(k,M[0,rule['seed']][1][k],M[0,rule['seed']][0],R)
    if source(k)=='NO':return decode(k,M[0,2026][1][k],M[0,2026][0],R)
    return decode(k,np.mean([v[1][k] for v in M.values()],axis=0),rule[source(k)],R)
def evalrows(rows,key):
    out={}
    for s in SOURCES:
        x=[r for r in rows if r['source']==s]
        a,b=[mean(r[t] for r in x) for t in (key,'comb')]
        out[s]=dict(n=len(x),F1=a,comb=b,Skill=(a-b)/(1-b))
    out['macro']=mean(out[s]['Skill'] for s in SOURCES)
    return out
def verdict(rows,ref):
    groups=sorted(set(r['group'] for r in rows))
    assert len(groups)==27
    def delta(x):return evalrows(x,'new')['macro']-evalrows(x,ref)['macro']
    folds=[delta([r for r in rows if r['fold']==f]) for f in range(5)]
    leave={g:delta([r for r in rows if r['group']!=g]) for g in groups}
    bygroup={g:mean(r['new']-r[ref] for r in rows if r['group']==g) for g in groups}
    assert all(r['new']==r[ref] for r in rows if r['source']=='NO')
    wins=sum(x>1e-12 for x in bygroup.values())
    stable=all(evalrows(rows,'new')[s]['F1']>=evalrows(rows,ref)[s]['F1'] for s in ['FI','SE'])
    ok=delta(rows)>=.005 and stable and sum(x>1e-12 for x in folds)>=4 and wins>=8 and min(leave.values())>0
    return dict(delta=delta(rows),folds=folds,without_group=leave,groups=bygroup,wins=wins,passed=ok)
def run(root,rnd):
    env()
    R,D,h=load()
    rows=[];rules=[];pred={};comb_params=[]
    for f,v in enumerate(manifest['outer']):
        train=sorted(set(D)-set(v)); separate(train,v)
        slots=manifest['inner'][f]
        def read(j,seed):
            with np.load(root/f'{f}_{j}_{seed}.npz',allow_pickle=False) as a:
                meta=json.loads(str(a['meta']))
                assert meta['outer']==sorted(v) and meta['labels']==h and meta['j']==j and meta['f']==f and meta['seed']==seed
                assert sorted(meta['sub']+meta['iv'])==train
                if j>=0:
                    assert meta['iv']==sorted(slots[j])
                    separate(meta['sub'],meta['iv'])
                p={k:a[k] for k in a.files if k!='meta'}
                assert sorted(p)==sorted(v+([] if j<0 else slots[j]))
            return meta,p
        M={(j,s):read(j,s) for j in range(4) for s in seeds}
        orig=read(-1,2026)
        inner={k:D[k] for k in train}
        rule=fit_rule(R,inner,M,slots,rnd)
        rules.append(rule)
        C={s:comb({k:inner[k] for k in train if source(k)==s}) for s in SOURCES}
        comb_params.append({s:C[s][0] for s in SOURCES})
        for k in sorted(v):
            o={'v2':decode(k,orig[1][k],orig[0],R),'new':predict(k,R,M,rule,rnd)}
            for seed in seeds:o[str(seed)]=decode(k,M[0,seed][1][k],M[0,seed][0],R)
            if source(k)=='NO':assert all(z==o['v2'] for z in o.values())
            pred[k]=o
            rows.append(dict(key=k,source=source(k),group=group(k),fold=f,comb=f1(D[k],C[source(k)][1]),**{m:f1(D[k],z) for m,z in o.items()}))
    assert sorted(pred)==sorted(D) and len(rows)==189
    scores={m:evalrows(rows,m) for m in o}
    checks={m:verdict(rows,m) for m in ['v2','2026']}
    res=dict(scores=scores,checks=checks,passed=all(x['passed'] for x in checks.values()),rules=rules,comb_params=comb_params,rows=rows,pred=pred)
    print(json.dumps(scores),res['passed'])
    target=root/f'round{rnd}.json'
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(res,sort_keys=True,allow_nan=False))
    tmp.replace(target)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
