"""Fit the safeguard on training trees. Test identities are for I/O only."""
import csv, io, zipfile
import numpy as np
import laspy
from nested import sha, source, interpolate
from submission import package
import rescue

def finish(inp,dest,train,test,files,R,T,D,combined,whorl,tops):
    control=dest/'canopy_net_no_v2.zip'
    assert sha(control)=='8ee2181bd5845dfe85390a40060384f6e4d7582149beafdf0c66b43b2560eb72'
    assert set(train)==set(D) and not set(train).intersection(test)
    prior=rescue.fit(train,{k:R[k] for k in train},{k:T[k] for k in train},D)
    results={}
    with zipfile.ZipFile(inp) as z, (dest/'audit.csv').open('x',newline='') as f:
        report=csv.writer(f,lineterminator='\n')
        report.writerow(['tree','source','height_m','profile_m','trace_m','gap_m','good_first12','good_all','control_dbh_m','final_dbh_m','flag','changed','reason'])
        for k in sorted(test):
            r,t,curve=R[k],T[k],combined[k]
            a=None
            # Decode a second time only if the quality gate needs the raw scan.
            model=prior.get(source(k))
            if model is not None:
                support,gap=rescue._quality(r,t)
                if support<model['min_good'] or gap>model['gap']:
                    a=laspy.read(io.BytesIO(z.read(files[k])),laz_backend=laspy.LazBackend.Lazrs).xyz
                    a[:,:2]-=a[:,:2].mean(axis=0)
            pred,info=rescue.apply(a,r,t,list(curve),prior,source(k))
            del a
            pred=[(float(x),float(d)) for x,d in pred]
            assert [x for x,_ in pred]==[x for x,_ in curve]
            assert all(0<=d<2 and np.isfinite(d) for _,d in pred)
            if not info['changed'] or not info['flag'] or source(k)=='NO':
                assert pred==curve
            results[k]=pred
            p=interpolate(r[0],1.3)
            q=2*np.interp(1.3,t[:,0],t[:,1])
            report.writerow([k,source(k),r[2],p,q,abs(p-q),np.mean(t[:12,6]),np.mean(t[:,6]),
                interpolate(curve,1.3),interpolate(pred,1.3),int(info['flag']),int(info['changed']),info['reason']])
    out=dest/'canopy_net_v2.zip'
    package(out,test,whorl,results,tops)
    with zipfile.ZipFile(control) as prev,zipfile.ZipFile(out) as curr:
        assert curr.read('branch_references.csv')==prev.read('branch_references.csv')
        old=prev.read('stem_references.csv').splitlines()
        new=curr.read('stem_references.csv').splitlines()
        assert len(old)==len(new)==1710
        for a,b in zip(old,new):
            assert a.rsplit(b',',1)[0]==b.rsplit(b',',1)[0]
