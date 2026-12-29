"""Implement the single frozen blend and verify every exported row. No scoring."""
import csv,io,math,zipfile
import numpy as np
from collections import Counter
from pathlib import Path
from support import QUERY,source,sha,digest,save,guard,fingerprint
from members import B,D,parent,audit,get,data,C8,TRAIN
from assemble import package

NAMES=('D','S1','S2','S3','X2','C')
BRANCH={'FI':'W2','NO':'BD','SE':'V2'}

def mix(row):
    d,a,b,c,x,v=map(float,row)
    return math.fsum([.5*d,.1*a,.1*b,.1*c,.1*x,.1*v])

def verify_csv(blob,tables,events):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        assert z.namelist()==[B,D] and not z.testzip() and not z.comment
        for item in z.infolist():
            assert item.date_time==(1980,1,1,0,0,0) and item.compress_type==zipfile.ZIP_DEFLATED
        a,b=z.read(B),z.read(D)
    for payload,header in [(a,['TreeID','Z','whorl_number']),(b,['TreeID','Z','D'])]:
        rows=iter(csv.reader(io.StringIO(payload.decode('ascii'))))
        assert next(rows)==header
        for t in QUERY:
            if header[-1]=='D':
                for h,row in tables[t]:
                    name,height,value=next(rows)
                    assert name==t and height==format(h,'.6f') and float(height)==h
                    expect=math.fsum(w*float(v) for w,v in zip((.5,.1,.1,.1,.1,.1),row,strict=True))
                    assert value==format(expect,'.7f') and 0<=float(value)<2
            else:
                for i,h in enumerate(events[t],1):
                    name,height,value=next(rows)
                    assert name==t and height==format(h,'.6f') and float(height)==h and value==str(i)
        assert next(rows,None) is None
    return {n:{'sha256':sha(v),'bytes':len(v),'rows':v.count(b'\n')-1} for n,v in ((B,a),(D,b))}

def main():
    guard()
    base,old=parent()
    counts=Counter()
    nstems=Counter()
    nwhorls=Counter()
    changed=Counter()
    rows={}
    tables={}
    events={}
    no_original=[]
    no_after=[]
    whorls=[b'TreeID,Z,whorl_number\n']
    stems=[b'TreeID,Z,D\n']
    members={k:list(stems) for k in NAMES}
    for t in QUERY:
        s=source(t)
        counts[s]+=1
        z,d=base[t].T
        H=audit()[t]['top']
        assert np.array_equal(z,np.r_[.6,1.3,np.arange(2.,math.ceil(H)+3.)])
        a,b,x,r=[get(k,t) for k in ('s1s3','s2','x2c','whorl')]
        for obj in (a,b,x):assert np.array_equal(z,obj['z'])
        assert a['S1_folds'].shape==b['S2_folds'].shape==(5,len(z))
        assert np.array_equal(a['S1'],[math.fsum(row)/5 for row in a['S1_folds'].T])
        assert np.array_equal(b['S2'],np.mean(b['S2_folds'],axis=0,dtype='d'))
        assert np.array_equal(b['original_grid'][:len(z)],z)
        if s!='FI':assert np.array_equal(x['X2'],d)
        y=np.column_stack((d,a['S1'],b['S2'],a['S3'],x['X2'],x['C']))
        assert np.isfinite(y).all() and (y>=0).all() and (y<2).all()
        tables[t]=list(zip(z,y,strict=True))
        nstems[s]+=len(z)
        for h,row in tables[t]:
            line=f'{t},{h:.6f},{mix(row):.7f}\n'.encode('ascii')
            stems.append(line)
            changed[s]+=int(line!=f'{t},{h:.6f},{row[0]:.7f}\n'.encode('ascii'))
            for name,value in zip(NAMES,row,strict=True):
                members[name].append(f'{t},{h:.7f},{value:.7f}\n'.encode('ascii'))
        points=r['points']
        assert np.array_equal(r['z'],np.arange(math.ceil(H*100)+1)/100)
        assert len(r['p'])==len(r['z']) and np.all((r['p']>=0)&(r['p']<=1))
        assert len(points) and np.all(np.diff(points)>0) and 0<=points[0]<=points[-1]<=H+.010001
        lines=[f'{t},{h:.6f},{i}\n'.encode('ascii') for i,h in enumerate(points,1)]
        if s=='NO':
            assert lines==old[t] and np.array_equal(r['p'],data('NO',t)['q_B'])
            no_original.extend(old[t])
            no_after.extend(lines)
            whorls.extend(old[t])
        else:whorls.extend(lines)
        events[t]=points
        nwhorls[s]+=len(lines)
        rows[t]=dict(source=s,method=BRANCH[s],grid=len(z),cm=len(r['p']),points=len(lines),
                     top=H,highest=float(z[-1]),input=audit()[t]['input'],
                     branch_changed=lines!=old[t],stem_sha256=sha(y.tobytes()),
                     probability_sha256=sha(r['p'].tobytes()),points_sha256=sha(b''.join(lines)))
    assert len(rows)==64 and counts=={'FI':45,'NO':7,'SE':12}
    assert nstems=={'FI':1278,'NO':211,'SE':220},nstems
    assert no_original==no_after and len(no_after)==nwhorls['NO']
    parts={n:sha(b''.join(lines)) for n,lines in members.items()}
    assert parts['C']=='7d8880e2b7e796582a848b6e3e2cd767d0337dd5457b59746c891a8841bdef8b',parts['C']
    blob=package(b''.join(whorls),b''.join(stems))
    checks=verify_csv(blob,tables,events)
    assert checks[D]['rows']==1709
    summary=dict(candidate=sha(blob),bytes=len(blob),tables=checks,roster=fingerprint(QUERY),
          trees=dict(counts),stem_rows=dict(nstems),whorl_rows=dict(nwhorls),
          changed_stem_rows=dict(changed),changed_whorl_trees={s:sum(int(r['branch_changed']) for r in rows.values()
          if r['source']==s) for s in BRANCH},NO_BD_before=sha(b''.join(no_original)),
          NO_BD_after=sha(b''.join(no_after)),members_at_seven_places=parts,
          C8=C8,C8_TRAINED=TRAIN,C8_REPLICA=digest('REPLICA.sha256'),FI_X1_comparisons=counts['FI'],
          s1_s2_folds=5,s2_seeds_per_fold=3,stem_input_order=NAMES,whorl=BRANCH)
    save('../checks/trees.json',rows)
    save('../checks/summary.json',summary)
    with Path('../canopy_fusion_M29.zip').open('xb') as f:f.write(blob)
    print('M29',sha(blob),'rows',checks[B]['rows'],checks[D]['rows'],flush=True)
if __name__=='__main__':main()
