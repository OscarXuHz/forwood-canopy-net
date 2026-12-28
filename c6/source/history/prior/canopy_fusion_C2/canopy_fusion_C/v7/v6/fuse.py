"""Read two independent runs, verify all inputs and produce deterministic v6 ZIPs."""
from pathlib import Path
import sys,zipfile,re,csv,io,json
from statistics import median
from control import (setup,read_base,format_rows,digest,valid,source,sha,load_json,
                     np,d,decode,HERE,DATA,EPOCHS,LOCK,V4,RULE,BR,ST)
from metrics import grid
SEEDS=(5027,6027,7027,8027)
ROUTES=('curve','cylinder','views')
RUNS=('a','b')
NAME='canopy_whorl_v6.zip'

def paths():
    return {f'{run}/pred/s{s}.npz' for run in RUNS for s in SEEDS}

def inspect(folder,external):
    assert folder.is_dir() and not folder.is_symlink()
    expected=paths()
    for run in RUNS:
        assert not (folder/run).is_symlink() and not (folder/run/'pred').is_symlink()
    assert {str(p.relative_to(folder)) for run in RUNS for p in (folder/run/'pred').iterdir()}==expected
    fingerprints={}
    for rel in sorted(expected):
        p=folder/rel
        assert p.is_file() and not p.is_symlink()
        fingerprints[rel]=sha(p)
    if external:
        marker=folder/'FULL_READY.sha256'
        assert not marker.is_symlink() and marker.is_file()
        raw=marker.read_bytes()
        rows={}
        for line in raw.decode().splitlines():
            m=re.fullmatch(r'([a-f0-9]{64})\s+\*?(?:\./)?([ab]/pred/s[0-9]+\.npz)',line)
            assert m and m[2] in expected and m[2] not in rows,line
            rows[m[2]]=m[1]
        assert rows==fingerprints,folder
        fingerprints['FULL_READY.sha256']=digest(raw)
    return fingerprints

def paired(root,ids):
    # Cylinder stores model tensor hashes. Other routes save the actual state arrays.
    schedules=load_json(HERE/'epochs.json')
    for name in ROUTES:
        folder=root/name
        for run in RUNS:
            r=load_json(folder/run/('run.json' if name=='curve' else 'receipt.json'))
            assert r['epochs']=={str(s):median(schedules[name][str(s)]) for s in SEEDS}
        if name=='cylinder':
            a,b=[load_json(folder/run/'receipt.json') for run in RUNS]
            assert a==b and set(a['models'])==set(map(str,SEEDS)) and a['dataset']==DATA
            assert all(re.fullmatch('[0-9a-f]{64}',v) for v in a['models'].values())
        for s in SEEDS:
            for part in (('pred',) if name=='cylinder' else ('pred','models')):
                pa,pb=[folder/run/part/f's{s}.npz' for run in RUNS]
                with np.load(pa,allow_pickle=False) as x,np.load(pb,allow_pickle=False) as y:
                    assert x.files and sorted(x.files)==sorted(y.files) and len(x.files)==len(set(x.files))
                    if part=='pred':assert sorted(x.files)==ids
                    for k in x.files:
                        a,b=x[k],y[k]
                        assert a.dtype==b.dtype and np.isfinite(a).all() and np.array_equal(a,b),(name,part,s,k)

def check_csv(br,st,rows,R):
    assert br.startswith(b'TreeID,Z,whorl_number\n') and st.startswith(b'TreeID,Z,D\n')
    no=lambda lines:[t for t in lines if t.startswith(b'plot')]
    assert no(br.splitlines(keepends=True))==[line for k in sorted(rows) if source(k)=='NO' for line in rows[k]]
    for raw in (br,st):
        heights={k:[] for k in rows}
        for r in csv.DictReader(io.StringIO(raw.decode())):
            k=r['TreeID']
            h=float(r['Z'])
            assert np.isfinite(h) and h>=0 and (not heights[k] or h>heights[k][-1])
            heights[k].append(h)
            if raw is br:assert int(r['whorl_number'])==len(heights[k])
            else:assert 0<=float(r['D'])<2
        assert all(heights.values())
        if raw is st:
            assert all(v==grid(v[-1]) and v[-1]>=R[k][2] for k,v in heights.items())
    return digest(b''.join(no(br.splitlines(keepends=True))))

def build(run,root,work,base):
    rows,stem=read_base(base)
    ids=sorted(rows)
    out=work/run
    control=load_json(out/'control.json')
    assert (control['dataset'],control['lock'],control['v4'],control['params'],control['epochs'])==(DATA,LOCK,V4,RULE,EPOCHS)
    assert sha(out/'control.npz')==control['control']
    arr=d.read(out/'control.npz')
    R={k:(arr[k+'_stem'],arr[k+'_counts'],float(arr[k+'_h']),float(arr[k+'_q'])) for k in ids}
    raw={}
    for route in ROUTES:
        for s in SEEDS:
            q=d.read(root/route/run/'pred'/f's{s}.npz')
            assert sorted(q)==ids
            for k in ids:valid(q[k],k,R)
            raw[route,s]=q
    lines=[b'TreeID,Z,whorl_number\n']
    count={s:0 for s in ('FI','SE','NO')}
    changed=dict(FI=0,SE=0,NO=0)
    probs={}
    for k in ids:
        src=source(k)
        if src=='NO':
            result=rows[k]
        else:
            old=arr[k+'_old']
            valid(old,k,R)
            assert format_rows(k,decode(k,old,RULE[src],R))==rows[k]
            c,a,v=[np.mean([raw[r,s][k] for s in SEEDS],axis=0,dtype=np.float64) for r in ROUTES]
            p=.5*old.astype('float64')+(c+a+v)/6
            valid(p,k,R)
            probs[k]=p
            result=format_rows(k,decode(k,p,RULE[src],R))
        lines.extend(result)
        changed[src]+=int(rows[k]!=result)
        count[src]+=len(result)
    br=b''.join(lines)
    no=check_csv(br,stem,rows,R)
    path=out/NAME
    with zipfile.ZipFile(path,'x') as z:
        for name,rawbytes in ((BR,br),(ST,stem)):
            z.writestr(zipfile.ZipInfo(name),rawbytes,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==[BR,ST] and z.testzip() is None
        assert z.read(BR)==br and z.read(ST)==stem
    d.pack(out/'probabilities.npz',**probs)
    return dict(zip_sha256=sha(path),stem_sha256=digest(stem),norway_sha256=no,branches_sha256=digest(br),
                trees=len(ids),branch_rows=len(lines)-1,branches_by_source=count,changed_trees=changed,
                stem_rows=1709,control=control['control'],probabilities=sha(out/'probabilities.npz'))

def main(base,root,work,external):
    setup()
    assert work.is_dir() and not (work/NAME).exists()
    assert all(not (work/run/NAME).exists() for run in RUNS)
    rows,_=read_base(base)
    pins={n:inspect(root/n,external) for n in ROUTES}
    paired(root,sorted(rows))
    assert sha(work/'a/control.json')==sha(work/'b/control.json')
    print('Verified 24 prediction archives, 12 matching model pairs and epochs',flush=True)
    reports=[build(run,root,work,base) for run in RUNS]
    assert reports[0]==reports[1]
    assert pins=={n:inspect(root/n,external) for n in ROUTES}
    assert (work/'a'/NAME).read_bytes()==(work/'b'/NAME).read_bytes()
    with (work/NAME).open('xb') as fp:fp.write((work/'a'/NAME).read_bytes())
    assert sha(work/NAME)==reports[0]['zip_sha256']
    d.save(work/'receipt.json',dict(replicas=reports,inputs=pins,official=DATA,epochs=EPOCHS,old_lock=LOCK,v4=V4,rules=RULE))
    print(json.dumps(reports[0],sort_keys=True))
if __name__=='__main__':
    assert len(sys.argv)==5 and sys.argv[4] in ('verified','rebuild')
    main(*(Path(p).resolve() for p in sys.argv[1:4]),sys.argv[4]=='verified')
