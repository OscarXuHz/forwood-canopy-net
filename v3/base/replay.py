"""Rebuild baseline, Norway control and robust submission from official v2."""
import csv,io,os,platform,resource,sys,time,zipfile,zlib
from pathlib import Path
from importlib.metadata import version
from nested import (np,here,sha,check_sources,train_data,validate,blind_feature,blind,
                    source,interpolate,grid,write,no,profile,trace,infer,SimpleNamespace)
from branches import train_predict
from submission import package
import laspy
NAME='canopy_net_no_v2.zip'
def info(start,stage):
    print(stage,round(time.monotonic()-start,3),resource.getrusage(0).ru_maxrss,flush=True)
def reproduce(inp,dest):
    assert __debug__ and platform.python_version()=='3.12.3' and platform.machine()=='x86_64'
    assert all(os.environ.get(v)=='1' for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('PYTHONHASHSEED')=='2026'
    start=time.monotonic()
    dest.mkdir(exist_ok=False)
    ref=check_sources()
    assert sha(inp)==ref['input_sha256']
    deps={k:version(k) for k in ref['dependencies']}
    assert deps==ref['dependencies']
    info(start,'input verified')
    with zipfile.ZipFile(inp) as z:
        # Only train members used up to the pre-specified gate.
        R,T,F,D=train_data(z)
        info(start,'training features')
        report=validate(R,T,F,D)
        write(dest/'validation.json',report)
        assert report['pass']
        weight=report['deployment']['w']
        info(start,'gate passed')
        files={Path(n).stem:n for n in z.namelist() if '/test/laz/' in n and n.endswith('.laz')}
        test=sorted(files);train=sorted(D)
        assert len(test)==64 and len(no(test))==7 and not set(test)&set(train)
        for k in test:
            a=laspy.read(io.BytesIO(z.read(files[k])),laz_backend=laspy.LazBackend.Lazrs).xyz
            a[:,:2]-=a[:,:2].mean(axis=0)
            R[k]=profile(a);T[k]=trace(a,R[k][2],source(k)=='NO')
            del a
            if source(k)=='NO':F[k]=blind_feature(z,k,'test')
    info(start,'inference features')
    data=SimpleNamespace(branches={},stems=D)
    with zipfile.ZipFile(inp) as z:
        n,=[n for n in z.namelist() if n.endswith('/train/branch_references.csv')]
        for row in csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))):
            data.branches.setdefault(row['TreeID'],[]).append(float(row['Z']))
    assert sorted(data.branches)==train
    for heights in data.branches.values():heights.sort()
    stem=infer(data,R,T,train,test)
    whorl=train_predict(R,data,test)
    tops={k:R[k][2] for k in test}
    base=dest/'baseline_check.zip'
    package(base,test,whorl,stem,tops)
    assert sha(base)==ref['output_sha256']
    info(start,'baseline matched')
    b=blind(no(train),no(test),F,{k:D[k] for k in no(train)})
    combined=stem.copy()
    for k in no(test):
        combined[k]=[(h,(1-weight)*d+weight*interpolate(b[k],h)) for h,d in stem[k]]
        assert all(np.isfinite(d) and 0<=d<=1 for h,d in combined[k])
    out=dest/NAME
    package(out,test,whorl,combined,tops)
    with zipfile.ZipFile(base) as old,zipfile.ZipFile(out) as new:
        assert old.read('branch_references.csv')==new.read('branch_references.csv')
        prev=old.read('stem_references.csv').splitlines()
        curr=new.read('stem_references.csv').splitlines()
        assert len(prev)==len(curr)==1710
        changed=set();num=0
        for u,v in zip(prev,curr):
            assert u.rsplit(b',',1)[0]==v.rsplit(b',',1)[0]
            if u!=v:
                changed.add(u.split(b',')[0].decode());num+=1
        assert sorted(changed)==no(test)
    from finalize import finish
    finish(inp,dest,train,test,files,R,T,D,combined,whorl,tops)
    files={str(p.relative_to(here)):sha(p) for p in sorted(here.rglob('*')) if p.is_file() and p.suffix in ['.py','.md','.txt','.json']}
    write(dest/'receipt.json',dict(source_sha256=files,archive_sha256=sha(inp),baseline_sha256=sha(base),
              norway_control_sha256=sha(out),zip_sha256=sha(dest/'canopy_net_v2.zip'),audit_sha256=sha(dest/'audit.csv'),validation_sha256=sha(dest/'validation.json'),python=platform.python_version(),
              deps=deps,zlib=zlib.ZLIB_RUNTIME_VERSION,weight=weight,changed_trees=len(changed),changed_rows=num))
    info(start,'complete')
if __name__=='__main__':reproduce(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
