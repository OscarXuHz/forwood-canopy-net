"""Two deterministic fits with one fixed query stage."""
import sys,os,signal,shutil,json,hashlib,datetime,subprocess,fcntl,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
base=Path(__file__).resolve().parent
def hashfile(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp(*args):print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),*args,flush=True)
def idle(cpus):
    def counters():
        return {a[0]:int(a[4]) for l in Path('/proc/stat').read_text().splitlines() if (a:=l.split()) and a[0] in ['cpu'+str(i) for i in cpus]}
    for _ in range(10):
        a=counters();time.sleep(2);b=counters()
        if len(a)==len(cpus) and min((b[k]-a[k])/os.sysconf('SC_CLK_TCK') for k in a)>1.65:return
        time.sleep(3)
    raise RuntimeError('allocated CPUs not idle')
def execute(core,sec,mode,*args):
    assert shutil.disk_usage(out).free>86_000_000_000
    cmd=['taskset','-c',str(core),sys.executable,'-Bu',str(base/'deploy.py'),mode,str(out),*map(str,args)]
    logfile=out/('fit-'+args[0]+'-'+args[1]+'.log' if mode=='fit' else mode+'.log')
    with logfile.open('ab') as fp:
        p=subprocess.Popen(cmd,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=p.wait(timeout=sec)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait();rc=124
    stamp(core,mode,*args,rc)
    return rc
def train(run,jobs,i):
    for attempt in range(2):
        for name in jobs:
            path=out/run/(name+'.npz')
            done=path.with_suffix('.ok')
            if done.exists() and path.exists() and hashfile(path)==done.read_text():continue
            rc=execute(cpus[i],500,'fit',run,name)
            if rc==0:done.write_text(hashfile(path))
def main():
    assert __debug__ and len(cpus)==2 and os.sched_getaffinity(0)==set(cpus)
    assert not out.is_relative_to(base)
    out.mkdir(exist_ok=True)
    with (out/'lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        idle(cpus)
        check=json.loads((base/'validation.json').read_text())
        assert check['choice']=='2' and check['2']['passed']
        assert hashfile(v2)=='0e00c062a3518464adeb5853396943fc36cba23f78552f8c5d9582a5e4c9ca0d'
        assert hashfile(inp)=='e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461'
        manifest={str(p.relative_to(base)):hashfile(p) for p in sorted(base.rglob('*')) if p.is_file()}
        frozen=out/'code.json'
        if frozen.exists():assert json.loads(frozen.read_text())==manifest
        else:frozen.write_text(json.dumps(manifest,sort_keys=True))
        (out/'features').mkdir(exist_ok=True)
        if not (out/'train.json').exists():assert execute(cpus[0],1200,'prepare',inp)==0
        jobs=[f'{j}_{s}' for j in range(5) for s in (2026,3026,4026)]
        for run in ('a','b'):
            (out/run).mkdir(exist_ok=True)
            with ThreadPoolExecutor(2) as pool:
                futures=[pool.submit(train,run,jobs[i::2],i) for i in range(2)]
                for f in futures:f.result()
            assert all((out/run/(n+'.ok')).read_text()==hashfile(out/run/(n+'.npz')) for n in jobs)
            assert execute(cpus[0],600,'freeze',run)==0
        assert hashfile(out/'a/lock.json')==hashfile(out/'b/lock.json')
        if not (out/'receipt.json').exists():assert execute(cpus[0],900,'deploy',inp,v2)==0
        assert hashfile(out/'canopy_whorl_night.zip')==json.loads((out/'receipt.json').read_text())['zip_sha256']
        stamp('DONE',hashfile(out/'receipt.json'))
if __name__=='__main__':
    inp,out,v2=[Path(x).resolve() for x in sys.argv[1:4]]
    cpus=sorted(os.sched_getaffinity(0))
    main()
