"""Immutable split interface and resource guard. No labels."""
import json, os, shutil, fcntl, time, sys
from pathlib import Path
from metrics import source
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp

F=json.loads(Path(__file__).with_name('folds.json').read_text())
srcs=('FI','SE')
ids=sorted(k for k in F['groups'] if source(k) in srcs)
outer=[[k for k in a if k in ids] for a in F['outer']]
inner=[[[k for k in a if k in ids] for a in b] for b in F['inner']]
which={k:o for o,a in enumerate(outer) for k in a}
assert sorted(sum(outer,[]))==ids and len(outer)==5
for o in range(5):
    assert inner[o]==outer[:o]+outer[o+1:]
    assert {F['groups'][k] for k in outer[o]}.isdisjoint({F['groups'][k] for k in ids if which[k]!=o})
holds=[(i,) for i in range(5)]+list(combinations(range(5),2))
def key(h):return ''.join(map(str,sorted(h)))
def members(h):return [k for k in ids if which[k] not in h],[k for k in ids if which[k] in h]
def design():
    return {key(h):dict(train=members(h)[0],predict=members(h)[1],held_folds=h) for h in holds}
zip_path=Path(os.environ['DATASET'])
train_prefix='ST_WhorlDetection_StemEstimation/train/'
def guard():
    if shutil.disk_usage('.').free < int(os.environ.get('RESERVE_GIB',2))*2**30:return 'disk'
    if Path('STOP').exists() or Path('../../STOP').exists():return 'STOP'
    if os.environ['OMP_NUM_THREADS']!='1':raise RuntimeError('threads')
    avail=int(next(q for q in Path('/proc/meminfo').read_text().splitlines() if q.startswith('MemAvailable:')).split()[1])
    if avail < int(os.environ.get('MEM_GIB',1))*2**20:return 'memory'
    return ''
def batch(fn,tasks,workers=8):
    workers=min(workers,len(os.sched_getaffinity(0)))
    tasks=iter(tasks)
    print(time.ctime(),'batch',os.sched_getaffinity(0),shutil.disk_usage('.').free,flush=True)
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as ex:
        busy={}
        while True:
            stop=guard()
            if stop:print(time.ctime(),'stop dispatch',stop,flush=True);sys.exit(42)
            while len(busy)<workers:
                task=next(tasks,None)
                if task is None:break
                if guard():sys.exit(42)
                busy[ex.submit(fn,task)]=task
            if not busy:break
            for f in wait(busy,return_when=FIRST_COMPLETED).done:
                print(time.ctime(),busy.pop(f),f.result(),flush=True)
    print(time.ctime(),'batch finished',flush=True)
