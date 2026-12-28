"""Apply a locked decoder to each of the two verified v6 probability files."""
from pathlib import Path
import csv,hashlib,io,json,sys,zipfile
from decisions import PAIRS,plain
BASE='0be25da87a40ffe95a66a925a76cad94dbda81e9da5d19447c122bc985cfe110'
PROBS='2f65e87f66542d444563cd6be86c726b48cefd2efb29c86010e27f49bdbee1cc'
MODEL='v4/v3/base/joint'
BR,ST='branch_references.csv','stem_references.csv'
V6='canopy_whorl_v6.zip'
V7='canopy_whorl_v7.zip'
def sha(p):
    with Path(p).open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def digest(data):return hashlib.sha256(data).hexdigest()
def load_rule(lock):
    assert sha(lock)==(lock.parent/'decoder.sha256').read_text().split()[0]
    a=json.loads(lock.read_text())
    assert a['rule']=='SE without geometric peaks' and a['oof']=='ce4eb5485208f88ee823a711d18110a3422042c039f1e6af42224b171adc5a75'
    assert a['pairs']==[list(p) for p in PAIRS]
    t=a['pick'];s=t['scores']
    assert len(s)==45 and t['index']==s.index(max(s)) and t['pair']==a['pairs'][t['index']]
    return t['pair']
def rows(br):
    h,*rest=br.splitlines(keepends=True)
    assert h==b'TreeID,Z,whorl_number\n'
    d={}
    for line in rest:
        k=line.split(b',')[0].decode()
        d.setdefault(k,[]).append(line)
    assert len(d)==64 and list(d)==sorted(d)
    return d
def render(v6root,input_dir,dest,lock):
    if not __debug__:raise RuntimeError('enable assertions')
    pair=load_rule(lock)
    path=input_dir/V6
    p=input_dir/'probabilities.npz'
    assert sha(path)==BASE and sha(p)==PROBS
    sys.path.insert(0,str(v6root/MODEL))
    import torch,numpy as np
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from metrics import source
    from whorl_net.model import decode_whorl_peaks
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==[BR,ST] and z.testzip() is None
        br=z.read(BR);stem=z.read(ST)
    before=rows(br)
    ids=sorted(before)
    sw=[k for k in ids if source(k)=='SE']
    assert len(sw)==12
    out=[b'TreeID,Z,whorl_number\n']
    with np.load(p,allow_pickle=False) as a:
        assert sorted(a.files)==[k for k in ids if source(k)!='NO']
        for k in ids:
            if k not in sw:
                out.extend(before[k])
                continue
            x=a[k]
            assert x.ndim==1 and x.dtype==np.float64 and np.isfinite(x).all() and 0<=x.min()<=x.max()<=1
            peaks=plain(x,pair,decode_whorl_peaks)
            out.extend(f'{k},{v:.6f},{i}\n'.encode() for i,v in enumerate(peaks,1))
    data=b''.join(out)
    after=rows(data)
    assert sorted(after)==ids
    counts={}
    unchanged={}
    for s in ('FI','NO','SE'):
        keys=[k for k in ids if source(k)==s]
        counts[s]=sum(len(after[k]) for k in keys)
        if s!='SE':
            assert all(before[k]==after[k] for k in keys)
            unchanged[s]=digest(b''.join(line for k in keys for line in after[k]))
    for k in ids:
        last=-1
        for i,line in enumerate(after[k],1):
            key,h,n=line.decode().strip().split(',')
            assert key==k and int(n)==i and float(h)>last and np.isfinite(float(h)) and float(h)>=0
            last=float(h)
    dest.mkdir(parents=True,exist_ok=False)
    target=dest/V7
    with zipfile.ZipFile(target,'x') as archive:
        for name,content in ((BR,data),(ST,stem)):
            archive.writestr(zipfile.ZipInfo(name),content,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(target) as z:
        assert z.namelist()==[BR,ST] and z.testzip() is None and z.read(ST)==stem and z.read(BR)==data
    report=dict(v6=BASE,probabilities=PROBS,threshold=pair[0],distance=pair[1],rule=sha(lock),zip_sha256=sha(target),
                stem_sha256=digest(stem),unchanged=unchanged,trees=len(ids),stem_rows=len(stem.splitlines())-1,
                branch_rows=len(out)-1,by_source=counts,changed_SE=sum(before[k]!=after[k] for k in sw))
    (dest/'report.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    print(json.dumps(report,sort_keys=True))
if __name__=='__main__':
    assert len(sys.argv)==5
    render(*(Path(s).resolve() for s in sys.argv[1:]))
