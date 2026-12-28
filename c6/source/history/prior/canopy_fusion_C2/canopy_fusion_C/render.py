"""Build a deterministic candidate for one independent replica."""
from config import *
from mix import combine
import csv,io
sys.path.insert(0,str(HERE/'v7'))
sys.path.insert(0,str(HERE/'v7/v6/v4/v3/base/joint'))
from whorl_net.model import decode_whorl_peaks
from metrics import source,grid
from decisions import plain,PAIRS
BR='branch_references.csv'
ST='stem_references.csv'
def render(base,pfile,fitted,dest):
    ids=ids_from_zip()
    fi=[k for k in ids if source(k)=='FI']
    assert len(fi)==45
    assert sha(base)=='63797cb78ea0ee3dd507b531521b64855945944509b4a27d949ae71563685965'
    assert sha(pfile)=='2f65e87f66542d444563cd6be86c726b48cefd2efb29c86010e27f49bdbee1cc'
    lock=read(HERE/'rule.json')
    cfg=lock['FI']
    assert lock['pairs']==[list(t) for t in PAIRS]
    assert cfg['recipe']=='CD' and cfg['pair']==lock['pairs'][cfg['scores'].index(max(cfg['scores']))]
    with zipfile.ZipFile(base) as z:
        assert z.testzip() is None and z.namelist()==[BR,ST]
        head,*rows=z.read(BR).splitlines(keepends=True)
        old=z.read(ST)
    before={k:[] for k in ids}
    for line in rows:before[line.split(b',')[0].decode()].append(line)
    whorl=[head];count=dict(FI=0,NO=0,SE=0);changes=0
    with np.load(pfile,allow_pickle=False) as oldprob:
        assert sorted(oldprob.files)==[k for k in ids if source(k)!='NO']
        for k in ids:
            lines=before[k]
            if source(k)=='FI':
                with np.load(fitted/'whorl'/'pred'/(k+'.npz'),allow_pickle=False) as b:
                    q=combine(oldprob[k],b['z'],b['p'])
                peaks=plain(q,cfg['pair'],decode_whorl_peaks)
                lines=[f'{k},{h:.6f},{j}\n'.encode() for j,h in enumerate(peaks,1)]
                changes+=int(before[k]!=lines)
            count[source(k)]+=len(lines)
            whorl.extend(lines)
    stem=[b'TreeID,Z,D\n']
    changed=0
    curves={}
    for k in ids:
        with np.load(fitted/'stem'/'pred'/(k+'.npz'),allow_pickle=False) as a:
            assert np.array_equal(a['z'],np.arange(len(a['p']))/10)
            curves[k]=a['p']
    for row in csv.DictReader(io.StringIO(old.decode())):
        k=row['TreeID'];t=float(row['Z']);d=float(row['D'])
        j=round(10*t)
        assert j/10==t
        q=.8*d+.2*curves[k][j]
        assert 0<=q<2
        new=f'{q:.7f}'
        changed+=int(new!=row['D'])
        stem.append(f"{k},{row['Z']},{new}\n".encode())
    assert len(stem)==1710
    dest.mkdir()
    out=dest/'canopy_fusion_C.zip'
    with zipfile.ZipFile(out,'x') as z:
        for key,lines in [(BR,whorl),(ST,stem)]:
            z.writestr(zipfile.ZipInfo(key),b''.join(lines),compress_type=zipfile.ZIP_DEFLATED)
    report=dict(zip=sha(out),v7=sha(base),p=sha(pfile),branch_rows=count,fi_changed_trees=changes,stem_changed_cells=changed,
                contents={n:hashlib.sha256(b''.join(q)).hexdigest() for n,q in [(BR,whorl),(ST,stem)]},
                whorl_models=read(fitted/'whorl/models.json'),stem_models=read(fitted/'stem/models.json'))
    dump(dest/'render.json',report)
    print('candidate',report['zip'],count,changes,changed)
if __name__=='__main__':
    assert len(sys.argv)==5 and not guard()
    render(*(Path(n).resolve() for n in sys.argv[1:]))
