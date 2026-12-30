"""Training-only and scoring-only target reader. Never imported for unlabeled inference."""
import csv,io,zipfile
from common import ZIP,BASE,IDS,np
import metrics
def read_refs(ids):
    ids=set(ids)
    assert ids<=set(IDS)
    out={t:[] for t in ids}
    with zipfile.ZipFile(ZIP) as z:
        with z.open(BASE+'stem_references.csv') as f:
            rows=csv.reader(io.TextIOWrapper(f,encoding='utf-8-sig'))
            head=next(rows)
            ti,zi,di=[head.index(k) for k in ('TreeID','Z','D')]
            for r in rows:
                if r and r[ti] in ids and r[zi].strip() and r[di].strip():
                    out[r[ti]].append((float(r[zi]),float(r[di])))
    for t,v in out.items():
        v.sort()
        assert v and len(set(h for h,_ in v))==len(v) and np.isfinite(v).all(),t
    return out
def pairs(v):
    for z in metrics.grid(v[-1][0]):
        d=metrics.interpolate(v,z)
        if d is not None:yield z,d
