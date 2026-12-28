"""Update only the Norwegian whorl rows of a verified Canopy Whorl Night archive."""
import csv,hashlib,io,json,sys,zipfile,re
from pathlib import Path
from statistics import mean
import laspy
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'v3/base/joint'))
from metrics import f1

V3='9073725377e9d65ee8ddab9f8a1a371a7cecde1d05d87462a8d8e922b0b15e77'
OFFICIAL='e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461'
GATE='f09332d2ccd0461ede05effb4f78e77ddfafab3671640b81edbe685524047dc9'
BR,ST='branch_references.csv','stem_references.csv'
ROOT='ST_WhorlDetection_StemEstimation/'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,o):p.write_text(json.dumps(o,indent=1,sort_keys=True,allow_nan=False)+'\n')
def height(z,part,k):
    assert part in ('train','test') and re.fullmatch('plot[0-9]+_tree[0-9]+',k)
    a=laspy.read(io.BytesIO(z.read(ROOT+part+'/laz/'+k+'.laz')),laz_backend=laspy.LazBackend.Lazrs)
    return max(2.,float(np.max(np.asarray(a.z))))
def grid(pair,H=None):
    all_z=np.arange(pair[0],50.,pair[1]).round(5).tolist()
    if H is None:return all_z
    return [v for v in all_z if v<H+.05]
def fit(z):
    Y={}
    for row in csv.DictReader(io.StringIO(z.read(ROOT+'train/'+BR).decode('utf-8-sig'))):
        k=row['TreeID']
        if k.startswith('plot'):Y.setdefault(k,[]).append(float(row['Z']))
    assert len(Y)==33 and len({k.split('_')[0] for k in Y})==16
    keys=sorted(Y)
    heights={k:height(z,'train',k) for k in keys}
    assert min(heights[k]-max(Y[k]) for k in keys)>.05
    pairs=[(a+p,d) for a in (.6,1.,1.4,2.,3.,4.,5.,6.,7.,8.,9.,10.)
           for d in (.10,.11,.12,.14,.16,.18,.20,.25,.30,.35,.40,.45,.50)
           for p in (0.,.025,.05,.075)]
    assert len(pairs)==624
    def objective(pair):
        pred=grid(pair)
        return mean(f1(Y[k],pred) for k in keys)
    winner=max(pairs,key=objective)
    for k in keys:
        p=grid(winner,heights[k])
        assert p and f1(Y[k],p)==f1(Y[k],grid(winner))
    return dict(start_m=winner[0],spacing_m=winner[1],train_trees=len(keys),train_plots=16,grid_size=len(pairs),grid_index=pairs.index(winner),selection_f1_in_sample=objective(winner))
def run(dataset,old,dest):
    assert __debug__ and sha(dataset)==OFFICIAL and sha(old)==V3
    gate=HERE/'gate.json'
    assert sha(gate)==GATE and json.loads(gate.read_text())['passed']
    dest.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(dataset) as z:
        lock=fit(z)
        save(dest/'fit.json',lock)
        print('Training parameters locked',lock,sha(dest/'fit.json'),flush=True)
        pair=(lock['start_m'],lock['spacing_m'])
        with zipfile.ZipFile(old) as prev:
            assert prev.testzip() is None
            original=prev.read(BR).splitlines(keepends=True)
            stem=prev.read(ST)
        ids=sorted({line.split(b',')[0].decode() for line in original[1:]})
        no=[k for k in ids if k.startswith('plot')]
        assert len(ids)==64 and len(no)==7
        H={k:height(z,'test',k) for k in no}
    lines=[original[0]]
    assert lines[0]==b'TreeID,Z,whorl_number\n'
    seen=set()
    for line in original[1:]:
        k=line.split(b',')[0].decode()
        if k not in H:
            lines.append(line)
        elif k not in seen:
            seen.add(k)
            old_grid=np.arange(1.4,H[k]+.05,.1).round(4).tolist() or [1.3]
            assert [float(s.split(b',')[1]) for s in original[1:] if s.startswith((k+',').encode())]==old_grid
            zs=grid(pair,H[k])
            assert zs and zs[-1]<H[k]+.05 and zs[-1]+pair[1]>=H[k]+.05-1e-9
            lines.extend(f'{k},{h:.6f},{i}\n'.encode() for i,h in enumerate(zs,1))
    assert sorted(seen)==no
    output=dest/'canopy_whorl_v4.zip'
    with zipfile.ZipFile(output,'x') as arch:
        for name,data in ((BR,b''.join(lines)),(ST,stem)):
            arch.writestr(zipfile.ZipInfo(name),data,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(output) as zz:
        assert zz.testzip() is None and zz.read(ST)==stem and zz.read(BR)==b''.join(lines)
    save(dest/'receipt.json',dict(official=OFFICIAL,v3=V3,gate=GATE,fit=sha(dest/'fit.json'),zip_sha256=sha(output),
         stem_sha256=hashlib.sha256(stem).hexdigest(),heights=H,whorl_rows=len(lines)-1,stem_rows=len(stem.splitlines())-1,trees=len(ids)))
    print('Built',sha(output),len(lines)-1,flush=True)
if __name__=='__main__':run(*[Path(s).resolve() for s in sys.argv[1:]])
