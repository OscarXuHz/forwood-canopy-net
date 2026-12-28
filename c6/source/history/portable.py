"""One bundle writer and a separate structure and unchanged-row auditor."""
from pathlib import Path
import csv,hashlib,math,re,io,json,zipfile
from metrics import source
FILES=('branch_references.csv','stem_references.csv')
HEADERS=(b'TreeID,Z,whorl_number\n',b'TreeID,Z,D\n')
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def encode(branch,stem,raw,changes,dest):
    with zipfile.ZipFile(dest,'x') as pack:
        for i,items in enumerate([branch,stem]):
            assert set(items)==set(raw[i])
            data=[HEADERS[i]]
            for k,v in sorted(items.items()):
                if (i==0 and not changes[source(k)]) or (i==1 and not changes['stem']):
                    data.append(b''.join(x[2] for x in raw[i][k]))
                elif not i:
                    data.extend(f'{k},{h:.6f},{j}\n'.encode() for j,h in enumerate(v,1))
                else:
                    assert [a[0] for a in raw[i][k]]==[h for h,d in v]
                    data.extend(f'{k},{h:.6f},{d:.7f}\n'.encode() for h,d in v)
            pack.writestr(zipfile.ZipInfo(FILES[i]),b''.join(data),compress_type=8)
def read_zip(path,trees=None):
    out=[]
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==list(FILES) and z.testzip() is None and not z.comment
        for i,p in enumerate(z.infolist()):
            assert p.compress_type==8 and not p.flag_bits&1 and not p.extra and not p.comment
            data=z.read(p);lines=data.splitlines(keepends=True)
            assert lines[0]==HEADERS[i] and data.endswith(b'\n') and b'\r' not in data
            tree_rows={}
            for line in lines[1:]:
                k,h,d=line.decode('ascii').strip('\n').split(',')
                assert re.fullmatch('[A-Za-z0-9_-]+',k) and re.fullmatch(r'[0-9]+[.][0-9]{6}',h)
                rows=tree_rows.setdefault(k,[])
                assert 0<=float(h)<100 and (not rows or float(h)>rows[-1][0])
                if i:assert re.fullmatch(r'[0-9]+[.][0-9]{7}',d) and 0<=float(d)<2
                else:assert str(len(rows)+1)==d
                rows.append((float(h),float(d),line))
            assert len(tree_rows)==64 and list(tree_rows)==sorted(tree_rows) and b''.join(line for v in tree_rows.values() for _,_,line in v)==data[len(HEADERS[i]):]
            if trees is not None:assert set(trees)==tree_rows.keys()
            out.append(tree_rows)
    assert out[0].keys()==out[1].keys()
    return out
def compare(root,trial,changed):
    base=read_zip(root)
    new=read_zip(trial,base[0])
    counts={s:0 for s in changed}
    for k in base[0]:
        s=source(k)
        assert [r[0] for r in base[1][k]]==[r[0] for r in new[1][k]]
        for j,tag in enumerate((s,'stem')):
            if base[j][k]!=new[j][k]:
                assert changed[tag],('unapproved change',k,tag)
                counts[tag]+=1
    return dict(sha256=digest(trial),trees=len(new[0]),rows=[sum(map(len,r.values())) for r in new],changes=counts)
