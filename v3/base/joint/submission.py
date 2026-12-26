import csv
import io
import hashlib
import zipfile
from math import isfinite
from metrics import grid

FIELDS = {'branch_references.csv':['TreeID','Z','whorl_number'],
          'stem_references.csv':['TreeID','Z','D']}


def package(path, ids, branches, stems, tops):
    ids = set(ids)
    assert ids == set(branches) == set(stems) == set(tops)
    with zipfile.ZipFile(path,'w') as z:
        for name,fields in FIELDS.items():
            text = io.StringIO()
            writer = csv.writer(text,lineterminator='\n')
            writer.writerow(fields)
            for k in sorted(ids):
                if name.startswith('branch'):
                    for i,t in enumerate(branches[k],1):
                        writer.writerow([k,f'{t:.6f}',i])
                else:
                    for t,d in stems[k]:
                        writer.writerow([k,f'{t:.6f}',f'{d:.7f}'])
            z.writestr(zipfile.ZipInfo(name),text.getvalue(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==list(FIELDS) and z.testzip() is None
        for name,fields in FIELDS.items():
            rows = csv.DictReader(io.StringIO(z.read(name).decode()))
            assert rows.fieldnames==fields
            heights = {k:[] for k in ids}
            for row in rows:
                k,t = row['TreeID'],float(row['Z'])
                assert isfinite(t) and t>=0 and (not heights[k] or t>heights[k][-1])
                heights[k].append(t)
                if name.startswith('stem'):
                    assert 0<=float(row['D'])<2
                else:
                    assert int(row['whorl_number'])==len(heights[k])
            assert all(heights.values())
            if name.startswith('stem'):
                assert all(v[0]<=.6 and v[-1]>=tops[k] and v==grid(v[-1]) for k,v in heights.items())
            print(name,len(ids),sum(map(len,heights.values())))
    with open(path,'rb') as f:
        print(path,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
