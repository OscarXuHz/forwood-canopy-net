"""Read whorl targets only for the requested training or scoring whitelist."""
import csv,io,zipfile
from common import ids,zip_path,train_prefix
def truth(keys):
    z={k:[] for k in keys}
    assert set(z)<=set(ids)
    with zipfile.ZipFile(zip_path) as a, a.open(train_prefix+'branch_references.csv') as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw,encoding='utf-8-sig')):
            if row['TreeID'] in z:z[row['TreeID']].append(float(row['Z']))
    assert all(z.values())
    return {k:sorted(v) for k,v in z.items()}
