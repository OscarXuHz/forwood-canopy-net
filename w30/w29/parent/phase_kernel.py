"""Infer the distribution of reference height offsets from FI training rows only."""
from support import *
from c_v2.signal import kernel

def main():
    guard()
    assert os.environ['C8_PHASE']=='fit' and digest(ZIP)==DATA_HASH
    with zipfile.ZipFile(ZIP) as z:b=z.read(BASE+'stem_references.csv')
    assert sha(b)=='7736748d16940ea26afe97c8be14ce6db69a4a4d36459f39fc2f8cba1d49e349'
    fi={t:[] for t in IDS if source(t)=='FI'}
    for row in csv.DictReader(io.StringIO(b.decode('utf-8-sig'))):
        t=row['TreeID']
        if t in fi and all(row[k].strip() for k in ['Z','D']):fi[t].append(float(row['Z']))
    heights={k:np.unique(v) for k,v in fi.items()}
    assert len(heights)==131 and all(len(h)>2 for h in heights.values())
    k=kernel(heights)
    assert k.shape==(101,) and np.isfinite(k).all() and abs(k.sum()-1)<1e-12
    with open('height_kernel.npy','xb') as f:np.save(f,k,allow_pickle=False)
    save('fit.json',dict(train_reference=sha(b),height_kernel=digest('height_kernel.npy'),
                         fi_training=fingerprint(fi),trees=len(fi),dataset=DATA_HASH))
    print('FI offsets sealed',len(fi),digest('height_kernel.npy'),flush=True)
if __name__=='__main__':main()
