"""Recreate the parent in memory, require its SHA-256, then write the single candidate."""
from support import *
from transfer.expected import decode
B='branch_references.csv'
D='stem_references.csv'
def package(branch,stem):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for name,table in [(B,branch),(D,stem)]:
            z.writestr(zipfile.ZipInfo(name),table,compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()
def branches(t,policy):
    s=source(t)
    if s=='NO':
        a=load('NO/'+t+'.npz')
        return a['points'].tolist(),a['points'].tolist()
    old=load('LP/'+t+'.npz')
    p=old['q'];z=old['z']
    if s=='FI':
        w=load('FI/'+t+'.npz')['p'].astype('d')
        assert w.shape==p.shape
        p=.75*p+.25*w
    before=decode(z,p,policy[s])
    if s=='FI':return before,before
    a=load('SE/'+t+'.npz')
    assert np.array_equal(a['LP'],p) and np.array_equal(a['z'],z)
    return before,a['points'].tolist()
def main():
    policy=read(SRC/'policy.json')
    before=[b'TreeID,Z,whorl_number\n'];after=before.copy()
    diam=[b'TreeID,Z,D\n']
    detail={}
    for t in QUERY:
        v=load('base/'+t+'.npz');stack=load('stack/'+t+'.npz')
        old,new=branches(t,policy)
        for block,values in [(before,old),(after,new)]:
            assert values and values==sorted(set(values)) and values[0]>=0 and np.isfinite(values).all()
            assert max(values)<=float(v['maxZ'])+.01+1.e-8
            block.extend(f'{t},{h:.6f},{i}\n'.encode() for i,h in enumerate(values,1))
        for z,d in zip(v['z'],v['p'],strict=True):
            i=round(10*float(z));assert i/10==z
            total=.8*float(d)+.2*stack['p'][i]
            assert 0<=total<2.
            diam.append(f'{t},{z:.6f},{total:.7f}\n'.encode())
        detail[t]=dict(source=source(t),old=len(old),new=len(new),different=old!=new,stem=len(v['z']))
        if source(t)!='SE':assert old==new
    assert len(diam)==1710 and len(before)==3208
    old=b''.join(before);new=b''.join(after);stem=b''.join(diam)
    baseline=package(old,stem)
    proof=dict(parent=sha(baseline),old_branch=sha(old),new_branch=sha(new),stem=sha(stem),trees=detail)
    save('audit/reconstruction.json',proof)
    assert proof['parent']==PARENT,proof['parent']
    result=package(new,stem)
    with Path('canopy_fusion_C8.zip').open('xb') as f:f.write(result)
    save('audit/hashes.json',dict(parent=sha(baseline),candidate=sha(result),branch_rows=len(after)-1,stem_rows=len(diam)-1))
    print('C7',sha(baseline),'C8',sha(result),flush=True)
if __name__=='__main__':main()
