"""Validate the output roster, geometric coverage, retained rows and deterministic signals."""
from support import *
import laspy
def check():
    p=Path('canopy_fusion_C8.zip')
    d=read('audit/reconstruction.json')
    assert d['parent']==PARENT
    with zipfile.ZipFile(p) as z:
        assert z.namelist()==['branch_references.csv','stem_references.csv'] and not z.testzip()
        tables=[z.read(n) for n in z.namelist()]
    assert sha(tables[0])==d['new_branch']
    assert sha(tables[1])==d['stem']=='4f03b57ca17128b36877bd0a25b452ce7de786a1256a0411df60b8cb435bcff8'
    assert d['old_branch']=='f64a94e6868081718e1ea0f6c4e926a2a6ff41c27808dee8ad0a94dc3572e95a'
    branch,stem=({t:[] for t in QUERY} for i in range(2))
    for j,out in enumerate((branch,stem)):
        h,*v=csv.reader(io.StringIO(tables[j].decode()))
        assert h==['TreeID','Z',('whorl_number','D')[j]]
        for k,y,val in v:
            a=float(y)
            assert math.isfinite(a) and a>=0 and (not out[k] or a>out[k][-1])
            if j:assert 0<=float(val)<2
            else:assert int(val)==1+len(out[k])
            out[k].append(a)
    rows={}
    for k in QUERY:
        raw=member(k,TEST)
        top=float(laspy.read(io.BytesIO(raw),laz_backend=laspy.LazBackend.Lazrs).xyz[:,2].max())
        assert branch[k] and stem[k] and max(branch[k])<=top+.010001
        assert stem[k]==[.6,1.3,*range(2,int(stem[k][-1])+1)] and stem[k][-1]>=top
        if source(k)=='SE':
            a=load('SE/'+k+'.npz')
            assert np.array_equal(a['T'],np.mean(a['seeds'],axis=0,dtype='f8'))
            assert np.array_equal(a['X'],(a['LP']+a['LP']+a['T'])/3)
            assert np.array_equal(a['z'],np.arange(math.ceil(top*100)+1)/100)
            assert branch[k]==a['points'].tolist()
        if source(k)=='NO':assert branch[k]==load('NO/'+k+'.npz')['points'].tolist()
        if source(k)!='SE':assert not d['trees'][k]['different']
        rows[k]={'whorls':len(branch[k]),'stems':len(stem[k]),'top':top,'input':sha(raw)}
        guard()
    assert len(rows)==64
    save('audit/verified.json',dict(trees=rows,zip=digest(p),roster=fingerprint(QUERY)))
    paths=[q for q in Path('.').rglob('*') if q.is_file() and q.parts[0]!='temp']
    with open('REPLICA.sha256','x') as f:
        for q in sorted(paths):
            f.write(digest(q)+'  '+str(q)+'\n')
    print('verified',len(rows),'trees,',len(paths),'files')
if __name__=='__main__':check()
