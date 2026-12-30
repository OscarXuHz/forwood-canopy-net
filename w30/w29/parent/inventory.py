"""Deterministic inventory of all material output, including rebuilt native code."""
from pathlib import Path
import hashlib,json
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inventory(root):
    items={}
    for p in sorted(root.rglob('*')):
        n=p.relative_to(root)
        if n.parts[0]=='temp' or n.parts[:2]==('core','temp') or n.as_posix()=='FILES.json':continue
        assert not p.is_symlink()
        if p.is_file():items[n.as_posix()]=[digest(p),p.stat().st_size]
    return items
if __name__=='__main__':
    items=inventory(Path('.'))
    assert len([n for n in items if n.startswith('members/')])==4*64
    assert items['canopy_fusion_M29.zip'][0]==json.loads(Path('checks/summary.json').read_bytes())['candidate']
    with Path('FILES.json').open('x') as f:json.dump(items,f,sort_keys=True,indent=1)
    print('All artifacts',len(items),digest(Path('FILES.json')))
