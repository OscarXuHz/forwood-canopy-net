"""Refit the 35 neural models required by the frozen deployment recipe."""
from common import *
import torch, views, train, fit

def refit(task):
    m,h=task
    mod=train if m in 'BCD' else fit
    if getattr(mod,'previous',None)!=m:
        mod.load(m)
        mod.previous=m
    return mod.fit(task)

if __name__=='__main__':
    assert __debug__ and not guard()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    views.views={v:x for v,x in views.views.items() if v in ('O','H1','H2')}
    for sub in ('raw','raw_views','weights','feat','featH1','featH2'):
        Path(sub).mkdir(exist_ok=True)
    batch(views.generate,ids,workers=6)
    batch(refit,[(m,(i,)) for m in 'NHGDFCB' for i in range(5)])
    assert len(list(Path('weights').glob('*.pt')))==35
