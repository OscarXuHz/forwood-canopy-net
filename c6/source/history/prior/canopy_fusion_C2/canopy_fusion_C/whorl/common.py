from config import *
from metrics import source
import time
ids=[k for k in IDS if source(k) in ('FI','SE')]
which={k:i for i,part in enumerate(folds['outer']) for k in part}
zip_path=ZIP
train_prefix=BASE
def members(h):
    return [k for k in ids if which[k] not in h],[k for k in ids if which[k] in h]
def key(h):return ''.join(map(str,sorted(h)))
holds=[(i,) for i in range(5)]
def design():
    return {key(h):dict(train=members(h)[0],predict=members(h)[1],held_folds=h) for h in holds}
