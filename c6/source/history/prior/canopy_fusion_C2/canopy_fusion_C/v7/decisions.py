"""Fixed Swedish decoding and training-side parameter search."""
from statistics import mean
from itertools import product
import math
PAIRS=sorted(product([i/100 for i in range(20,61,5)],[.12,.14,.16,.18,.20]),
             key=lambda x:(round(abs(x[0]-.4)+abs(x[1]-.14),6),x))
def plain(p,pair,decode_whorl_peaks):
    z=decode_whorl_peaks(p,prob_threshold=pair[0],min_distance_m=pair[1],
                          min_z_m=.4,smooth_sigma_bins=1.5,fallback_top1_if_empty=True)[0]
    z=sorted(float(f'{v:.6f}') for v in z)
    assert z and z==sorted(set(z)) and all(math.isfinite(v) and v>=0 for v in z)
    return z
def tune(prob,labels,predict,f1):
    ids=sorted(prob)
    assert ids==sorted(labels) and ids
    scores=[mean(f1(labels[k],predict(k,prob[k],pair)) for k in ids) for pair in PAIRS]
    choice=max(range(len(scores)),key=scores.__getitem__)
    return dict(pair=list(PAIRS[choice]),index=choice,best=scores[choice],scores=scores)
