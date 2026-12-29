import math
def mix(names,weights,inputs):
    """Inputs: named diameters, metres, already interpolated to C3 support."""
    assert len(set(names))==len(names)==len(weights) and set(inputs)==set(names)
    assert names[0]=='C3' and min(weights)>=0 and abs(math.fsum(weights)-1)<1e-12
    assert all(math.isfinite(v) and 0<=v<2 for v in inputs.values())
    # Avoid roundoff changes on heights where all active members agree.
    y=inputs['C3']
    return y+math.fsum(w*(inputs[k]-y) for k,w in zip(names,weights))

def predict(locked,outer,diameters_m):
    return mix(locked['members'],locked['by_outer'][str(outer)]['weights'],diameters_m)

