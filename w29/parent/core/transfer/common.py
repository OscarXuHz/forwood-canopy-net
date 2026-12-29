from support import *
def xyz(raw):
    import laspy
    a=laspy.read(io.BytesIO(raw),laz_backend=laspy.LazBackend.Lazrs).xyz
    assert np.isfinite(a).all()
    return np.ascontiguousarray(a,dtype=np.float64)
def write(p,b):
    with Path(p).open('xb') as w:w.write(b)
