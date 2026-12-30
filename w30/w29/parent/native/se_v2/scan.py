import io,laspy
import numpy as np
def xyz(b):
    p=laspy.read(io.BytesIO(b),laz_backend=laspy.LazBackend.Lazrs).xyz
    assert np.isfinite(p).all()
    return np.ascontiguousarray(p,dtype=np.float64)
