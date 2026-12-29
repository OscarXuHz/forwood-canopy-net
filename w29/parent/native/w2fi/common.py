from pathlib import Path
import io
import numpy as np
import laspy
ROOT=Path(__file__).resolve().parent
def xyz(b):
    p=laspy.read(io.BytesIO(b),laz_backend=laspy.LazBackend.Lazrs).xyz
    assert np.isfinite(p).all()
    return np.ascontiguousarray(p,dtype=np.float64)
