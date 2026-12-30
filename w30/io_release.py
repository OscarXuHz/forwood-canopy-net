"""In-memory serialisation of a candidate on the parent's exact roster and grid.
No references are used here. This module never opens a dataset or run directory.
"""
from collections import Counter, OrderedDict
from hashlib import sha256
from io import BytesIO
import math
import zipfile
import numpy as np

BRANCH = "branch_references.csv"
STEM = "stem_references.csv"
HEADER = {BRANCH:b"TreeID,Z,whorl_number\n", STEM:b"TreeID,Z,D\n"}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def parse(data, name):
    header = HEADER[name]
    check(data.startswith(header) and data.endswith(b"\n") and b"\r" not in data, "invalid header or newline")
    groups = OrderedDict()
    previous = None
    for line in data[len(header):].split(b"\n")[:-1]:
        key, h, value = line.decode("ascii").split(",")
        check(key and key.strip()==key and float(h)>=0 and h==f"{float(h):.6f}", "malformed height")
        if key!=previous:
            check(key not in groups, "non-contiguous key")
            groups[key]=[]
        rows=groups[key]
        check(not rows or rows[-1][0] < float(h), "order or duplicate")
        if name==BRANCH:
            check(value==str(len(rows)+1), "whorl order")
        else:
            check(0<=float(value)<2 and value==f"{float(value):.7f}", "invalid diameter")
        rows.append((float(h),float(value),line+b"\n"))
        previous=key
    check(bool(groups), "empty input")
    return groups


def archive(branch, stem):
    stream=BytesIO()
    with zipfile.ZipFile(stream,"w") as z:
        for name,data in [(BRANCH,branch),(STEM,stem)]:
            item=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            item.create_system=3
            item.external_attr=0o600 << 16
            z.writestr(item,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    blob=stream.getvalue()
    with zipfile.ZipFile(BytesIO(blob)) as z:
        check(z.namelist()==[BRANCH,STEM] and z.testzip() is None, "archive members or CRC")
        check(z.read(BRANCH)==branch and z.read(STEM)==stem, "archive round trip")
    return blob


def build(parent_branch,parent_stem,source_by_id,get_points,apply):
    """apply(source,xyz,parent_z,parent_d,old_peaks) has no key or label parameter."""
    branches=parse(parent_branch,BRANCH)
    stems=parse(parent_stem,STEM)
    check(list(branches)==list(stems) and set(stems)==set(source_by_id),"unmatched roster")
    b=[HEADER[BRANCH]]
    d=[HEADER[STEM]]
    counts=Counter()
    for key,rows in stems.items():
        source=source_by_id[key]
        check(source in ("FI","NO","SE"),"source")
        xyz=get_points(key)
        check(xyz.ndim==2 and xyz.shape[1]==3 and len(xyz) and np.isfinite(xyz).all(),"XYZ")
        top=float(np.max(xyz[:,2]))
        z=np.array([u[0] for u in rows],np.float64)
        old_d=np.array([u[1] for u in rows],np.float64)
        old_h=np.array([u[0] for u in branches[key]],np.float64)
        check(np.array_equal(z,np.r_[.6,1.3,np.arange(2,math.ceil(top)+3)]),"grid")
        for a in (xyz,z,old_d,old_h):
            a.flags.writeable=False
        new_d,new_h=apply(source,xyz,z,old_d,old_h)
        new_d=np.asarray(new_d);new_h=np.asarray(new_h)
        check(new_d.shape==old_d.shape and np.isfinite(new_d).all()
            and np.all((new_d>=0)&(new_d<2)) and np.array_equal(new_d,np.array([round(float(v),7) for v in new_d])),"diameter")
        check(new_h.ndim==1 and len(new_h)>0 and np.all(np.diff(new_h)>0)
            and new_h[0]>=0 and new_h[-1]<=top+.010001 and np.all(np.isin(new_h,old_h)),"peaks")
        if source!="FI":
            check(np.array_equal(old_h,new_h),"unexpected edit outside Finland")
            b.extend(v[2] for v in branches[key])
        else:
            b.extend(f"{key},{h:.6f},{j}\n".encode("ascii") for j,h in enumerate(new_h,1))
        d.extend(f"{key},{h:.6f},{v:.7f}\n".encode("ascii") for h,v in zip(z,new_d,strict=True))
        counts[source+"_trees"]+=1
        counts[source+"_levels"]+=len(z)
        counts[source+"_pruned"]+=len(old_h)-len(new_h)
        counts[source+"_changed"]+=int(np.sum(new_d!=old_d))
    branch=b"".join(b);stem=b"".join(d)
    check(list(parse(branch,BRANCH))==list(branches) and list(parse(stem,STEM))==list(stems),"roster")
    blob=archive(branch,stem)
    return branch,stem,blob,{"counts":dict(counts),"sha256":[sha256(a).hexdigest() for a in (branch,stem,blob)]}
