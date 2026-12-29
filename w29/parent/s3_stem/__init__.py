"""Frozen S3 stem inference on one complete, unlabelled C3 grid. All I/O in metres."""
from hashlib import sha256
from importlib.resources import files
import json
import math

import numpy as np

__all__ = ["predict", "predict_trees", "geometry_arrays", "predict_arrays"]

PARAMETER_SHA256 = "95e3ab8fd94b4b55fc06f3367ef2859a2b82effc34e5809378c335896c07805a"
KERNEL_SHA256 = "014ab413fe2974aaf1201ba26c70c4e1a5d242f8f53a9581c8336fead1c32d5d"


def _checked(name, digest):
    data = files(__package__).joinpath(name).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Frozen S3 file failed integrity check: {name}")
    return data


_checked("joint_s3.py", KERNEL_SHA256)
from . import joint_s3 as _kernel

_MODEL = json.loads(_checked("deployment.json", PARAMETER_SHA256))
if _MODEL["version"] != _kernel.VERSION:
    raise ValueError("S3 parameter version does not match the kernel")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _numeric(a, name):
    a = np.asarray(a)
    _require(a.dtype.kind in "iufb" and np.isfinite(a).all(), f"{name} must be finite numeric data")
    return a


def geometry_arrays(R, T):
    """Numeric fields for the parent store() or np.savez. R and T belong to one tree."""
    stem, counts, top, q = R
    H = float(np.asarray(top).item())
    quality = float(np.asarray(q).item())
    _require(math.isfinite(H) and H >= 2 and math.isfinite(quality), "Invalid R height or quality")
    stem = _numeric(stem, "R.stem")
    counts = _numeric(counts, "R.counts")
    track = _numeric(T, "T")
    _require(stem.shape == (math.ceil(H)+3, 2), "R.stem needs the full parent grid")
    grid = np.r_[.6, 1.3, np.arange(2., math.ceil(H)+3.)]
    _require(np.array_equal(stem[:, 0], grid), "R.stem heights do not match R.top")
    _require(counts.ndim == 2 and counts.shape[0] == 5 and counts.shape[1] >= int(H*100)
             and (counts >= 0).all(), "Expected R.counts with five radial bands in centimetre bins")
    _require(track.ndim == 2 and track.shape[1] == 9, "Expected nine columns in T")
    _require(np.array_equal(track[:, 0], np.arange(.4, H, .25)), "T heights do not match R.top")
    _require(np.isin(track[:, 6], [0., 1.]).all(), "Invalid cylinder validity column in T")
    return dict(stem=stem, counts=counts, top=np.asarray(H), q=np.asarray(quality), track=track)


def predict(c3, R, T):
    """Return [[z_m, diameter_m], ...]. Supply the C3 table and same-tree profile and trace."""
    f = geometry_arrays(R, T)
    curve = _numeric(c3, "C3")
    _require(curve.shape == f["stem"].shape and np.array_equal(curve[:, 0], f["stem"][:, 0]),
             "C3 and R must share the entire ordered grid, including the tail above the cloud")
    _require(((curve[:, 1] >= 0.) & (curve[:, 1] < 2.)).all(), "C3 diameters must be in metres")
    # Match the parent CSV boundary, including the above-cloud rows.
    rows = [[float(z), float(f"{float(d):.7f}")] for z, d in curve]
    geom = f["stem"], f["counts"], float(f["top"]), float(f["q"])
    out = _kernel.predict(rows, geom, f["track"], _MODEL)
    checked = _numeric(out, "S3")
    _require(np.array_equal(checked[:, 0], curve[:, 0]) and (checked[:, 1] >= 0).all(),
             "Invalid S3 output grid or diameter")
    return out


def predict_trees(C3, R, T):
    """Use only keys requested by C3. R and T may also hold other upstream geometry."""
    missing = [k for k in C3 if k not in R or k not in T]
    _require(not missing, f"Missing same-tree R or T for {len(missing)} profiles")
    return {k: predict(C3[k], R[k], T[k]) for k in C3}


def predict_arrays(c3_z, c3_p, rt):
    """Accept one parent C3 z/p pair and a mapping from geometry_arrays. Return z/p arrays."""
    z = _numeric(c3_z, "c3_z")
    p = _numeric(c3_p, "c3_p")
    _require(z.ndim == 1 and z.shape == p.shape, "Expected matching one-dimensional C3 arrays")
    r = rt["stem"], rt["counts"], rt["top"], rt["q"]
    y = np.asarray(predict(np.column_stack((z, p)), r, rt["track"]), dtype=float)
    return {"z": y[:, 0], "p": y[:, 1]}
