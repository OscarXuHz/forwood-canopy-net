"""Serialization and replay for the independent stem component. No dataset access."""
from collections import Counter
from io import BytesIO, StringIO
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import zipfile

import numpy as np
import candidate_s
import io_release as fmt
import s10_core as core
from refit_s import need

TRAIN_COUNTS = {"FI": 131, "NO": 33, "SE": 25}
TRAIN_HASH = "90357886750e8ce626a8a86be12cf7a7fa389acec438752136e23593a9da30bb"
NAMES = ("beta", "gain", "main_table", "low_table", "basal", "taper")
BRANCH, STEM = fmt.BRANCH, fmt.STEM
MODEL, FIT, TRACE = "parameters.npz", "training.json", "replay.npz"
ZIP, INDEX = "canopy_fusion_W30.zip", "W30.json"
FILES = (MODEL, FIT, TRACE, BRANCH, STEM, ZIP, INDEX)


def canonical(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=1) + "\n").encode("ascii")


def read(path):
    need(path.resolve(strict=True) == path and path.is_file() and path.stat().st_nlink == 1,
         "A regular, independent file is required")
    return path.read_bytes()


def create(path, data):
    need(path.parent.resolve(strict=True) == path.parent and not path.is_symlink(), "Linked output")
    with path.open("xb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    need(read(path) == data, "Readback failed")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def roster(ids):
    """Use the identical plot convention to the signed parent support module."""
    out = {}
    for t in ids:
        need(t.isascii() and t not in ("", ".", "..") and not any(c in t for c in ",\n\r/\\")
             and t not in out, "Ambiguous tree key")
        country = "FI" if t.isdigit() else "NO" if t.startswith("plot") else "SE"
        out[t] = country, country + "-" + (t[0] if t.isdigit() else t.split("_")[0])
    return out


def full_roster(ids):
    out = roster(ids)
    need(core.identity(out) == TRAIN_HASH and len(out) == 189 and
         len(set(out.values())) == 27 and Counter(s for s, _ in out.values()) == TRAIN_COUNTS,
         "Wrong training plots")
    return out


def reference(blob, roles):
    cells = {k: [] for k in roles}
    for row in csv.DictReader(StringIO(blob.decode("utf-8-sig"))):
        key = row["TreeID"]
        need(key in cells, "Unknown training tree")
        if row["D"].strip():
            z, d = float(row["Z"]), float(row["D"])
            need(math.isfinite(z) and 0 <= d < 2., "Training reference")
            cells[key].append((z, d))
    for pairs in cells.values():
        pairs.sort()
        need(len(pairs) == len({z for z, _ in pairs}) > 0, "Empty or ambiguous measurements")
    return cells


def npz(items):
    buf = BytesIO()
    np.savez(buf, **items)
    return buf.getvalue()


def read_npz(data, keys):
    with zipfile.ZipFile(BytesIO(data)) as z:
        need(z.namelist() == [k + ".npy" for k in keys] and not z.comment, "Unexpected members")
    with np.load(BytesIO(data), allow_pickle=False) as f:
        out = {k: f[k] for k in keys}
    need(all(x.dtype.kind == "f" and np.isfinite(x).all() for x in out.values()) and npz(out) == data,
         "Noncanonical array payload")
    return out


def pack_model(model):
    (beta, gain, (a, b)), basal, taper = model
    return npz(dict(zip(NAMES, (beta, gain, a, b, basal, np.asarray(taper, dtype="<f8")), strict=True)))


def model_from(data, expected):
    arrays = read_npz(data, NAMES)
    beta, gain, a, b, basal, taper = arrays.values()
    need(all(x.dtype == np.float64 for x in arrays.values()) and beta.ndim == 1 and beta.size > 0
         and gain.shape == (2,) and a.shape == b.shape == (21, 6) and basal.shape == (4,)
         and taper.shape == () and float(taper) >= 0., "Wrong training parameter shapes")
    model = (beta, gain, (a, b)), basal, float(taper)
    need(core.identity(core.state(model)) == expected, "Changed coefficients")
    for x in arrays.values():
        x.flags.writeable = False
    return model


def records_from(index, stem):
    trees = fmt.parse(stem, STEM)
    need(index["csv_sha256"] == sha(stem) and index["units"] == "metres"
         and len(index["trees"]) == len(trees), "Parent stem index")
    records = {}
    for i, (key, row) in enumerate(zip(trees, index["trees"], strict=True)):
        need(row["tree"] == key and row["ordinal"] == i and row["rows"] == len(trees[key])
             and row["source"] == roster([key])[key][0] and row["points"] > 0 and
             row["csv_sha256"] == sha(fmt.HEADER[STEM] + b"".join(r[2] for r in trees[key])),
             "Parent input order or CSV mismatch")
        records[key] = dict(source=row["source"], top=row["top"], points=row["points"],
                            xyz_sha256=row["xyz_sha256"], raw_sha256=row["raw_sha256"], grid=row["rows"])
    return records


class Audit:
    """Capture the fresh numeric inputs and unrounded S outputs, without labels."""
    def __init__(self, estimator):
        self.module = estimator
        self.inputs, self.profiles = [], []

    def extract(self, xyz, country, levels):
        return self.module.extract(xyz, country, levels)

    def predict(self, model, x):
        profile = np.asarray(self.module.predict(model, x), dtype="<f8")
        self.inputs.append(x.copy(order="C"))
        self.profiles.append(profile.copy())
        return profile

    def finish(self):
        return npz(dict(features=np.concatenate(self.inputs), profile=np.concatenate(self.profiles)))


def replay(trace, parent, stem, records, model, estimator):
    """Reconstruct every CSV diameter independently by replaying the saved features."""
    tables = read_npz(trace, ["features", "profile"])
    x, y = tables.values()
    old, new = fmt.parse(parent, STEM), fmt.parse(stem, STEM)
    need(list(old) == list(new) == list(records) and x.dtype == np.float32 and x.ndim == 2
         and x.shape[1] > 0 and y.dtype == np.float64 and y.shape == (len(x),), "Replay alignment")
    offset, signatures = 0, []
    changed = Counter()
    for t in old:
        entry = records[t]
        grid = np.array([h for h, _, _ in old[t]])
        length = len(grid)
        stop = offset + length
        need(entry["grid"] == length == len(new[t]) and len(x) >= stop, "Truncated feature matrix")
        inputs = x[offset:stop].copy(order="C")
        d = np.asarray(estimator.predict(model, inputs), dtype="<f8")
        need(d.shape == (length,) and d.tobytes() == y[offset:stop].tobytes()
             and np.all((d >= 0.) & (d < 2.)), "Independent prediction mismatch")
        before = np.array([v for _, v, _ in old[t]])
        mixed = candidate_s.blend(grid, before, grid, d, entry["top"], entry["source"])
        for h, v, (_, _, line) in zip(grid, mixed, new[t], strict=True):
            need(line == f"{t},{h:.6f},{v:.7f}\n".encode("ascii"), "Blend replay failed")
        changed[entry["source"]] += int(np.count_nonzero(mixed != before))
        signatures.append([t, sha(inputs.tobytes()), sha(d.tobytes())])
        offset = stop
    need(offset == len(x), "Unconsumed feature rows")
    return dict(independent=core.identity(signatures), changed=dict(changed), levels=offset,
                feature_values=x.size, coefficients=core.identity(core.state(model)))
