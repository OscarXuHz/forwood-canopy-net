"""Unlabelled X2 member only. Takes the existing C3 diameters and raw Whorl1 output.
The two historical X2 assets are immutable. The caller owns tree alignment and final selection.
"""
import hashlib
import importlib.util
from importlib.machinery import SourceFileLoader
import math
from pathlib import Path

import numpy as np

CODE = "6d1461685ec8b860af366ce66b0a6a3b70f560923a7273e5049d18588124b116"
WEIGHTS = "6d2118c3006a8419f8ed44a995be8a8870f76f4cc1f3180cc2b63f170a2883eb"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _verified(root, name, digest):
    path = root / name
    _require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Unexpected X2 asset: " + name)
    return path


def _curve(z_m, diameter_m):
    z = np.asarray(z_m, dtype=np.float64)
    d = np.asarray(diameter_m, dtype=np.float64)
    _require(z.ndim == 1 and z.size >= 2 and z.shape == d.shape, "C3 must be a pair of vectors")
    _require(np.array_equal(z, np.r_[.6, 1.3, np.arange(2, z.size)]), "C3 must use the complete ordered grid")
    _require(np.isfinite(d).all() and np.all((0 <= d) & (d < 2)), "C3 diameters must be in metres")
    # Reproduce the existing D serialization exactly, including Python's decimal rounding.
    return [(float(h), float(f"{float(value):.7f}")) for h, value in zip(z, d, strict=True)]


class _SourceOnly(SourceFileLoader):
    """Use only the verified source and leave the historical directory read-only."""
    def get_code(self, fullname):
        data = self.get_data(self.path)
        _require(hashlib.sha256(data).hexdigest() == CODE, "Changed X2 source")
        return self.source_to_code(data, self.path)


class X2:
    def __init__(self, asset_dir=None):
        _require(__debug__, "Run without -O so the locked model's checks remain active")
        root = (Path(asset_dir) if asset_dir is not None else
                Path(__file__).resolve().parent.parent / "X2_1228" / "cpu_8_11")
        path = _verified(root, "x2.py", CODE)
        weights = _verified(root, "deployment.json", WEIGHTS)
        loader = _SourceOnly("x2_frozen_1228", str(path))
        spec = importlib.util.spec_from_file_location(loader.name, path, loader=loader)
        self.module = importlib.util.module_from_spec(spec)
        loader.exec_module(self.module)
        self.model = self.module.load_model(weights)
        _require(self.model["mask"] == "deploy" and self.model["excluded_groups"] == [],
                 "Expected the all-training X2 correction")

    def predict(self, source, z_m, c3_m, maxZ=None, whorl=None):
        """Return X2 diameters in metres on exactly z_m. One tree per call.

        z_m and c3_m are the complete D profile. For FI pass raw maximum Z (metres)
        and the unmodified mapping from the full Whorl1 infer.predict_laz or FI archive.
        NO and SE require only the C3 profile. No labels or tree identifiers are used.
        """
        _require(source in ("FI", "NO", "SE"), "Unknown acquisition")
        curve = _curve(z_m, c3_m)
        H, signal = None, None
        if source == "FI":
            _require(maxZ is not None and whorl is not None, "FI requires maxZ and Whorl1")
            H = float(maxZ)
            _require(math.isfinite(H) and 0 < H < 100 and curve[-1][0] >= H,
                     "Missing top or inconsistent C3 and cloud heights")
            if "maxZ" in whorl:
                _require(float(whorl["maxZ"]) == H, "Mismatched Whorl1 height")
            if "source" in whorl:
                _require(str(whorl["source"]) == "FI", "Expected Finnish Whorl1 output")
            n = math.ceil(100 * H) + 1
            if "z_m" in whorl:
                _require(np.array_equal(whorl["z_m"], np.arange(n) / 100.), "Wrong Whorl1 grid")
            keys = ("event", "p", "counted")
            _require(all(k in whorl for k in keys), "Need raw Whorl1 event, p and counted")
            signal = {k: np.asarray(whorl[k], dtype=np.float64) for k in keys}
            _require(all(a.shape == (n,) and np.isfinite(a).all() for a in signal.values()),
                     "Invalid raw Whorl1 arrays")
        try:
            out = self.module.predict(source, curve, H, signal, self.model)
        except AssertionError as exc:
            raise ValueError("Input rejected by locked X2") from exc
        _require([h for h, _ in out] == [h for h, _ in curve], "Unexpected X2 grid")
        result = np.array([d for _, d in out], dtype=np.float64)
        _require(np.isfinite(result).all() and np.all((0 <= result) & (result < 2)), "Invalid X2 result")
        return result
