"""W29 stem stage. Run once in the completed parent's core directory."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

HEADER = b"TreeID,Z,D\n"
TREES = {"FI": 45, "NO": 7, "SE": 12}
LEVELS = {"FI": 1278, "NO": 211, "SE": 220}
COLUMNS = ("C3", "Cv2", "S3", "X2")
PARENT_COLUMNS = ("D", "C", "S3", "X2")

# Exact FI training calibration. Coefficients come from the signed parent.
CALIBRATION_SHA = "00586b4301b59973c6eeab676370b1ac25d81a3914b5e6ad8a607c464ff521dd"
ACTIVE_SHA = "3f8d47a02ba4e07025684c6a1a41afe09b2be54f71fa036ba2f80af351ff6f58"
FI_KERNEL = (
    0.0, 0.00150871183285398, 0.0032164252223354254, 0.004510669829029378,
    0.00509878227246512, 0.005242642575012961, 0.005328813605310666, 0.005227334096755238,
    0.004629803107412963, 0.003845010974343582, 0.003447118516475192, 0.0034571801521450928,
    0.0035224552527731833, 0.003318674217605431, 0.0026105245636819903, 0.0016016290863842522,
    0.0009362098144262233, 0.0009857772307538786, 0.001484840168164162, 0.0019667273857446356,
    0.0023584475261556794, 0.002762791902221948, 0.002919109485346473, 0.0025907775413707345,
    0.0019626409440861, 0.0031197810506856604, 0.002062788397968583, 0.0017734734177366077,
    0.0019067505050787957, 0.0031413583830358764, 0.004964982206711277, 0.006322566345022756,
    0.006681621495005838, 0.006077766563602077, 0.005151614427374678, 0.0051457936673444974,
    0.0068246204905212104, 0.00962087254771983, 0.012255182757614034, 0.013974016451918307,
    0.014823210445372305, 0.015105939767858468, 0.01530642799337207, 0.015602256277670356,
    0.015032947518638097, 0.013403531448078886, 0.013107895883340319, 0.01701364754103282,
    0.02669946403452315, 0.04236275743870205, 0.06120670032213003, 0.07392687980984494,
    0.07719420533605015, 0.07066716065479366, 0.05863599613334889, 0.04718378317511665,
    0.03907796643894489, 0.0321107665943536, 0.02430646631391806, 0.017516161105342973,
    0.013788474065900766, 0.012257275084878057, 0.011154441633781747, 0.0094454573885693,
    0.006712777449467975, 0.0037371345348965815, 0.001989445855655722, 0.00191356756558106,
    0.002639715854514066, 0.0032088709977938787, 0.0035376712892335187, 0.003815284055449355,
    0.0037152302540773303, 0.0030413475485656432, 0.0021261943560932747, 0.0031197810506856604,
    0.0019041123673556152, 0.0015107366151089607, 0.0014981611111333404, 0.0022747767601294243,
    0.003309988137807518, 0.003875121308239754, 0.003758412090940783, 0.0031309706539768257,
    0.0024242891422939644, 0.0022053401431476423, 0.0026540190796471375, 0.0033803065708204807,
    0.0038700577129307475, 0.003941389255669266, 0.0037058026113430767, 0.0033159379978225886,
    0.0029155100939756333, 0.0025399021847370353, 0.002049947388905195, 0.0014892812720087639,
    0.0011398170333339406, 0.001085977502619116, 0.0011124776681051315, 0.0008645460701775933,
    0.0,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return sha256(b).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def signature(a):
    """Shape plus C-order values. The ordered raw cloud itself is never exported."""
    x = np.ascontiguousarray(a, dtype="<f8")
    h = sha256(canonical(x.shape) + b"\0")
    h.update(memoryview(x).cast("B"))
    return h.hexdigest()


def write_new(p, b):
    with p.open("xb") as f:
        f.write(b)


def f64(a, shape, label):
    require(isinstance(a, np.ndarray) and a.dtype == np.float64 and
            a.shape == shape and np.isfinite(a).all(), label)
    return a


def seven(a):
    return np.array([float(format(v, ".7f")) for v in a])


def diameter(a, shape, label, *, rounded=True):
    f64(a, shape, label)
    require(((0 <= a) & (a < 2)).all(), label + " range")
    if rounded:
        require(np.array_equal(a, seven(a)), label + " precision")
    return a


def calibration(fi_se, no):
    # Match the projection used by the registered three-column deployment.
    fields = {"FI": {"coef": fi_se["FI"]["coef"], "kernel": FI_KERNEL},
              "SE": {"coef": fi_se["SE"]["coef"]},
              "NO": {k: no[k] for k in ("coef", "mean", "sd", "mode")}}
    require(sha(canonical(fields)) == ACTIVE_SHA, "Unexpected Cv2 parameters")
    return np.asarray(FI_KERNEL), np.asarray(fields["FI"]["coef"])


def decode(raw):
    import laspy
    return laspy.read(BytesIO(raw), laz_backend=laspy.LazBackend.Lazrs).xyz


def geometry(geo, xyz, H, sparse):
    """Follow s1_runtime.parent_geometry through trace. Keep raw XYZ untouched."""
    f64(xyz, (len(xyz), 3), "XYZ")
    require(len(xyz) and xyz.flags.f_contiguous and xyz[:, 2].max() == H,
            "Cloud order, layout or height")
    centered = xyz.copy(order="K")
    centered[:, :2] -= centered[:, :2].mean(axis=0)
    r = geo.profile(centered)
    R = np.asarray(r[0]), r[1], float(r[2]), float(r[3])
    require(R[2] == H, "Profile top")
    T = geo.trace(centered, H, sparse)
    levels = np.arange(.4, H, .25)
    f64(T, (len(levels), 9), "Cylinder track")
    require(np.array_equal(T[:, 0], levels) and np.isin(T[:, 6], (0., 1.)).all(),
            "Cylinder levels or validity")
    return R, T


def fi_cv2(xyz, z, d, parent_c, trained_kernel, registered):
    """Re-evaluate the two FI kernels on one stable height ordering and one track."""
    from c_v2 import track, signal
    kernel, beta = registered
    if not (d > 0).any():
        require(np.array_equal(d, parent_c), "Empty FI profile")
        return d.copy()
    pts = xyz[np.argsort(xyz[:, 2], kind="stable")]
    obs = track.track(pts, z, d) or {"zz": np.empty(0)}

    def evaluate(k):
        X = signal.feats(True, z, d, obs, k)
        return np.where(d > 0, d + X @ beta / 1000, d)

    require(np.array_equal(seven(evaluate(trained_kernel)), parent_c), "Parent FI Cv2")
    raw = evaluate(kernel)
    require((raw[raw != d] > .005).all(), "FI Cv2 corrected diameter")
    return seven(raw)


def fi_profile(b, z):
    """Check all five aligned folds. The mean crosses this boundary unrounded."""
    n = len(z)
    original = b["original_grid"]
    require(original.ndim == 1 and np.array_equal(original[:n], z)
            and np.array_equal(b["z"], z), "FI S2 alignment")
    folds = diameter(b["S2_folds"], (5, n), "S2 folds", rounded=False)
    s2 = diameter(b["S2"], (n,), "S2", rounded=False)
    require(np.array_equal(folds.mean(0, dtype=np.float64), s2), "FI S2 mean")
    return s2


def prepare(t, m, receipt, xyz_from, geo, s3_predict, trained_kernel, registered):
    """Use the C8 table and fresh members only. The mixed M29 stem is never an input."""
    s, raw, table, z, d, H = m.inputs(t)
    require(s in TREES and s == receipt["source"] and sha(raw) == receipt["input"]
            and H == receipt["top"] and 3 < H <= 55, "Cloud identity")
    grid = np.r_[.6, 1.3, np.arange(2., math.ceil(H) + 3.)]
    n = len(grid)
    f64(table, (n, 2), "C8 stem table")
    require(n == receipt["grid"] and np.array_equal(grid, z)
            and np.array_equal(table, np.column_stack((z, d))), "C8 grid")
    diameter(d, (n,), "C3")
    a, x = m.get("s1s3", t), m.get("x2c", t)
    require(all(np.array_equal(v["z"], z) for v in (a, x)), "Member grid")
    parent_c = diameter(x["C"], (n,), "Parent Cv2")
    s3 = diameter(a["S3"], (n,), "S3")
    x2 = diameter(x["X2"], (n,), "X2")
    xyz = xyz_from(raw)
    R, T = geometry(geo, xyz, H, s == "NO")
    require(np.array_equal(s3_predict(table, R, T), np.column_stack((z, s3))),
            "S3 does not match the rebuilt geometry")
    if s == "FI":
        c = fi_cv2(xyz, z, d, parent_c, trained_kernel, registered)
        s2 = fi_profile(m.get("s2", t), z)
    else:
        require(np.array_equal(x2, d), "Non-FI X2 must copy C3")
        c = parent_c
        s2 = None
    D = np.column_stack((d, diameter(c, (n,), "Cv2"), s3, x2))
    return (s, xyz, z, H, T, D, s2), parent_c


def encode_tree(t, z, y):
    return b"".join(f"{t},{h:.6f},{v:.7f}\n".encode("ascii") for h, v in zip(z, y, strict=True))


def attachment(t, inputs, parent_c, combine):
    s, xyz, z, H, T, D, s2 = inputs
    for a in (xyz, z, T, D, s2):
        if a is not None:
            a.flags.writeable = False
    y = diameter(combine(s, xyz, z, H, T, D, s2), z.shape, "Final stem")
    arrays = dict(z=z, H=np.asarray(H), T=T, D=D, parent_C=parent_c, y=y)
    if s2 is not None:
        arrays["s2"] = s2
    buf = BytesIO()
    np.savez(buf, **arrays)
    rows = encode_tree(t, z, y)
    info = dict(source=s, points=len(xyz), xyz_sha256=signature(xyz), top=H,
                rows=len(z), trace_rows=len(T), csv_sha256=sha(HEADER + rows),
                array_sha256=sha(buf.getvalue()), cv2_different_rows=int(np.sum(D[:, 1] != parent_c)))
    return rows, buf.getvalue(), info


def checked(root, inventory, name):
    p = root / name
    require(not p.is_symlink() and p.resolve(strict=True) == p and p.is_file(),
            "Invalid parent material")
    b = p.read_bytes()
    require([sha(b), len(b)] == inventory[name], "Parent material changed")
    return b


def run(out, m, xyz_from, geo, s3_predict, registered, combine):
    """Validate the fresh parent and calculate all trees before creating any output."""
    parent = out / "parent"
    audit = out / "stem_audit"
    final = out / "stem_references.csv"
    require(all(not p.exists() and not p.is_symlink() for p in (audit, final)),
            "Use a fresh output directory")
    index = parent / "FILES.json"
    require(index.resolve(strict=True) == index, "Linked parent inventory")
    inventory = json.loads(index.read_bytes())
    summary = json.loads(checked(parent, inventory, "checks/summary.json"))
    records = json.loads(checked(parent, inventory, "checks/trees.json"))
    fit = json.loads(checked(parent, inventory, "fit.json"))
    blob = checked(parent, inventory, "height_kernel.npy")
    require(sha(blob) == fit["height_kernel"], "Kernel not bound to training")
    k = f64(np.load(BytesIO(blob), allow_pickle=False), (101,), "Regenerated kernel")
    require(np.min(k) >= 0 and abs(k.sum() - 1) < 1e-12, "Invalid FI kernel")
    original = registered[0]
    kernel_info = dict(calibration_sha256=CALIBRATION_SHA, active_sha256=ACTIVE_SHA,
                       parent_file_sha256=sha(blob),
                       registered_f64le=sha(original.astype("<f8").tobytes()),
                       parent_f64le=sha(k.astype("<f8").tobytes()),
                       different_elements=int(np.sum(k != original)),
                       max_abs=float(np.max(np.abs(k - original))))
    ids = tuple(m.QUERY)
    require(len(ids) == 64 == len(records) and set(ids) == set(records)
            and sha(canonical(sorted(ids))) == summary["roster"], "Tree roster")
    require(summary["trees"] == TREES and summary["stem_rows"] == LEVELS,
            "Parent source totals")
    trees, levels = Counter(), Counter()
    parts = {key: sha256(HEADER) for key in PARENT_COLUMNS}
    rows, attachments, entries = [], [], []
    for i, t in enumerate(ids):
        require(not (out / "STOP").exists() and not (out.parent / "STOP").exists(), "Stop")
        require(t.isascii() and t and not any(c in t for c in ",\r\n/\\") and t not in (".", ".."),
                "Invalid tree key")
        record = records[t]
        names = ["x2c", "s1s3"] + (["s2"] if record["source"] == "FI" else [])
        pins = {n: sha(checked(parent, inventory, f"members/{n}/{t}.npz")) for n in names}
        inputs, c = prepare(t, m, record, xyz_from, geo, s3_predict, k, registered)
        s, _, z, _, _, D, _ = inputs
        for name, col in zip(PARENT_COLUMNS, (D[:, 0], c, D[:, 2], D[:, 3]), strict=True):
            for h, d in zip(z, col, strict=True):
                parts[name].update(f"{t},{h:.7f},{d:.7f}\n".encode("ascii"))
        block, arr, info = attachment(t, inputs, c, combine)
        rows.append(block)
        attachments.append(arr)
        entries.append(dict(info, tree=t, ordinal=i, raw_sha256=record["input"], members=pins))
        trees[s] += 1
        levels[s] += len(z)
    hashes = {name: h.hexdigest() for name, h in parts.items()}
    require(all(summary["members_at_seven_places"][name] == value for name, value in hashes.items()),
            "Parent seven-place columns or order changed")
    require(trees == TREES and levels == LEVELS, "Incomplete W29 table")
    whole = HEADER + b"".join(rows)
    require(whole.count(b"\n") == 1710 and b"\r" not in whole, "Output rows")
    report = dict(columns=COLUMNS, units="metres", parent_seven_sha256=hashes,
                  fi_kernel=kernel_info, trees=entries, rows=dict(levels), csv_sha256=sha(whole))
    audit.mkdir()
    (audit / "trees").mkdir()
    (audit / "arrays").mkdir()
    for i, (block, arr) in enumerate(zip(rows, attachments, strict=True)):
        write_new(audit / "trees" / f"{i:03d}.csv", HEADER + block)
        write_new(audit / "arrays" / f"{i:03d}.npz", arr)
    write_new(audit / "index.json", canonical(report) + b"\n")
    write_new(final, whole)
    return report


def main(out):
    require(__debug__ and os.environ.get("C8_PHASE") == "blind" and sys.dont_write_bytecode,
            "Use the W29 reproduction script")
    require(out.is_absolute() and out.resolve(strict=True) == out
            and Path.cwd() == out / "parent/core", "Wrong output or working directory")
    import members as m
    import s3_stem
    from stem_ports import joint_geometry as geo
    from c_v2 import predict as cv
    from mcombine import combine

    src = Path(__file__).resolve().parent
    require(m.ROOT == src / "parent" and m.SRC == src / "parent/core"
            and Path(geo.__file__).resolve() == out / "parent/runtime/one/stem_ports/joint_geometry.py"
            and Path(s3_stem.__file__).resolve() == src / "parent/s3_stem/__init__.py"
            and Path(cv.__file__).resolve() == src / "parent/c_v2/predict.py",
            "Unexpected parent imports")
    m.guard()
    report = run(out, m, decode, geo, s3_stem.predict, calibration(cv.FI_SE, cv.NO), combine)
    print("W29 stems", len(report["trees"]), sum(report["rows"].values()), report["csv_sha256"])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -B mstem.py ABSOLUTE_NEW_RUN_ROOT")
    main(Path(sys.argv[1]))
