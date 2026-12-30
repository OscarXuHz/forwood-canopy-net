"""Assemble W29 exclusively from the current run. All lengths are in metres."""
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

BRANCH = "branch_references.csv"
STEM = "stem_references.csv"
PARENT = "canopy_fusion_M29.zip"
CANDIDATE = "canopy_fusion_W29.zip"
RECEIPT = "W29.json"
AUDIT = "stem_audit"

# M29 core/support.py, signed implementation, readback and identity records.
DATA_HASH = "e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461"
IMPLEMENTATION = "8777d8a1ef63cd2f1e66a5d98515dcd89ca0df4be94e6104e6da4dd81e6ad8ef"
PARENT_HASH = "eab825486157bf20b60f6bf870c1ae8f328994b7b7f8aee3b925935f630540a8"
BRANCH_HASH = "5484e1b9a3b9da3a577f5426468e0cdf6d5c842d8521d791db0fb5a9c4bf6f2a"
OLD_STEM_HASH = "5775d86b8d2188369bdcdf3bcd73761daae710432e5958b40323788b733a8760"
ROSTER = "6d061c05d360d329c51f9c4bdc4923b5983208f74497cefe50f148332f0acdd7"
TRAINED = "113f117ac9de3d49eb1f04daca72833282c1173f36d7578428416bd22e3dc2cb"
REPLICA = "1d1d3be9d181d96ab35a0c6ea19bd63ea040596d1e5171820a84bd7fdedf38a1"
TREES = {"FI": 45, "NO": 7, "SE": 12}
LEVELS = {"FI": 1278, "NO": 211, "SE": 220}
WHORLS = {"FI": 1683, "NO": 750, "SE": 724}
PARENT_COUNTS = {"files": 1391, "arrays": 16069, "values": 297848778}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    require(not path.is_symlink() and path.is_file(), "Expected a regular file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preflight(src, dataset):
    require(digest(src / "parent/IMPLEMENTATION.sha256") == IMPLEMENTATION,
            "Wrong parent implementation")
    require(digest(dataset) == DATA_HASH, "Wrong official v2 ZIP")


def unpack(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        require(z.namelist() == [BRANCH, STEM] and not z.comment, "ZIP layout")
        for item in z.infolist():
            require(item.date_time == (1980, 1, 1, 0, 0, 0)
                    and item.compress_type == zipfile.ZIP_DEFLATED
                    and not item.comment and not item.extra, "ZIP metadata")
        return z.read(BRANCH), z.read(STEM)  # Full reads verify both CRCs.


def package(branch, stem):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in ((BRANCH, branch), (STEM, stem)):
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    blob = buf.getvalue()
    require(unpack(blob) == (branch, stem), "ZIP round trip")
    return blob


def rows(data, header, count):
    lines = data.decode("ascii").split("\n")
    require(len(lines) == count + 2 and lines[0] == header and not lines[-1]
            and b"\r" not in data, "CSV header, row count or line breaks")
    return iter(lines[1:-1])


def validate(branch, old, stem, info):
    """Follow the signed parent grid and independently reconstruct it from tops."""
    keys = sorted(info, key=lambda name: name + ".laz")
    fingerprint = sha(json.dumps(sorted(keys), separators=(",", ":")).encode())
    require(len(keys) == 64 and fingerprint == ROSTER, "Tree roster")
    events = rows(branch, "TreeID,Z,whorl_number", 3157)
    before = rows(old, "TreeID,Z,D", 1709)
    after = rows(stem, "TreeID,Z,D", 1709)
    trees, levels, whorls, changed = (Counter() for _ in range(4))
    grid = hashlib.sha256()
    for key in keys:
        item = info[key]
        source = "FI" if key.isdigit() else "NO" if key.startswith("plot") else "SE"
        top, n = item["top"], item["points"]
        require(item["source"] == source and math.isfinite(top) and top > 0
                and math.ceil(top) + 3 == item["grid"] <= 1709
                and type(n) is int and 0 < n <= 3157, "Parent tree metadata")
        trees[source] += 1
        last = -1.0
        for i in range(1, n + 1):
            name, z, number = next(events, "").split(",")
            h = float(z)
            require(name == key and number == str(i) and z == f"{h:.6f}"
                    and last < h and 0 <= h <= top + .010001, "Whorl order or height")
            last = h
            whorls[source] += 1
        heights = [.6, 1.3, *range(2, math.ceil(top) + 3)]
        for h in heights:
            prefix = f"{key},{h:.6f},"
            a, b = next(before, ""), next(after, "")
            require(a.startswith(prefix) and b.startswith(prefix)
                    and re.fullmatch(r"[01]\.\d{7}", b[len(prefix):]), "Stem grid or D")
            grid.update((prefix[:-1] + "\n").encode("ascii"))
            levels[source] += 1
            changed[source] += a != b
    require(not any(next(it, None) is not None for it in (events, before, after)),
            "Extra CSV rows")
    require(trees == TREES and levels == LEVELS and whorls == WHORLS, "Source totals")
    return dict(trees=trees, stem_rows=levels, whorl_rows=whorls, roster=fingerprint,
                grid_sha256=grid.hexdigest(), changed_stem_rows=changed)


def audit_files(out, info, stem):
    """Do not follow links or omit hidden files. Bind every attachment by name."""
    import numpy as np

    audit = out / AUDIT
    require(audit.is_dir() and not audit.is_symlink(), "Missing stem audit")
    files = {}
    for p in sorted(audit.rglob("*")):
        require(not p.is_symlink(), "Linked audit entry")
        if p.is_dir():
            require(any(p.iterdir()), "Empty audit directory")
            continue
        require(p.is_file() and p.stat().st_nlink == 1, "Non-independent audit file")
        files[p.relative_to(out).as_posix()] = [digest(p), p.stat().st_size]
    expected = {AUDIT + "/index.json"}
    for i in range(64):
        expected.update((f"{AUDIT}/trees/{i:03d}.csv", f"{AUDIT}/arrays/{i:03d}.npz"))
    require(files.keys() == expected and all(size > 0 for _, size in files.values()),
            "Incomplete or unexpected stem audit")
    require(isinstance(json.loads((audit / "index.json").read_bytes()), dict), "Audit index")
    lines = rows(stem, "TreeID,Z,D", 1709)
    for i, key in enumerate(sorted(info, key=lambda s: s + ".laz")):
        item = info[key]
        n = item["grid"]
        fields = {"z", "H", "T", "D", "parent_C", "y"}
        if item["source"] == "FI":
            fields.add("s2")
        with np.load(audit / f"arrays/{i:03d}.npz", allow_pickle=False) as archive:
            require(len(archive.files) == len(fields) and set(archive.files) == fields,
                    "Stem array fields")
            arrays = {k: archive[k] for k in fields}
        require(all(v.dtype.kind in "biuf" and np.isfinite(v).all() for v in arrays.values()),
                "Non-numeric or non-finite audit data")
        require(arrays["H"].size == 1 and arrays["H"].item() == item["top"]
                and arrays["D"].shape == (n, 4) and arrays["parent_C"].shape == (n,)
                and arrays["T"].ndim == 2 and arrays["T"].shape[1] == 9
                and arrays["z"].shape == arrays["y"].shape == (n,)
                and ("s2" not in fields or arrays["s2"].shape == (n,)), "Stem array layout")
        for h, d in zip(arrays["z"], arrays["y"], strict=True):
            require(next(lines) == f"{key},{h:.6f},{d:.7f}", "Stem audit vs submission")
    require(next(lines, None) is None, "Incomplete stem audit grid")
    return files


def compose(out, *, completed):
    require(not out.is_symlink() and out.is_dir(), "Output directory")
    expected = {"parent", STEM, AUDIT}
    if completed:
        expected.update((CANDIDATE, RECEIPT))
    require({p.name for p in out.iterdir()} == expected, "Unexpected output layout")
    parent = out / "parent"
    require(parent.is_dir() and all(not p.is_symlink() for p in out.iterdir()),
            "Linked output")
    for name in expected - {"parent", AUDIT}:
        p = out / name
        require(p.is_file() and p.stat().st_nlink == 1, "Non-independent output file")
    for sub in ("core", "checks"):
        require((parent / sub).is_dir() and not (parent / sub).is_symlink(), "Parent layout")
    inventory = parent / "FILES.json"
    inventory_hash = digest(inventory)
    files = json.loads(inventory.read_bytes())
    require(len(files) == PARENT_COUNTS["files"], "Incomplete parent inventory")
    for name in (PARENT, "fit.json", "checks/trees.json", "core/TRAINED.sha256",
                 "core/REPLICA.sha256"):
        p = parent / name
        require([digest(p), p.stat().st_size] == files[name], "Stale parent inventory")
    require(files[PARENT][0] == PARENT_HASH and files["core/TRAINED.sha256"][0] == TRAINED
            and files["core/REPLICA.sha256"][0] == REPLICA, "Parent signatures")
    require(json.loads((parent / "fit.json").read_bytes())["dataset"] == DATA_HASH,
            "Parent dataset")
    blob = (parent / PARENT).read_bytes()
    require(sha(blob) == PARENT_HASH, "M29 ZIP")
    branch, old = unpack(blob)
    require(sha(branch) == BRANCH_HASH and sha(old) == OLD_STEM_HASH, "M29 CSV hashes")
    stem = (out / STEM).read_bytes()
    info = json.loads((parent / "checks/trees.json").read_bytes())
    checks = validate(branch, old, stem, info)
    candidate = package(branch, stem)
    checks.update(dataset=DATA_HASH, implementation=IMPLEMENTATION, candidate=sha(candidate),
                  bytes=len(candidate), parent=PARENT_HASH, parent_inventory=inventory_hash,
                  trained=TRAINED, replica=REPLICA, parent_stem=OLD_STEM_HASH,
                  tables={k: dict(sha256=sha(v), bytes=len(v), rows=v.count(b"\n") - 1)
                          for k, v in ((BRANCH, branch), (STEM, stem))},
                  audit=audit_files(out, info, stem))
    receipt = (json.dumps(checks, sort_keys=True, indent=1, allow_nan=False) + "\n").encode()
    return candidate, receipt


def build(out):
    candidate, receipt = compose(out, completed=False)
    for name, payload in ((RECEIPT, receipt), (CANDIDATE, candidate)):
        with (out / name).open("xb") as f:
            f.write(payload)
        require((out / name).read_bytes() == payload, "Output readback")
    return sha(candidate)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -B mpackage.py OUT")
    print("W29", build(Path(sys.argv[1])))
