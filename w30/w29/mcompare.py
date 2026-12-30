"""Read-only W29 comparison. Emit a single JSON document on success."""
import json
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import mpackage as pkg
from mpackage import require

SRC = Path(__file__).resolve().parent


def compare_parent(a, b):
    """Call the signed M29 comparator in this interpreter, with assertions enabled."""
    require(__debug__, "Run the comparator without optimization")
    parent = SRC / "parent"
    require(pkg.digest(parent / "compare_runs.py") ==
            "81f26148ef3aca547af875d440b998fb98bea8b9a01a1e194a6ef6ce0cad7658"
            and pkg.digest(parent / "inventory.py") ==
            "785d7e0e960c73439b225eceff9bcb29788fcd271dc75a800d05257167b32e5a",
            "Wrong parent comparator")
    sys.path.insert(0, str(parent))
    try:
        import compare_runs
        import inventory
        for mod in (compare_runs, inventory):
            require(Path(mod.__file__).resolve().parent == parent, "Parent import mismatch")
        return compare_runs.compare(a, b)
    finally:
        sys.path.pop(0)


def compare_file(a, b, name, totals):
    x, y = a / name, b / name
    require(not x.samefile(y), "Shared file: " + name)
    with x.open("rb") as left, y.open("rb") as right:
        while True:
            data = left.read(1 << 20)
            require(data == right.read(1 << 20), "Bytes differ: " + name)
            if not data:
                break
    totals["files"] += 1
    totals["bytes"] += x.stat().st_size

    def array(u, v):
        require(u.shape == v.shape and u.dtype == v.dtype and u.dtype.kind in "biuf"
                and np.isfinite(u).all() and u.tobytes() == v.tobytes(),
                "Invalid or different numeric array: " + name)
        totals["arrays"] += 1
        totals["values"] += int(u.size)

    if name.endswith(".npy"):
        array(np.load(x, allow_pickle=False), np.load(y, allow_pickle=False))
    if name.endswith(".npz"):
        with zipfile.ZipFile(x) as z:
            keys = z.namelist()
            require(keys and len(keys) == len(set(keys)) and all(k.endswith(".npy") for k in keys),
                    "Invalid NPZ members: " + name)
        with np.load(x, allow_pickle=False) as u, np.load(y, allow_pickle=False) as v:
            require(u.files == v.files, "NPZ fields differ: " + name)
            for key in u.files:
                array(u[key], v[key])


def verify(out):
    candidate, receipt = pkg.compose(out, completed=True)
    require((out / pkg.CANDIDATE).read_bytes() == candidate, "W29 ZIP readback")
    require((out / pkg.RECEIPT).read_bytes() == receipt, "W29 receipt readback")
    return json.loads(receipt)


def compare(a, b):
    require(__debug__ and not a.samefile(b) and a.resolve() not in b.resolve().parents
            and b.resolve() not in a.resolve().parents, "Two separate runs required")
    one, two = verify(a), verify(b)
    require(one.keys() == two.keys() and one["audit"].keys() == two["audit"].keys(),
            "Run layouts differ")
    extra = dict(files=0, bytes=0, arrays=0, values=0)
    for name in (pkg.CANDIDATE, pkg.STEM, *sorted(one["audit"]), pkg.RECEIPT, "parent/FILES.json"):
        compare_file(a, b, name, extra)
    require(one == two, "Receipts differ")
    parent = compare_parent(a / "parent", b / "parent")
    require(parent["candidate"] == pkg.PARENT_HASH and parent["inventory"] == one["parent_inventory"]
            and parent["byte_comparison"] == "identical" and parent["independent_files"],
            "Parent comparison failed")
    require(all(parent["totals"][k] == v for k, v in pkg.PARENT_COUNTS.items()),
            "Incomplete parent files or arrays")
    # M29 checks corresponding paths. Also exclude links across different names.
    names = json.loads((a / "parent/FILES.json").read_bytes())
    def identities(root):
        for name in (*names, "FILES.json"):
            stat = (root / "parent" / name).stat()
            yield stat.st_dev, stat.st_ino
    require(set(identities(a)).isdisjoint(identities(b)), "Shared parent file")
    totals = {k: extra[k] + parent["totals"][k] for k in extra}
    return dict(candidate=one["candidate"], inventory=pkg.digest(a / pkg.RECEIPT),
                byte_comparison="identical", independent_files=True, totals=totals,
                tables=one["tables"], trees=one["trees"], grid_sha256=one["grid_sha256"],
                changed_stem_rows=one["changed_stem_rows"], parent=parent,
                outer_including_parent_inventory=extra)


def main(args):
    if len(args) != 2:
        raise SystemExit("Usage: python -B mcompare.py OUT_A OUT_B")
    print(json.dumps(compare(Path(args[0]), Path(args[1])), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1:])
