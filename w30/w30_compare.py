"""Verify two independently regenerated W30 runs and their W29 ancestors."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import w30_run as release
from w30_run import pkg, u, need


def files(root):
    ids = set()
    for p in root.rglob("*"):
        need(not p.is_symlink(), "Linked output")
        if p.is_dir():
            continue
        s = p.stat()
        key = (s.st_dev, s.st_ino)
        need(p.is_file() and s.st_nlink == 1 and key not in ids, "Duplicate or shared artifact")
        ids.add(key)
    return ids


def compare(a, b):
    implementation = release.integrity()
    need(not a.samefile(b) and not a.is_relative_to(b) and not b.is_relative_to(a), "Independent runs required")
    first = release.verify(a, implementation)
    second = release.verify(b, implementation)
    need(first == second and files(a).isdisjoint(files(b)), "Receipts or independence")
    parent = release.compare.compare(a / "w29", b / "w29")
    need(parent["candidate"] == release.PARENT and parent["tables"][u.BRANCH] == first["tables"][u.BRANCH]
         and parent["inventory"] == first["parent_inventory"] and parent["grid_sha256"] == first["grid_sha256"]
         and parent["totals"]["files"] == 1524 and parent["byte_comparison"] == "identical"
         and parent["independent_files"] is True, "Parent verification")
    outer = dict(files=0, bytes=0, arrays=0, values=0)
    for name in u.FILES:
        release.compare.compare_file(a, b, name, outer)
    need(outer["files"] == len(u.FILES) == 7 and outer["arrays"] == 8
         and outer["values"] > first["replay"]["feature_values"] + 1709, "Missing numeric material")
    total = {k: v + parent["totals"][k] for k, v in outer.items()}
    need(implementation == release.integrity(), "Source changed during comparison")
    return dict(candidate=first["candidate"], inventory=pkg.digest(a / u.INDEX), implementation=implementation,
                independent_files=True, byte_comparison="identical", totals=total, outer=outer,
                tables=first["tables"], trees=first["trees"], grid_sha256=first["grid_sha256"],
                changed_stem_rows=first["changed_stem_rows"], training=first["training"],
                parameters=first["parameters"], replay=first["replay"], parent=parent)


if __name__ == "__main__":
    need(len(sys.argv) == 3 and not any(Path(s).is_symlink() for s in sys.argv[1:]),
         "Usage: python -B w30_compare.py OUT_A OUT_B")
    print(json.dumps(compare(*(Path(s).resolve(strict=True) for s in sys.argv[1:])),
                     sort_keys=True, allow_nan=False))
