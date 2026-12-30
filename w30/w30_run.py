"""Rebuild S only from the official training partition. Attach it to a fresh W29 run."""
import io
import json
import os
from pathlib import Path
import sys
import zipfile

SRC = Path(__file__).resolve().parent
sys.path[:0] = [str(SRC), str(SRC / "w29")]
import w30_io as u
import s10_core as core
import model_s as estimator
import mcompare as compare
import mpackage as pkg
from refit_s import need

BASE = "ST_WhorlDetection_StemEstimation/"
DATA = "e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461"
REF = "7736748d16940ea26afe97c8be14ce6db69a4a4d36459f39fc2f8cba1d49e349"
PARENT = "2891445162c993f2d4a45f63f1b6db2d9ded7fbffceed1d276f271cfd88ceeb7"
WHORLS = "5484e1b9a3b9da3a577f5426468e0cdf6d5c842d8521d791db0fb5a9c4bf6f2a"
SIGNED = {
    "model_s.py": "db2e23719c34c86635a1dcb289474a524917b43789fe77593540b90680ce6c1b",
    "candidate_s.py": "a87e315356d419fd8c024b59aad396e66f5839137b486aa7e8bc4b21109a379a",
    "io_release.py": "53318de8a2a0e774c0f4cba1600f349ebf13291b776e69e1fa04b548fb288191",
    "refit_s.py": "85c7fa14d5ea99ba82d7fecd679d968b5725a09f7de19e43c03c39a69c0b2eb5",
    "s10_core.py": "2537833069814c20ee37386f5a14a88b31772d9618263509c3174699c1c6d7e0",
    "w29/IMPLEMENTATION.sha256": "0875be55a6377d1a977689b3148e675ef22aba1269c85f495bd4b429cbaf14da",
}


def integrity():
    need(__debug__ and sys.dont_write_bytecode, "Run with -B and without optimization")
    for module in (u, core, estimator, u.candidate_s, u.fmt, core.refit_s):
        need(Path(module.__file__).resolve().parent == SRC, "Unexpected component import")
    for module in (pkg, compare):
        need(Path(module.__file__).resolve().parent == SRC / "w29", "Unexpected parent import")
    for name, pin in SIGNED.items():
        need(pkg.digest(SRC / name) == pin, "Wrong source version")
    manifest = SRC / "IMPLEMENTATION.sha256"
    names = set()
    for line in u.read(manifest).decode("ascii").splitlines():
        pin, name = line.split("  ")
        p = SRC / name
        need(name not in names and p.resolve(strict=True) == p and p.is_relative_to(SRC)
             and pkg.digest(p) == pin, "Implementation check failed")
        names.add(name)
    need(set(SIGNED) | {"w30_io.py", "w30_run.py", "w30_compare.py", "reproduce.sh"} <= names,
         "Incomplete implementation")
    return pkg.digest(manifest)


def check_root(out):
    need(out.is_absolute() and out.resolve(strict=True) == out and out.is_dir()
         and not out.is_relative_to(SRC) and not SRC.is_relative_to(out), "Unexpected run path")
    for p in (out.parent, out, out / "w29", out / "w29/parent"):
        need(not os.path.lexists(p / "STOP"), "Stop")


def layout(out, names):
    check_root(out)
    need({p.name for p in out.iterdir()} == set(names)
         and all(not p.is_symlink() for p in out.iterdir()), "Unexpected output layout")


def decoded(archive, part, t, out, fingerprint=None):
    import laspy
    check_root(out)
    need(part in ("train", "test") and (part == "train") == (fingerprint is None), "Wrong role")
    key = BASE + part + "/laz/" + t + ".laz"
    raw = archive.read(key)
    need(fingerprint is None or u.sha(raw) == fingerprint, "Scan differs from fresh parent")
    return laspy.read(io.BytesIO(raw), laz_backend=laspy.LazBackend.Lazrs).xyz


def training(out, dataset, implementation):
    layout(out, [])
    prefix = BASE + "train/laz/"
    with zipfile.ZipFile(dataset) as archive:
        names = [name for name in archive.namelist() if name.startswith(prefix) and name.endswith(".laz")]
        training_ids = [name[len(prefix):-4] for name in names]
        roles = u.full_roster(training_ids)
        data = archive.read(BASE + "train/stem_references.csv")
        need(u.sha(data) == REF, "Wrong training reference file")
        references = u.reference(data, roles)

        def cloud(t):
            need(t in roles, "Training membership")
            return decoded(archive, "train", t, out)

        model, fit = core.train(roles, references, cloud, estimator=estimator)
    arrays = u.pack_model(model)
    u.model_from(arrays, fit["model"])
    check_root(out)
    u.create(out / u.MODEL, arrays)
    u.create(out / u.FIT, u.canonical(dict(dataset=DATA, reference=REF, fit=fit, parameters=u.sha(arrays),
                                            implementation=implementation, seed=5611)))
    layout(out, [u.MODEL, u.FIT])
    fitted(out, implementation)
    print("S full training complete", fit["meta"]["trees"], fit["model"], flush=True)


def fitted(out, implementation):
    raw = u.read(out / u.FIT)
    state = json.loads(raw)
    fit, data = state["fit"], u.read(out / u.MODEL)
    need(raw == u.canonical(dict(dataset=DATA, reference=REF, fit=fit, parameters=u.sha(data),
                                 implementation=implementation, seed=5611)) and fit["train"] == u.TRAIN_HASH
         and fit["meta"]["groups"] == 27 and fit["meta"]["trees"] == u.TRAIN_COUNTS, "Full fit check")
    return u.model_from(data, fit["model"])


def parent(out):
    root = out / "w29"
    receipt = compare.verify(root)
    payload = u.read(root / pkg.CANDIDATE)
    need(receipt["candidate"] == u.sha(payload) == PARENT, "Parent archive mismatch")
    branch, stem = pkg.unpack(payload)
    need(u.sha(branch) == WHORLS and stem == u.read(root / u.STEM), "Parent table mismatch")
    index = json.loads(u.read(root / "stem_audit/index.json"))
    info = json.loads(u.read(root / "parent/checks/trees.json"))
    return branch, stem, u.records_from(index, stem), info, receipt


def receipt(out, base, model, trace, stem, archive, implementation):
    branch, old, records, whorl_info, prior = base
    need(pkg.unpack(archive) == (branch, stem) and u.fmt.archive(branch, stem) == archive
         and u.sha(branch) == WHORLS, "Output archive or whorls")
    replay = u.replay(trace, old, stem, records, model, estimator)
    checks = pkg.validate(branch, old, stem, whorl_info)
    need(replay["changed"] == checks["changed_stem_rows"] and replay["levels"] == 1709
         and checks["grid_sha256"] == prior["grid_sha256"]
         and any(replay["changed"].values()), "Source or diameter checks")
    checks.update(dataset=DATA, parent=PARENT, parent_inventory=pkg.digest(out / "w29" / pkg.RECEIPT),
                  training=pkg.digest(out / u.FIT), parameters=pkg.digest(out / u.MODEL),
                  candidate=u.sha(archive), bytes=len(archive), features=u.sha(trace), replay=replay,
                  implementation=implementation, weights=[9, 1], digits=7,
                  tables={name: dict(sha256=u.sha(blob), rows=blob.count(b"\n") - 1, bytes=len(blob))
                          for name, blob in [(u.BRANCH, branch), (u.STEM, stem)]})
    return checks


def finish(out, dataset, implementation):
    layout(out, [u.MODEL, u.FIT, "w29"])
    model = fitted(out, implementation)
    base = parent(out)
    branch, old, records, _, _ = base
    logged = u.Audit(estimator)
    with zipfile.ZipFile(dataset) as archive:
        def cloud(t):
            return decoded(archive, "test", t, out, records[t]["raw_sha256"])
        same, stem, payload, audit = core.rebuild(branch, old, records, cloud, model, estimator=logged)
    trace = logged.finish()
    summary = receipt(out, base, model, trace, stem, payload, implementation)
    need(audit["independent"] == summary["replay"]["independent"] and same == branch,
         "Feature, geometry or whorl drift")
    for name, data in ((u.TRACE, trace), (u.STEM, stem), (u.BRANCH, branch),
                       (u.INDEX, u.canonical(summary)), (u.ZIP, payload)):
        check_root(out)
        u.create(out / name, data)
    verify(out, implementation)
    print("Rebuild complete", summary["trees"], summary["candidate"], flush=True)


def verify(out, implementation):
    layout(out, (*u.FILES, "w29"))
    model = fitted(out, implementation)
    base = parent(out)
    need(u.read(out / u.BRANCH) == base[0], "Whorl bytes changed")
    result = receipt(out, base, model, u.read(out / u.TRACE), u.read(out / u.STEM),
                     u.read(out / u.ZIP), implementation)
    need(u.canonical(result) == u.read(out / u.INDEX), "Run receipt mismatch")
    return result


def main():
    need(len(sys.argv) == 4 and sys.argv[1] in ("train", "preflight", "finish"), "Use reproduce.sh")
    command, dataset, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    implementation = integrity()
    need(dataset.resolve(strict=True) == dataset and pkg.digest(dataset) == DATA, "Official v2 required")
    if command == "train":
        training(out, dataset, implementation)
    elif command == "preflight":
        layout(out, [u.MODEL, u.FIT])
        fitted(out, implementation)
    else:
        finish(out, dataset, implementation)
    need(implementation == integrity(), "Implementation changed")


if __name__ == "__main__":
    main()
