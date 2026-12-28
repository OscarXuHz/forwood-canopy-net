#!/usr/bin/env python3
"""Tests use generated text fixtures only. No real source, data or parent archive is needed."""
import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay_c6 as r

# Independent output map for the fake historical rebuild. The .zip and .npz files
# written by this fixture contain tiny text markers, never predictions.
DEEP = "previous/c1/legacy/v6/"
OLD_NAMES = [
    "canopy_fusion_C3.zip", "previous/canopy_fusion_C2.zip", "previous/c1/canopy_fusion_C.zip",
    "previous/c1/legacy/canopy_whorl_v7.zip", DEEP+"integration/canopy_whorl_v6.zip",
    DEEP+"base-v3/v2/baseline_check.zip", DEEP+"base-v3/v2/canopy_net_no_v2.zip",
    DEEP+"base-v3/v2/canopy_net_v2.zip", DEEP+"base-v3/canopy_whorl_night.zip",
    DEEP+"base/canopy_whorl_v4.zip", DEEP+"base-v3/a/lock.json", DEEP+"base-v3/b/lock.json",
    DEEP+"integration/a/probabilities.npz", DEEP+"integration/b/probabilities.npz",
]
HIST = ["canopy_fusion_C4.zip", "canopy_fusion_C5.zip", "manifest.json"]
FINAL = ["canopy_fusion_C6.zip", "manifest.json", "check.json"] + [f"arrays/array{i}.npz" for i in range(7)]
FAKE_DATA = b"inert synthetic data"
STUB = r'''
import hashlib, json, os, sys
from pathlib import Path
base = Path(__file__).resolve().parent
meta = json.loads((base/"fixtures.json").read_text())
work = base/"empty work"
scope = sys.argv[1]
family = scope.split("-")[0]
args = list(map(Path, sys.argv[2:]))
assert Path.cwd() == work/"canopy_fusion_C6"/{"prior":"history/prior","history":"history","c6":""}[family]
assert os.environ["SIM_CPUS"] == ("5,12" if scope == "prior" else "5")
assert os.environ["SIM_NICE"] == "8" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert os.environ["PYTHONHASHSEED"] == "2026" and os.environ["OMP_NUM_THREADS"] == "1"
assert os.environ["PIP_NO_INDEX"] == "1" and "PYTHONPATH" not in os.environ and __debug__
flag = (base/"mode").read_text()
with (base/"events").open("a") as f:
    print(scope, file=f)
if scope.endswith("-pair"):
    a, b = args
    assert a != b and a.parent.name.endswith("-a") and b.parent.name.endswith("-b")
    for rel in meta[family]:
        assert (a/rel).read_bytes() == (b/rel).read_bytes()
    if flag == "bad-pair":
        print('{"files": {}}')
    else:
        print(json.dumps({"files":{n:hashlib.sha256((a/n).read_bytes()).hexdigest() for n in meta[family]}}))
    sys.exit(0)
data, out = args[:2]
assert data == base/"original input.zip" and data.read_bytes() == b"inert synthetic data"
assert out.name == "out" and out.is_absolute() and not out.exists()
out.mkdir()
if family == "prior":
    assert len(args) == 2
else:
    parent = args[2]
    assert len(args) == 3
    target = "canopy_fusion_C3.zip" if family == "history" else "canopy_fusion_C4.zip"
    assert parent.name == target and parent.read_text() == "synthetic " + target
    assert parent.parent.parent.name.endswith("prior" if family == "history" else "history-a")
if flag == "fail-"+scope:
    (out/"partial").write_text("failed")
    sys.exit(9)
for rel in meta[family]:
    path = out/rel
    if flag == "prior-nesting" and rel.endswith("canopy_whorl_night.zip"):
        path = out/rel.replace("base-v3/", "base/v3/")
    if flag == "history-nesting" and rel == "canopy_fusion_C4.zip":
        path = out/"work"/rel
    if flag == "absent-c5" and rel == "canopy_fusion_C5.zip":
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    if flag == "swapped" and rel == "canopy_fusion_C4.zip":
        path.write_text("synthetic canopy_fusion_C5.zip")
    elif flag == "symlink" and rel == "canopy_fusion_C3.zip":
        path.symlink_to(data)
    else:
        path.write_text("synthetic "+path.name)
if family == "history":
    (out/"predictions").mkdir()
    for i in range(64):
        (out/"predictions"/(str(i)+".npz")).write_text(str(i))
'''


def marker_hash(name):
    return r.sha(("synthetic "+Path(name).name).encode())


def sums(items):
    return "".join(f"{h}  {n}\n" for n,h in sorted(items.items())).encode()


def archive(entries):
    stream = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(stream, "w") as z:
        warnings.simplefilter("ignore", UserWarning)
        for name, data, mode in entries:
            info = zipfile.ZipInfo(name)
            info.external_attr = mode << 16
            z.writestr(info, data)
    return stream.getvalue()


def fixture(base):
    """Synthesize a seven-manifest tree, including dummy line anchors for static checks."""
    def as_json(x):
        return json.dumps(x, sort_keys=True).encode()
    def mark(name, token):
        files[name] = files.get(name, b"") + b"\n# mock anchor " + token.encode() + b"\n"

    files = {key:b"# placeholder\n" for key in r.REQUIRED}
    stub = base/"stage.py"
    stub.write_text(STUB)
    (base/"fixtures.json").write_bytes(as_json(dict(prior=OLD_NAMES, history=HIST, c6=FINAL)))
    for d, family in ((r.P, "prior"), (r.H, "history"), ("", "c6")):
        script = "run.sh" if d == r.P else "replay.sh"
        files[d+script] = ('set -eu\nexec "$PYTHON" -B '+shlex.quote(str(stub))+' '+family+' "$@"\n').encode()
        if d != r.P:
            files[d+"twice.py"] = ("import os,sys\nos.execv(sys.executable,[sys.executable,'-B',"
                                  +repr(str(stub))+","+repr(family+"-pair")+",*sys.argv[1:]])\n").encode()
    for name, tokens in r.CALLS.items():
        for token in tokens:
            mark(name, token)
    for name in (r.P+"run.sh", r.C2+"run.sh", r.C1+"run.sh", r.C1+"fit.sh", r.V6+"control.py",
                 r.V4+"build.py", r.V3+"pipeline.py"):
        mark(name, r.DATA)
    for d, names in [("",FINAL),(r.H,HIST)]+list(zip((r.P,r.C2,r.C1,r.V7,r.V6),[[Path(n).name] for n in OLD_NAMES[:5]])):
        files[d+"EXPECTED.sha256"] = sums({n:marker_hash(n) for n in names})
    for name, consumer in zip([HIST[0]]+OLD_NAMES[:5], ["infer_native.py",r.H+"replay.sh",r.P+"render.py",
                                r.C2+"render.py",r.C1+"render.py",r.V7+"rewrite.py"]):
        mark(consumer, marker_hash(name))
    for rel, (reader, pin) in r.LEGACY.items():
        if not reader.endswith(".json"):
            mark(reader, pin)
    for path, reader in ((r.V2+"folds.json",r.V2+"nested.py"), (r.V4+"gate.json",r.V4+"build.py"),
                         (r.V6+"epochs.json",r.V6+"control.py")):
        files[path] = b'{"passed": true}'
        mark(reader, r.sha(files[path]))
    files[r.C2+"folds.json"] = files[r.C1+"folds.json"] = files[r.V2+"folds.json"]
    mark(r.C1+"config.py", r.sha(files[r.V2+"folds.json"]))
    files[r.H+"actual.json"] = b'{"name":"C5"}'
    for key in ("Whorl1/process.py", "Norway/norway.py", "infer_layer.py", "method_j.py"):
        files[r.H+key] = b"# mock"
    files[r.V3+"validation.json"] = b'{"choice":"2","2":{"passed":true}}'
    joint = {}
    for i in range(26):
        key = f"input{i}.txt"
        files[r.V2+"joint/"+key] = b"dummy"
        joint[key] = r.sha(b"dummy")
    files[r.V2+"original.json"] = as_json(dict(dependencies=r.VERSIONS, source_sha256=joint,
        input_sha256=r.DATA, output_sha256=marker_hash("baseline_check.zip"), python="3.12.3",
        zlib="1.3", system="Linux", machine="x86_64", seed=2026))
    for d in ("",r.H,r.P,r.C2,r.V6,r.V6+"curve/",r.V6+"views/",r.V2+"joint/"):
        files[d+"requirements.txt"] = "\n".join(k+"=="+v for k,v in r.VERSIONS.items()).encode()
    files["environment.json"] = files[r.H+"environment.json"] = as_json(dict(versions=r.VERSIONS,python="3.12.3 mock"))
    for d, filename, count in (("", "MODEL_FILES.sha256",10),(r.H,"MODEL_FILES.sha256",35),(r.V7,"decoder.sha256",1)):
        entries = {}
        for i in range(count):
            key = f"weights/file{i}.bin"
            files[d+key] = b"fake"
            entries[key] = r.sha(b"fake")
        files[d+filename] = sums(entries)
    for d, count in reversed(list(r.LEVELS.items())):
        entries = {k[len(d):]:r.sha(v) for k,v in files.items() if k.startswith(d)}
        assert len(entries) <= count, (d,len(entries))
        for i in range(count-len(entries)):
            name = f"pad{i}.txt"
            files[d+name] = b"x"
            entries[name] = r.sha(b"x")
        files[d+"MANIFEST.sha256"] = sums(entries)
    return files


class Bootstrap(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="fixture space ",dir=HERE))).resolve()
        self.work = self.root/"empty work"
        self.source = self.root/"frozen mock.zip"
        self.data = self.root/"original input.zip"
        self.data.write_bytes(FAKE_DATA)
        self.mode = self.root/"mode"
        self.mode.write_text("normal")
        for name, body in (("taskset", 'test "$1" = -c\nexport SIM_CPUS="$2"\nshift 2\nexec "$@"\n'),
                           ("nice", 'test "$1" = -n\nexport SIM_NICE="$2"\nshift 2\nexec "$@"\n')):
            file = self.root/name
            file.write_text("#!/bin/bash\nset -eu\n"+body)
            file.chmod(0o700)
        self.patch(r, "PATH", str(self.root)+":/usr/bin:/bin")
        self.patch(r, "DATA", r.sha(FAKE_DATA))
        self.patch(r, "LEGACY", {key:(file,marker_hash(key)) for key,(file,_) in r.LEGACY.items()})
        self.files = fixture(self.root)
        self.source.write_bytes(archive([(r.ROOT+"/"+k,v,0o100644) for k,v in self.files.items()]))
        self.patch(r, "SOURCE", r.digest(self.source))
        self.argv = ["--source",str(self.source),"--dataset",str(self.data),"--work",str(self.work),"--cpus","5,12"]
        self.patch(r.shutil, "disk_usage", lambda _:type("Disk", (), {"free":100_000_000_000})())
        self.patch(r, "bind", lambda pair:self.assertEqual(pair,(5,12)))
        self.patch(r, "runtime", lambda:{"synthetic":True})
        self.patch(r, "native_probe", lambda work:None)

    def patch(self, obj, key, value):
        self.stack.enter_context(mock.patch.object(obj,key,value))

    def launch(self, mode="normal", check=False):
        self.mode.write_text(mode)
        with contextlib.redirect_stderr(io.StringIO()):
            return r.main(self.argv + (["--check"] if check else []))

    def events(self):
        f = self.root/"events"
        return f.read_text().splitlines() if f.exists() else []

    def test_preflight_then_complete_and_idempotent(self):
        self.assertEqual(self.launch(check=True)["pending"],r.STAGES)
        self.assertFalse(any(self.work.iterdir()))
        self.assertFalse(self.events())
        result = self.launch()
        self.assertEqual(result["sha256"], marker_hash("canopy_fusion_C6.zip"))
        self.assertEqual(self.events(),["prior","history","history","history-pair","c6","c6","c6-pair"])
        self.assertEqual(self.launch(), result)
        self.assertEqual(len(self.events()),7)
        self.assertEqual(self.launch(check=True)["pending"], ())
        state = r.json_file(self.work/"replay.json")
        self.assertEqual([x["argv"][2] for x in state["attempts"]], ["5,12"]+["5"]*6)

    def test_history_failure_then_resume(self):
        with self.assertRaisesRegex(r.Blocked,"exited 9"):
            self.launch("fail-history")
        self.assertEqual(self.events(),["prior","history"])
        self.assertEqual(self.launch(check=True)["completed"],["prior"])
        self.assertEqual(self.launch()["status"],"complete")
        self.assertEqual(self.events().count("prior"),1)
        self.assertEqual(self.events().count("history"),3)
        self.assertTrue((self.work/"001-history-a/out/partial").is_file())
        self.assertTrue((self.work/"002-history-a/out"/r.C4_ZIP).is_file())

    def test_failed_prior_blocks_all_descendants(self):
        with self.assertRaisesRegex(r.Blocked,"exited 9"):
            self.launch("fail-prior")
        self.assertEqual(self.events(),["prior"])
        self.assertEqual(self.launch()["status"],"complete")
        self.assertEqual(self.events().count("prior"),2)

    def test_wrong_deep_v3_sibling_and_history_level(self):
        with self.assertRaisesRegex(r.Blocked, "canopy_whorl_night.zip"):
            self.launch("prior-nesting")
        with self.assertRaisesRegex(r.Blocked,"canopy_fusion_C4.zip"):
            self.launch("history-nesting")
        self.assertEqual(self.events(),["prior","prior","history"])

    def test_swapped_c5_and_missing_sibling(self):
        with self.assertRaisesRegex(r.Blocked, "SHA-256"):
            self.launch("swapped")
        with self.assertRaisesRegex(r.Blocked, "canopy_fusion_C5.zip"):
            self.launch("absent-c5")
        self.assertEqual(self.events(),["prior","history","history"])

    def test_bad_pair_stops_before_c6(self):
        with self.assertRaisesRegex(r.Blocked,"Unexpected paired"):
            self.launch("bad-pair")
        self.assertNotIn("c6",self.events())
        self.assertEqual(self.launch()["status"],"complete")
        self.assertEqual(self.events().count("history"),2)

    def test_tampered_verified_archive_blocks_resume(self):
        with self.assertRaises(r.Blocked):
            self.launch("fail-history")
        (self.work/"000-prior/out"/r.C3_ZIP).write_text("tampered")
        with self.assertRaisesRegex(r.Blocked,"SHA-256"):
            self.launch()
        self.assertEqual(self.events(),["prior","history"])

    def test_tampered_array_blocks_resume(self):
        with self.assertRaises(r.Blocked):
            self.launch("fail-c6")
        (self.work/"001-history-a/out/predictions/8.npz").write_text("tampered")
        with self.assertRaisesRegex(r.Blocked,"receipt mismatch"):
            self.launch()
        self.assertEqual(self.events().count("c6"),1)

    def test_source_tree_drift_blocks_resume(self):
        with self.assertRaises(r.Blocked):
            self.launch("fail-prior")
        (self.work/r.ROOT/r.V3/"pipeline.py").write_text("changed")
        with self.assertRaisesRegex(r.Blocked,"Source drift"):
            self.launch()
        self.assertEqual(self.events(),["prior"])

    def test_pending_or_redirected_receipt_blocks_resume(self):
        with self.assertRaises(r.Blocked):
            self.launch("fail-prior")
        state = r.json_file(self.work/"replay.json")
        state["attempts"][0]["status"] = "pending"
        r.save_state(self.work,state)
        with self.assertRaisesRegex(r.Blocked,"Unresolved"):
            self.launch()
        state["attempts"][0]["argv"][-1] = "/unrelated"
        r.save_state(self.work,state)
        with self.assertRaisesRegex(r.Blocked,"Receipt path"):
            self.launch()
        self.assertEqual(self.events(),["prior"])

    def test_source_and_data_tampering(self):
        self.data.write_text("different")
        with self.assertRaisesRegex(r.Blocked,"Official v2"):
            self.launch()
        self.source.write_bytes(self.source.read_bytes()+b"extra")
        with self.assertRaisesRegex(r.Blocked,"Source SHA"):
            self.launch()
        self.assertFalse(self.work.exists())

    def test_nested_source_moved_or_inconsistent(self):
        moved = self.files.copy()
        moved[r.V4+"pipeline.py"] = moved.pop(r.V3+"pipeline.py")
        with self.assertRaisesRegex(r.Blocked,"pipeline.py"):
            r.audit(moved)
        changed = self.files.copy()
        changed[r.V3+"pipeline.py"] += b"changing marker\n"
        self.reseal(changed)
        with self.assertRaisesRegex(r.Blocked,"Unresolved dependency"):
            key = r.V3+"pipeline.py"
            changed[key] = changed[key].replace(r.DATA.encode(), b"x"*64)
            self.reseal(changed)
            r.audit(changed)

    def reseal(self, files):
        for d in reversed(r.LEVELS):
            name = d+"MANIFEST.sha256"
            files[name] = sums({n[len(d):]:r.sha(b) for n,b in files.items() if n.startswith(d) and n!=name})

    def test_wrong_nested_dependency_versions(self):
        files = self.files.copy()
        files[r.V2+"joint/requirements.txt"] = b"numpy==0"
        self.reseal(files)
        with self.assertRaisesRegex(r.Blocked,"Conflicting packages"):
            r.audit(files)

    def test_output_symlink_and_unsafe_destination(self):
        with self.assertRaisesRegex(r.Blocked,"Wrong location"):
            self.launch("symlink")
        self.assertEqual(self.events(),["prior"])
        alt = self.root/"linked"
        alt.symlink_to(self.work, target_is_directory=True)
        self.argv[5] = str(alt)
        with self.assertRaisesRegex(r.Blocked,"Symlink"):
            self.launch()

    def test_foreign_work_and_lock(self):
        self.work.mkdir(mode=0o700)
        with r.exclusive(self.work):
            with self.assertRaises(BlockingIOError):
                self.launch()
        (self.work/"somebody-else").write_text("preserve")
        with self.assertRaisesRegex(r.Blocked,"empty"):
            self.launch()
        self.assertFalse(self.events())

    def test_disk_floor(self):
        self.patch(r.shutil,"disk_usage",lambda _:type("Disk",(),{"free":86_000_000_000})())
        with self.assertRaisesRegex(r.Blocked, "86000000000"):
            self.launch(check=True)
        self.assertFalse(self.work.exists())


class Guardrails(unittest.TestCase):
    def test_native_failure_cleans_only_the_probe(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            root = Path(temp)
            (root/"keep").write_text("safe")
            result = r.subprocess.CompletedProcess([], 1, stderr="mock missing headers")
            with mock.patch.object(r.subprocess, "run", return_value=result), self.assertRaisesRegex(r.Blocked,"missing headers"):
                r.native_probe(root)
            self.assertEqual(list(root.iterdir()), [root/"keep"])

    def test_unlisted_import_is_rejected(self):
        with self.assertRaisesRegex(r.Blocked, "Unlisted"):
            r.import_scan({"synthetic.py": b"import unknown_mock_extension"})

    def test_hostile_zip_members(self):
        prefix = r.ROOT+"/"
        reg = 0o100644
        invalid = [[(name,b"x",reg)] for name in ("/abs", "wrong/x", prefix+"../escape",prefix+"a//b",
                  prefix+"./x",prefix+"x\\y",prefix+"C:/file",prefix+"trailing/")]
        invalid += [[(prefix+"link",b"target",0o120777)],[(prefix+"fifo",b"",0o010644)]]
        invalid += [[(prefix+x,b"x",reg),(prefix+y,b"y",reg)] for x,y in
                    [("dup","dup"),("a","A"),("a","a/b"),("a/b","a")]]
        for entries in invalid:
            with self.subTest(name=entries[0][0]), self.assertRaises(r.Blocked):
                r.unpack_map(archive(entries))

    def test_affinity_syntax_and_unassigned_cores(self):
        for text in ("0", "4,4", "-1,0", "1,2,3", "0-2", "3, 8", "0,5;echo"):
            with self.assertRaises(r.Blocked):
                r.cpu_pair(text)
        with mock.patch.object(r.sys,"platform","linux"), mock.patch.object(r.platform,"machine",return_value="x86_64"), \
             mock.patch.object(r.os,"sched_getaffinity",return_value={1},create=True):
            with self.assertRaisesRegex(r.Blocked,"outside"):
                r.bind((1,3))

    def test_metadata_and_compiler_mismatches(self):
        with mock.patch.object(r.platform,"python_version",return_value="3.12.3"), \
             mock.patch.object(r.zlib,"ZLIB_RUNTIME_VERSION","1.3"), \
             mock.patch.object(r.Path,"is_file",return_value=True), mock.patch.object(r.os,"access",return_value=True), \
             mock.patch.object(r.importlib.metadata,"version",side_effect=lambda k:r.VERSIONS[k] if k!="torch" else "cpu?"):
            with self.assertRaisesRegex(r.Blocked,"torch"):
                r.runtime()
            with mock.patch.object(r.importlib.metadata,"version",side_effect=r.VERSIONS.__getitem__), \
                 mock.patch.object(r,"tool_version",side_effect=lambda k,arg: {"taskset":"taskset util-linux","g++":"9"}.get(k,"GNU")):
                with self.assertRaisesRegex(r.Blocked,"13.3.0"):
                    r.runtime()


if __name__ == "__main__":
    unittest.main(verbosity=2)
