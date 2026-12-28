#!/usr/bin/env python3
"""Offline, fixed-release bootstrap for Canopy Fusion C6. Standard library only."""
import argparse
import ast
import contextlib
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
import zlib

SOURCE = "53b6bf11e990a9aed9db13f2bd21344969545eaeaf451717129c5c0e150c8c00"
DATA = "e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461"
ROOT = "canopy_fusion_C6"
H = "history/"
P = H + "prior/"
C2 = P + "canopy_fusion_C2/"
C1 = C2 + "canopy_fusion_C/"
V7 = C1 + "v7/"
V6 = V7 + "v6/"
V4 = V6 + "v4/"
V3 = V4 + "v3/"
V2 = V3 + "base/"
OLD = "previous/c1/legacy/"
DEEP = OLD + "v6/"
NIGHT = DEEP + "base-v3/"
NET = NIGHT + "v2/"
LEVELS = {"": 246, H: 213, P: 148, C2: 134, C1: 110, V7: 82, V6: 73}
SUBDIR = {P: "", C2: "previous/", C1: "previous/c1/", V7: OLD, V6: DEEP + "integration/"}
C3_ZIP = "canopy_fusion_C3.zip"
C4_ZIP = "canopy_fusion_C4.zip"
C5_ZIP = "canopy_fusion_C5.zip"
C6_ZIP = "canopy_fusion_C6.zip"
VERSIONS = {"numpy": "2.5.5", "scipy": "1.18.1", "laspy": "2.7.0", "lazrs": "0.8.2", "torch": "2.14.1+cpu"}
CAP = 20 * 1024**2
TOOLS = ("bash", "taskset", "nice", "g++", "sha256sum", "cmp", "diff", "dirname", "realpath",
         "mkdir", "cp", "date")
STAGES = ("prior", "history-a", "history-b", "history-pair", "c6-a", "c6-b", "c6-pair")
PYTHON = os.path.abspath(sys.executable)  # Keep a virtual environment's interpreter symlink.
PATH = "/usr/bin:/bin"
# Each entry is a required source, followed by text anchoring its selected call path.
CALLS = {
    "replay.sh": ('[[ $# == 3 ]]', 'cd "$out"', 'infer_native.py', 'check_rows.py', 'EXPECTED.sha256'),
    H+"replay.sh": ('[[ $# == 3 ]]', 'cp -R "$src/." "$out/work/"', 'cd "$out/work"', 'bash build.sh',
                    'anonymous.py', 'assemble.py', 'audit_run.py', 'EXPECTED.sha256'),
    H+"Whorl1/build.sh": ('g++', '-std=c++17', 'renewal.cpp', 'renewal.so'),
    P+"run.sh": ('canopy_fusion_C2/run.sh', '"$out/previous"', '"$out/previous/weights"', 'pfit.py',
                 'render.py', 'validate.py', 'EXPECTED.sha256'),
    C2+"run.sh": ('canopy_fusion_C/run.sh', '"$out/c1"', 'rebuild.py', 'render.py', 'verify.py', 'EXPECTED.sha256'),
    C1+"run.sh": ('v7/run.sh', '"$out/legacy"', 'fit.sh', 'probabilities.npz', 'render.py', 'verify.py', 'EXPECTED.sha256'),
    C1+"fit.sh": ('for comp in whorl stem', 'for what in train infer', 'rebuild.py'),
    V7+"run.sh": ('v6/run.sh', '"$out/v6"', 'rewrite.py', 'EXPECTED.sha256'),
    V6+"run.sh": ('len(os.sched_getaffinity(0))==2', 'v4/run.sh', '"$out/base"', '"$out/base-v3"',
                  'control.py', 'curve cylinder views', 'fuse.py', 'cd "$out/integration"', 'EXPECTED.sha256'),
    V4+"run.sh": ('v3/reproduce.sh', '"$out-v3"', 'build.py'),
    V3+"reproduce.sh": ('base/run.sh', '"$out/v2"', 'pipeline.py'),
    V2+"run.sh": ('replay.py',),
    **{V6+x+"/run.sh": ("full.py",) for x in ("curve", "cylinder", "views")},
    V3+"pipeline.py": ("sorted(os.sched_getaffinity(0))", "deploy.py", "86_000_000_000"),
    H+"anonymous.py": ("len(os.sched_getaffinity(0))==1",),
    "infer_native.py": ("len(os.sched_getaffinity(0))==1", C6_ZIP),
    H+"assemble.py": (C4_ZIP, C5_ZIP),
    V3+"deploy.py": ("from judge import fit_rule,predict", "from train import", "model(sorted(D)", "query(net,"),
    V3+"train.py": ("def env():", "{18},{23}", "if __name__=='__main__'"),
    V3+"judge.py": ("def run(root,rnd):", "env()", "if __name__=='__main__'"),
    V2+"nested.py": ("def blind_feature(z,k", "src=SimpleNamespace(read=read)"),
    V2+"replay.py": ("baseline_check.zip", "canopy_net_no_v2.zip", "canopy_net_v2.zip"),
    V2+"finalize.py": ("canopy_net_v2.zip",),
    H+"twice.py": (C4_ZIP, C5_ZIP), "twice.py": (C6_ZIP,),
}
REQUIRED = ("check_rows.py", H+"audit_run.py", H+"Whorl1/renewal.cpp", P+"pfit.py", P+"validate.py",
            C2+"rebuild.py", C2+"verify.py", C1+"verify.py", C1+"whorl/rebuild.py", C1+"stem/rebuild.py",
            V6+"fuse.py", V6+"curve/full.py", V6+"cylinder/full.py", V6+"views/full.py",
            V3+"deploy.py", V3+"train.py", V3+"judge.py", V2+"replay.py", V2+"finalize.py")
# Earlier outputs with literal consumer-side pins instead of separate EXPECTED files.
LEGACY = {
    NET+"baseline_check.zip": (V2+"original.json", "6c5b2833376f7d878a0ab41505313cd29d657a7404309c002c62ffa18a1a2d65"),
    NET+"canopy_net_no_v2.zip": (V2+"finalize.py", "8ee2181bd5845dfe85390a40060384f6e4d7582149beafdf0c66b43b2560eb72"),
    NET+"canopy_net_v2.zip": (V3+"pipeline.py", "0e00c062a3518464adeb5853396943fc36cba23f78552f8c5d9582a5e4c9ca0d"),
    NIGHT+"canopy_whorl_night.zip": (V4+"build.py", "9073725377e9d65ee8ddab9f8a1a371a7cecde1d05d87462a8d8e922b0b15e77"),
    DEEP+"base/canopy_whorl_v4.zip": (V6+"control.py", "c0c53bb0501c4eca24aee5c5cfbb413ad8fffecea9eff1ccdd24fc3ed4f4bf25"),
}
for _rep in "ab":
    LEGACY[NIGHT+_rep+"/lock.json"] = (V6+"control.py", "f6df6aa49ff8c8def44814bd4cef43f510370266ebfa00ee444d3d2b66463c14")
    LEGACY[DEEP+"integration/"+_rep+"/probabilities.npz"] = (V7+"rewrite.py", "2f65e87f66542d444563cd6be86c726b48cefd2efb29c86010e27f49bdbee1cc")


class Blocked(Exception):
    pass


def need(condition, message):
    if not condition:
        raise Blocked(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    need(not path.is_symlink() and path.is_file(), f"Missing or unsafe file: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def safe(name):
    need(re.fullmatch(r"[A-Za-z0-9._/-]+", name) and
         not any(p in ("", ".", "..") for p in name.split("/")), f"Unsafe relative name: {name!r}")
    return name


def unpack_map(blob):
    """Accept only the frozen archive's stored regular files. Never extract via ZIP paths."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        items = z.infolist()
        need(0 < len(items) <= 400 and sum(i.file_size for i in items) <= CAP, "Invalid source size")
        seen, dirs, files = set(), set(), {}
        for i in items:
            key = safe(i.orig_filename)
            need(key == i.filename and key.startswith(ROOT+"/"), f"Wrong source root: {key}")
            need(i.compress_type == zipfile.ZIP_STORED and i.file_size == i.compress_size and
                 not i.flag_bits & 1 and i.external_attr >> 16 in (0o100644, 0o100755),
                 f"Unsafe ZIP member type, mode or compression: {key}")
            rel = key[len(ROOT)+1:]
            name = rel.casefold()
            parents = {str(q) for q in Path(name).parents}
            need(name not in seen | dirs and not parents.intersection(seen), f"ZIP name collision: {key}")
            seen.add(name)
            dirs.update(parents)
            files[rel] = z.read(i)  # includes CRC validation
        return files


def read_source(path):
    need(not path.is_symlink() and path.is_file() and path.stat().st_size <= CAP, "Invalid source file or size")
    with path.open("rb") as f:
        blob = f.read(CAP + 1)
    need(len(blob) <= CAP and sha(blob) == SOURCE, f"Source SHA-256 mismatch. Expected {SOURCE}")
    return unpack_map(blob)


def parse_sums(data, label):
    result = {}
    for line in data.decode().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        need(match, f"Malformed checksum in {label}")
        key = safe(match[2])
        need(key not in result, f"Duplicate {key} in {label}")
        result[key] = match[1]
    need(result, f"Empty checksum list: {label}")
    return result


def import_scan(files):
    # A static inventory of import roots, not a dynamic import or a proof of ABI compatibility.
    local = {part.split(".")[0] for name in files if name.endswith(".py") for part in name.split("/")}
    roots, count = set(), 0
    for name, body in files.items():
        if not name.endswith(".py"):
            continue
        count += 1
        for node in ast.walk(ast.parse(body.decode(), filename=name)):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                roots.add(node.module.split(".")[0])
    external = roots - local - sys.stdlib_module_names
    need(external <= VERSIONS.keys(), f"Unlisted import roots: {sorted(external - VERSIONS.keys())}")
    return {"python_files_parsed": count, "external_roots": sorted(external)}


def audit(files):
    """Static verification only. Never import, unpickle or execute anything from the ZIP."""
    def get(key):
        need(key in files, f"Missing source: {key}")
        return files[key]

    table = {n: sha(b) for n, b in files.items()}
    checks, outputs, evidence = {}, {}, {}
    for prefix, count in LEVELS.items():
        key = prefix+"MANIFEST.sha256"
        listing = parse_sums(get(key), key)
        expected = {n[len(prefix):]: h for n, h in table.items() if n.startswith(prefix) and n != key}
        for name, h in listing.items():
            need(expected.get(name) == h, f"Missing file or digest mismatch under {key}: {name}")
        need(expected == listing and len(listing) == count, f"Source inventory mismatch: {key}")
        checks[key] = {"sha256": table[key], "entries": count}
        key = prefix+"EXPECTED.sha256"
        outputs[prefix] = parse_sums(get(key), key)
        checks[key] = {"sha256": table[key], "entries": len(outputs[prefix])}
    for prefix, filename, count in (("", "MODEL_FILES.sha256", 10), (H, "MODEL_FILES.sha256", 35),
                                    (V7, "decoder.sha256", 1)):
        key = prefix+filename
        listing = parse_sums(get(key), key)
        need(len(listing) == count and all(table.get(prefix+n) == h for n, h in listing.items()), f"Bad {key}")
        checks[key] = {"sha256": table[key], "entries": count}
    for name in REQUIRED:
        get(name)

    def anchor(key, token):
        lines = get(key).decode().splitlines()
        found = [i for i, line in enumerate(lines, 1) if token in line]
        need(found, f"Unresolved dependency in {key}: {token}")
        evidence.setdefault(key, {})[token] = found

    for name, tokens in CALLS.items():
        for token in tokens:
            anchor(name, token)
    for name in (P+"run.sh", C2+"run.sh", C1+"run.sh", C1+"fit.sh", V6+"control.py", V4+"build.py", V3+"pipeline.py"):
        anchor(name, DATA)
    for prefix, output, consumer in (
            (H, C4_ZIP, "infer_native.py"), (P, C3_ZIP, H+"replay.sh"),
            (C2, "canopy_fusion_C2.zip", P+"render.py"), (C1, "canopy_fusion_C.zip", C2+"render.py"),
            (V7, "canopy_whorl_v7.zip", C1+"render.py"), (V6, "canopy_whorl_v6.zip", V7+"rewrite.py")):
        need(output in outputs[prefix], f"Missing output pin: {prefix}{output}")
        anchor(consumer, outputs[prefix][output])
    need(set(outputs[H]) == {C4_ZIP, C5_ZIP, "manifest.json"} and
         {C6_ZIP, "check.json", "manifest.json"} <= outputs[""].keys() and
         len(outputs[""]) == 10 and sum(n.startswith("arrays/") for n in outputs[""]) == 7,
         "Missing history or C6 output contract")
    prior = {SUBDIR[d]+n: h for d in SUBDIR for n, h in outputs[d].items()}
    for name, (reader, h) in LEGACY.items():
        anchor(reader, h)
        prior[name] = h
    for name, reader in ((V2+"folds.json", V2+"nested.py"), (V4+"gate.json", V4+"build.py"),
                         (V6+"epochs.json", V6+"control.py")):
        anchor(reader, sha(get(name)))
    need(get(V2+"folds.json") == get(C2+"folds.json") == get(C1+"folds.json"), "Historical fold drift")
    anchor(C1+"config.py", sha(get(C1+"folds.json")))
    need(json.loads(get(H+"actual.json"))["name"] == "C5", "History must emit both C4 and C5")
    for name in (H+"Whorl1/process.py", H+"Norway/norway.py", H+"infer_layer.py", H+"method_j.py"):
        get(name)
    validation = json.loads(get(V3+"validation.json"))
    need(validation["choice"] == "2" and validation["2"]["passed"] is True and
         json.loads(get(V4+"gate.json"))["passed"] is True, "Missing historical pass condition")
    old = json.loads(get(V2+"original.json"))
    need(old["dependencies"] == VERSIONS and old["input_sha256"] == DATA and
         [old[k] for k in ("python", "zlib", "system", "machine", "seed")] == ["3.12.3", "1.3", "Linux", "x86_64", 2026],
         "Inconsistent base dependencies or input")
    for name, h in old["source_sha256"].items():
        need(sha(get(V2+"joint/"+safe(name))) == h, f"Broken joint source: {name}")
    need(len(old["source_sha256"]) == 26, "Incomplete joint file list")
    requirements = {k:v for k,v in table.items() if k.endswith("requirements.txt")}
    need(len(requirements) == 8 and len(set(requirements.values())) == 1 and
         dict(x.split("==") for x in get("requirements.txt").decode().splitlines()) == VERSIONS, "Conflicting packages")
    reference = json.loads(get("environment.json"))
    need(reference == json.loads(get(H+"environment.json")) and reference["versions"] == VERSIONS and
         reference["python"].startswith("3.12.3 "), "Conflicting environment records")
    return dict(source_sha256=SOURCE, official_v2_sha256_expected=DATA, files=len(files),
                bytes=sum(map(len, files.values())), checksum_lists=checks, joint_files=len(old["source_sha256"]),
                imports=import_scan(files), requirements=requirements, reference_environment=reference, zlib=old["zlib"],
                scripts={n:v for n,v in table.items() if n.endswith(".sh")}, line_evidence=evidence,
                output_pins={"prior": prior, "history": outputs[H], "c6": outputs[""]},
                scope="Source only. No dataset, model execution or produced output verified.")


def cpu_pair(value):
    need(re.fullmatch(r"(0|[1-9][0-9]*),(0|[1-9][0-9]*)", value), "Use two assigned CPU IDs, e.g. 2,7")
    pair = tuple(map(int, value.split(",")))
    need(pair[0] != pair[1], "Two distinct CPUs are required")
    return pair


def bind(pair):
    need(sys.platform == "linux" and platform.machine() == "x86_64", "Requires Linux x86-64")
    need(set(pair) <= os.sched_getaffinity(0), "Assigned CPUs are outside the current affinity mask")
    os.sched_setaffinity(0, set(pair))
    need(os.sched_getaffinity(0) == set(pair), "Could not bind to both CPUs")


def clean_env():
    env = dict(PATH=PATH, LANG="C.UTF-8", LC_ALL="C.UTF-8", PYTHON=PYTHON, PYTHONHASHSEED="2026",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="",
               MALLOC_ARENA_MAX="1", PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    env.update({name+"_NUM_THREADS": "1" for name in ("OPENBLAS", "MKL", "OMP", "NUMEXPR", "RAYON", "BLIS")})
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    return env


def tool_version(tool, arg="--version"):
    cmd = shutil.which(tool, path=PATH)
    need(cmd, f"Missing system tool: {tool}")
    result = subprocess.run([cmd, arg], env=clean_env(), cwd="/", stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, timeout=10, check=True)
    return result.stdout.splitlines()[0]


def runtime():
    need(__debug__ and sys.implementation.name == "cpython" and platform.python_version() == "3.12.3",
         "Requires CPython 3.12.3 with assertions enabled")
    need(zlib.ZLIB_RUNTIME_VERSION == "1.3", "Requires zlib 1.3")
    need(all(Path(p).is_file() and os.access(p, os.R_OK) for p in
             ("/proc/stat", "/proc/meminfo", "/proc/self/status")), "Linux /proc counters are required")
    versions = {}
    for name, expected in VERSIONS.items():
        current = importlib.metadata.version(name)
        need(current == expected, f"{name}=={expected} required, found {current}")
        versions[name] = current
    tools = {k: tool_version(k, "-dumpfullversion" if k == "g++" else "--version") for k in TOOLS}
    for k, line in tools.items():
        if k == "g++":
            need(line == "13.3.0", f"g++ 13.3.0 required, found {line}")
        elif k == "taskset":
            need("util-linux" in line, f"Expected util-linux taskset, found {line}")
        else:
            need("GNU" in line, f"Expected GNU {k}, found {line}")
    return dict(python=platform.python_version(), executable=PYTHON, zlib=zlib.ZLIB_RUNTIME_VERSION,
                packages=versions, tools=tools, system=platform.platform())


def native_probe(work):
    """Check native extension imports and a disposable C++17 library before fitting anything."""
    with tempfile.TemporaryDirectory(prefix=".preflight-", dir=work) as name:
        env = clean_env()
        env.update(HOME=name, TMPDIR=name, XDG_CACHE_HOME=name, TORCH_HOME=name)
        probe = "#include <cmath>\n#include <algorithm>\n#include <vector>\nextern \"C\" int test(){return 1;}\n"
        compiler = ["g++", "-std=c++17", "-Wall", "-O3", "-fopenmp-simd", "-ffp-contract=off",
                    "-fPIC", "-shared", "-x", "c++", "-", "-o", "probe.so"]
        code = ("import ctypes,numpy,scipy.spatial,laspy,lazrs,torch; "
                "assert torch.version.cuda is None and ctypes.CDLL('./probe.so').test()==1")
        for argv, payload in ((compiler, probe), ([PYTHON, "-I", "-B", "-c", code], "")):
            result = subprocess.run(argv, cwd=name, env=env, capture_output=True, input=payload,
                                    text=True, timeout=120)
            need(result.returncode == 0, f"Native preflight failed for {argv[0]}: {result.stderr[-1000:]}")


def user_path(value, directory=False):
    p = Path(value).expanduser()
    need(not p.is_symlink(), f"Symlink input or work path: {p}")
    p = p.resolve(strict=not directory)
    need(not re.search(r"[:\\\x00-\x1f\x7f]", str(p)), f"Unsafe shell or PYTHONPATH path: {p!r}")
    if directory:
        need(p.parent.is_dir() and (not p.exists() or p.is_dir()), "Work must be a directory under an existing parent")
        base = p if p.exists() else p.parent
        need(os.access(base, os.W_OK | os.X_OK), "Work path is not writable")
        if p.exists():
            need(p.stat().st_uid == os.getuid() and not p.stat().st_mode & 0o022,
                 "Use your own work directory without group or other write access")
    else:
        need(p.is_file(), f"Expected regular file: {p}")
    return p


def materialize(files, root):
    root.mkdir(mode=0o700)
    for name, data in files.items():
        target = root / safe(name)
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(data)
        target.chmod(0o700 if name.endswith(".sh") else 0o600)


def plain_directory(path):
    need(not path.is_symlink() and path.is_dir(), f"Missing or unsafe directory: {path}")


def inventory(root):
    plain_directory(root)
    def fail(exc):
        raise exc
    for directory, dirs, names in os.walk(root, onerror=fail):
        p = Path(directory)
        for d in dirs:
            plain_directory(p/d)
        for n in names:
            q = p/n
            need(stat.S_ISREG(q.lstat().st_mode), f"Unsafe file: {q}")
            yield q.relative_to(root).as_posix(), q


def verify_tree(files, root):
    seen = set()
    for n, p in inventory(root):
        need(n in files and digest(p) == sha(files[n]), f"Source drift: {n}")
        seen.add(n)
    need(seen == files.keys(), f"Incomplete extracted source: {sorted(files.keys()-seen)[:3]}")


def verify_outputs(out, pins, history=False):
    plain_directory(out)
    sums = {}
    for rel, h in pins.items():
        p = out/safe(rel)
        need(p.resolve() == p and digest(p) == h, f"Wrong location or SHA-256: {p}, expected {h}")
        sums[rel] = h
    if history:
        # Cover the same additional arrays consumed by history/twice.py on resume.
        for n, p in inventory(out):
            if n.endswith(".npz") and n.split("/")[0] not in ("work", "tmp", "upstream"):
                sums[n] = digest(p)
        need(sum(n.startswith("predictions/") and n.endswith(".npz") for n in sums) == 64,
             f"Expected 64 history prediction array files in {out}")
    return sums


def json_file(path):
    need(not path.is_symlink() and path.is_file() and path.stat().st_size <= 4*1024**2,
         f"Missing or unsafe JSON receipt: {path}")
    return json.loads(path.read_bytes())


def save_state(work, state):
    with tempfile.NamedTemporaryFile("w", dir=work, prefix=".receipt-", delete=False) as f:
        json.dump(state, f, sort_keys=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, work/"replay.json")


def data_id(path):
    s = path.lstat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def command(stage, source, data, folder, pair, done):
    family = stage.split("-")[0]
    cwd = source/{"prior": P, "history": H, "c6": ""}[family]
    cpus = pair if family == "prior" else pair[:1]
    args = ["taskset", "-c", ",".join(map(str, cpus)), "nice", "-n", "8"]
    if stage.endswith("-pair"):
        args += [PYTHON, "-B", "twice.py", done[family+"-a"], done[family+"-b"]]
    else:
        args += ["bash", "run.sh" if family == "prior" else "replay.sh", data, folder/"out"]
        if family == "history":
            args.append(done["prior"]/C3_ZIP)
        elif family == "c6":
            args.append(done["history-a"]/C4_ZIP)
    return cwd, list(map(str, args))


def receipt(stage, folder, pins):
    plain_directory(folder)
    family = stage.split("-")[0]
    logs = {n: digest(folder/n) for n in ("stdout.log", "stderr.log")}
    if stage.endswith("-pair"):
        compared = json_file(folder/"stdout.log")
        need(compared["files"] == pins[family], f"Unexpected paired comparison: {stage}")
        return {"logs": logs, "compared": compared["files"]}
    return {"logs": logs, "outputs": verify_outputs(folder/"out", pins[family], family == "history")}


def restore(work, state, source, data, pair, pins):
    done = {}
    for i, row in enumerate(state["attempts"]):
        need(len(done) < len(STAGES), "Unexpected extra attempt in replay.json")
        stage = STAGES[len(done)]
        folder = work/f"{i:03d}-{stage}"
        cwd, args = command(stage, source, data, folder, pair, done)
        need(row["name"] == stage and row["cwd"] == str(cwd) and row["argv"] == args,
             f"Receipt path, arguments or stage order changed: {stage}")
        need(row["status"] in ("failed", "ok"),
             f"Unresolved interruption at {stage}. Check for surviving jobs before using a fresh work directory")
        if row["status"] == "ok":
            need(row["verified"] == receipt(stage, folder, pins), f"Completed receipt mismatch: {stage}")
            done[stage] = folder/"out"
    return done


def free_check(work, next_stage):
    free = shutil.disk_usage(work if work.exists() else work.parent).free
    threshold = 86_000_000_000 if next_stage == "prior" else 2**30
    if next_stage:
        need(free > threshold, f"{next_stage} needs more than {threshold} free bytes plus scratch space")
    return free


@contextlib.contextmanager
def exclusive(work):
    work.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(work, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def run_chain(work, data, pair, identity, files, pins, check, stamp):
    source = work/ROOT
    marker = work/"replay.json"
    with exclusive(work):
        if marker.exists() or marker.is_symlink():
            state = json_file(marker)
            need(state["identity"] == identity, "Work identity changed. Use a fresh work directory")
            verify_tree(files, source)
            done = restore(work, state, source, data, pair, pins)
        else:
            need(not work.exists() or not any(work.iterdir()), "Work must be empty or have its own replay.json")
            state = dict(identity=identity, attempts=[])
            done = {}
        todo = STAGES[len(done):]
        free = free_check(work, todo[0] if todo else None)
        need(not (work/"STOP").exists(), "STOP exists in work directory")
        if check or todo:
            native_probe(work)
        if check:
            return dict(status="preflight only", identity=identity, available_bytes=free, completed=list(done), pending=todo)
        if not marker.exists():
            materialize(files, source)
            verify_tree(files, source)
            save_state(work, state)
        for stage in todo:
            need(not (work/"STOP").exists(), "STOP exists in work directory")
            need(data_id(data) == stamp, "Input file changed during replay")
            free_check(work, stage)
            verify_tree(files, source)
            # Reauthenticate consumed outputs immediately before each invocation.
            done = restore(work, state, source, data, pair, pins)
            folder = work/f"{len(state['attempts']):03d}-{stage}"
            folder.mkdir(mode=0o700)
            cwd, args = command(stage, source, data, folder, pair, done)
            row = dict(name=stage, status="pending", cwd=str(cwd), argv=args)
            state["attempts"].append(row)
            save_state(work, state)
            print(f"Starting {stage}. Logs in {folder}", file=sys.stderr, flush=True)
            try:
                env = clean_env()
                env.update(HOME=str(folder), TMPDIR=str(folder), XDG_CACHE_HOME=str(folder))
                with (folder/"stdout.log").open("xb") as out, (folder/"stderr.log").open("xb") as err:
                    proc = subprocess.run(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
                row["exit"] = proc.returncode
                if proc.returncode < 0 or proc.returncode >= 128:
                    row["status"] = "interrupted"
                need(proc.returncode == 0, f"{stage} exited {proc.returncode}. Inspect {folder}")
                need(data_id(data) == stamp, "Input file changed during replay")
                verify_tree(files, source)
                row["verified"] = receipt(stage, folder, pins)
            except Exception as exc:
                if row["status"] == "pending":
                    row["status"] = "failed"
                row["error"] = str(exc)
                save_state(work, state)
                raise
            row["status"] = "ok"
            save_state(work, state)
        done = restore(work, state, source, data, pair, pins)
        return dict(status="complete", receipt=str(marker), c3=str(done["prior"]/C3_ZIP),
                    c4=str(done["history-a"]/C4_ZIP), c6=str(done["c6-a"]/C6_ZIP), sha256=pins["c6"][C6_ZIP])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Frozen canopy_fusion_C6_source.zip")
    parser.add_argument("--dataset", help="Official, unchanged v2 ZIP")
    parser.add_argument("--work", help="New, empty or previously initialized private directory")
    parser.add_argument("--cpus", help="Two assigned idle CPU IDs, in order, e.g. 2,7")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Perform preflight without extracting or running source")
    mode.add_argument("--inspect-source", action="store_true", help="Only inspect the frozen source, without the dataset")
    args = parser.parse_args(argv)
    if args.inspect_source:
        need(not any((args.dataset, args.work, args.cpus)), "Source-only inspection accepts --source alone")
    else:
        need(all((args.dataset, args.work, args.cpus)), "Supply --dataset, --work and --cpus")
        pair = cpu_pair(args.cpus)
        bind(pair)
    src = user_path(args.source)
    files = read_source(src)
    report = audit(files)
    if args.inspect_source:
        return report
    data = user_path(args.dataset)
    work = user_path(args.work, directory=True)
    need(not any(p.is_relative_to(work) for p in (data, src, Path(__file__).resolve())),
         "Keep the launcher and both ZIPs outside the work directory")
    env = runtime()
    if not work.exists() or not (work/"replay.json").exists():
        free_check(work, "prior")
    stamp = data_id(data)
    need(digest(data) == DATA and data_id(data) == stamp, f"Official v2 SHA-256 mismatch. Expected {DATA}")
    identity = dict(format=1, launcher=digest(Path(__file__).resolve()), source=SOURCE, dataset=DATA, runtime=env,
                    data_path=str(data), work=str(work), cpus=list(pair))
    return run_chain(work, data, pair, identity, files, report["output_pins"], args.check, stamp)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        print(json.dumps(main(), sort_keys=True, indent=2))
    except Exception as exc:
        print(f"BLOCKED ({type(exc).__name__}): {exc}", file=sys.stderr)
        sys.exit(2)
