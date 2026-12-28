# Canopy Fusion C6 from the official v2 archive

This optional launcher rebuilds C3, obtains C4 from the bundled historical replay, then reproduces C6 with its supplied fitted parameters. It needs no earlier prediction ZIP. The original release stays unchanged.

**Verification status** — The frozen source passed a read-only dependency and checksum audit. The launcher passed 21 synthetic tests. The full Linux reconstruction, compiler probe, native CPU environment and numerical output have yet to be tested on a real host with this launcher. All published output hashes below are targets.

## One command

Use the Python interpreter from your prepared environment. Replace the three paths and the example CPU IDs with your own. Reserve two distinct idle logical CPUs that your Linux process may use. Only the first ID is used after C3.

```bash
python3.12 -I -B replay_c6.py \
  --source /input/canopy_fusion_C6_source.zip \
  --dataset /input/ST_WhorlDetection_StemEstimation_v2.zip \
  --work /scratch/my-c6-replay --cpus 2,7
```

The default command includes preflight, then starts a potentially expensive historical rebuild. Append `--check` to stop after preflight. It hashes both ZIPs, checks the host, pins the launcher to the two CPUs, verifies any completed stages and tests the CPU packages and a disposable C++17 shared library. It can create an empty work folder. It never starts a bundled pipeline in this mode.

Use a new or empty work directory under an existing parent, outside the launcher and both inputs. Existing work directories must be yours and have no group or other write permission. Keep this directory private, on a filesystem with working file locks and shared-library loading. Avoid symlink arguments, colons, backslashes and control characters in paths. Spaces are supported. Keep the input ZIPs immutable. Reserve **more than 86,000,000,000 free bytes plus temporary and output space** throughout the historical stage. The launcher checks initial free space. The nested pipeline checks it again during training and tests both CPUs for idleness. A successful preflight cannot reserve space or guarantee future CPU availability.

### Prepared host

- Linux x86-64, accessible `/proc`, CPython 3.12.3 with assertions, zlib 1.3, GNU Bash, GNU coreutils and diffutils, util-linux taskset, g++ 13.3.0 with C++17 headers. System utilities are resolved in `/usr/bin:/bin`. An absolute interpreter path preserves virtual environments.
- Install nothing through this launcher. Prepare the five pinned CPU packages in advance. The launcher disables user site packages, clears inherited Python overrides and sets CPU thread limits. It contains no download, installation or submission step. Run on an offline host if network isolation is required.
- The supplied material specifies the reference kernel and build in [source-audit.json](source-audit.json). Kernel, CPU features, native libraries and numerical behavior can still affect exact bytes. A mismatch blocks the next stage.

| Package | Required version |
|---|---|
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| laspy | 2.7.0 |
| lazrs | 0.8.2 |
| torch | 2.14.1+cpu |

### Expected SHA-256 values

| Object | SHA-256 |
|---|---|
| Frozen source ZIP | `53b6bf11e990a9aed9db13f2bd21344969545eaeaf451717129c5c0e150c8c00` |
| Official v2 ZIP | `e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461` |
| C3 | `3566c64e6acd26cd6539a630a0ee4fd1317f4fdff15697d64e89ad6b26134f41` |
| C4 control | `12d86f5aa276b2e68774b52d34c47e777fafc0d8b1cdbf73c8d840feec1f5a33` |
| C5 sibling | `56fc8d4c66aa9e25f9d8abee924020538592561c38a646a31fcdd313c98b0541` |
| C6 | `b05cb156046919f1341503bbf269f5929d836fe9d32b6d78be0cc09c4ecd3db3` |

## Results and recovery

On success, standard output is a JSON object with the verified C3, C4 and C6 paths, the C6 SHA-256 and the path to `replay.json`. With no failures the final archive is `004-c6-a/out/canopy_fusion_C6.zip` below the work directory. Always use the path printed by the launcher. A successful first C6 run still needs its second run and the paired comparison.

Each attempt has a numbered directory with `stdout.log` and `stderr.log`. The receipt records the invocation, working directory, exit status when available and verified fingerprints. Stage failure returns a nonzero status and keeps diagnostics. No downstream job is launched. There is no automatic launcher retry. The original v3 training pipeline has its own internal retry logic.

- After an ordinary failure, inspect the logs, correct the cause and repeat the same command. Verified steps are rechecked and reused. The first unfinished step gets a new directory. A failed full C3 step starts again from C3's entry point. A completed run is revalidated without repeating model work.
- A changed launcher, input identity, CPU pair, environment, stored command, successful log, protected output or extracted source invalidates reuse. Keep the evidence and use a fresh work directory after investigating. Never edit the receipt to bypass a guard.
- A pending or interrupted attempt blocks reuse. Check for surviving processes before starting a fresh workspace. Some historical processes create their own sessions. To request a stop between stages, create a file named `STOP` in the work directory. Remove it before resuming. This marker does not immediately interrupt running model code.
- Use only your own work directories. Receipts detect drift and retain evidence. They are local records without a digital signature.

## Independent checks without data

From the unpacked add-on directory, verify the add-on file list and run the source-only audit. The audit reads only the frozen source ZIP. It never extracts files, imports bundled modules or runs historical code.

```bash
sha256sum --quiet -c SHA256SUMS
python3.12 -I -B replay_c6.py --inspect-source --source /input/canopy_fusion_C6_source.zip | cmp - source-audit.json
```

The fixture suite requires Python 3.12, Bash and a writable add-on directory. Its stub processes receive small text markers. It uses simulated CPU binding and mocked environment checks. No data, prediction files, compiler or third-party packages are required.

```bash
python3.12 -I -B test_replay.py
```

See [CHAIN.md](CHAIN.md) for the step-by-step source and output map and [synthetic.log](synthetic.log) for the local test transcript. Use a lawfully obtained original v2 archive and observe the attribution and share-alike terms in the original documentation. This add-on contains no dataset, model parameters or prediction archive.
