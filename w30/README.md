# Canopy Fusion W30

W30 estimates stem diameters and whorl heights for FOR-wood v2. It adds a second stem estimator to the reconstructed W29 pipeline. The weight of the new estimate is fixed at 10%. The whorl table comes directly from the fresh W29 run.

## Environment and input

Use the unchanged official `ST_WhorlDetection_StemEstimation_v2.zip` obtained from the competition. Its SHA-256 is `e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461`. Do not extract, rename the internal directories or repack the dataset. This source archive contains no point clouds, reference-label tables or prediction CSVs.

Use Linux x86-64, Bash, GNU coreutils, Python 3.12.3, a C++17 compiler and the CPU packages in [requirements.txt](requirements.txt). The parent reference environment used Ubuntu 24.04.4 and g++ 13.3.0. Plan for four CPU cores, 16 GiB of memory and at least 10 GiB of working space per run, plus room for audit files. Keep assertions enabled. Use the same machine, libraries and compiler for both runs. Small floating-point differences can occur on a different system.

## Rebuild twice

Extract the source into a new location. Activate the matching environment and change into the directory containing this file. The example places the official ZIP beside the extracted source directory. Use two new output paths outside the source. The script creates each directory. Keep logs and comparison reports outside both directories.

```bash
set -euo pipefail
SRC="$(pwd -P)"
WORK="$(dirname "$SRC")"
DATA="$WORK/ST_WhorlDetection_StemEstimation_v2.zip"
A="$WORK/W30_run_A"
B="$WORK/W30_run_B"
export PYTHON="$(command -v python3)"
unset PYTHONOPTIMIZE PYTHONSAFEPATH PACK_CORES C8_PHASE
sha256sum --quiet -c MANIFEST.sha256
bash "$SRC/reproduce.sh" "$DATA" "$A"
bash "$SRC/reproduce.sh" "$DATA" "$B"
"$PYTHON" -B "$SRC/w30_compare.py" "$A" "$B" > "$WORK/W30_comparison.json"
```

Each invocation fits S from the official training partition, independently rebuilds W29 and applies the blend to the unlabelled scans. The output archive in each directory is `canopy_fusion_W30.zip`. It contains only `branch_references.csv` and `stem_references.csv` at its root. The nested W29 ZIP is an intermediate output. Keep the complete directory for verification.

The same workflow can run in two stages. Supply `train` as the third argument on a new path. This writes only `training.json` and `parameters.npz`. Then supply `finish` on that same path to reconstruct the parent and produce the output. Each run must create its own fitted state. The default command above performs these steps consecutively. A failed run can leave partial files. Use new directories for a fresh reproduction.

## Verification

The comparator rejects shared files and differing bytes. It verifies both parent runs, replays S from the full-precision model and the saved feature matrix, checks each diameter against the fixed blend, and checks the whorl bytes and height grid against W29. Its successful output includes `byte_comparison` set to `identical` and `independent_files` set to `true`. The parent comparison covers 1,524 files. The new comparison adds the two training files, numeric replay, both CSVs, run receipt and final ZIP.

[Method.txt](Method.txt) explains the change. The complete parent implementation, numerical assets, disclosures and method description are under [w29](w29/README.md). Their metrics and commands refer to that earlier version. The [selection history](HISTORY.md) and [verification record](Verification.json) describe the W30 comparison. [AI.md](AI.md) records assistance and the earlier development context. See [LICENSE.md](LICENSE.md) and the inherited attribution and terms in [w29/LICENSE.md](w29/LICENSE.md).
