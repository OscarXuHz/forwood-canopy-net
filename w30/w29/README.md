# Canopy Fusion W29

Canopy Fusion W29 estimates whorl heights and stem diameters from individual tree point clouds for FOR-wood v2. It rebuilds M29, preserves the reconstructed whorl CSV byte for byte and computes a new stem table. The prediction ZIP contains exactly two CSV files. The separate source tree contains the code and the required training-derived parameters.

**Evaluation status.** The separate five-block stem evaluation on 189 training trees gave a pooled root mean square error of 8.827325 mm for W29, 9.361537 mm for the four-profile mean and 9.343010 mm for Cv2. W29 had lower error in all five blocks against both controls. The evaluation reuses development sites. It provides no direct comparison with the complete M29 stem mixture. The inner comparisons in [Method.txt](Method.txt) informed development. The workflow below reproduces the fixed method and checks its outputs. It performs no scoring or selection.

## Inputs and runtime

Use an authorized copy of the unchanged official `ST_WhorlDetection_StemEstimation_v2.zip`. Its SHA-256 is `e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461`. Keep the ZIP intact. The training phase uses the supplied training data. Unlabelled target scans enter during inference and output checks. No old prediction file, remote service or external model is required.

Use Linux x86-64, Bash, GNU coreutils, g++ with C++17, Python 3.12.3 and the CPU packages in [requirements.txt](requirements.txt). The reference environment for the inherited M29 program was Ubuntu 24.04.4 with g++ 13.3.0. Plan for four available cores per run. The parent uses up to four workers, one numerical thread per worker. Its planning allowance was 16 GiB of memory and 10 GiB of disk per build. Allow additional space for the new audit files and retain both runs for comparison. Processor, compiler and library changes can affect final bits. Keep assertions enabled.

## Run once

Verify the source against its supplied checksums. Extract it and change into the source directory containing `reproduce.sh`, `mstem.py`, `mcombine.py`, `mpackage.py`, `mcompare.py` and `parent/`. Keep the parent tree and its manifests intact. Activate the matching Python environment. This example assumes the official ZIP is one level above the source. Use absolute paths and new output directories outside the source. The shell command creates each output directory. Keep logs and reports outside both output directories.

```bash
set -euo pipefail
SRC="$(pwd -P)"
WORK="$(dirname "$SRC")"
DATA="$WORK/ST_WhorlDetection_StemEstimation_v2.zip"
A="$WORK/W29_run_A"
B="$WORK/W29_run_B"
export PYTHON="$(command -v python3)"
unset PYTHONOPTIMIZE PYTHONSAFEPATH
bash "$SRC/reproduce.sh" "$DATA" "$A"
```

The reference builds regenerated the full parent outputs independently on the same machine. The signed parent programs and weights are unchanged. The corrected parent training and deployment descriptions accompany the source. The top-level manifest covers the documentation and both parent records.

The result is `$A/canopy_fusion_W29.zip`. The command builds the native modules locally. If CPU affinity is specified through `PACK_CORES`, its comma-separated, ascending list of CPU numbers must match the process affinity exactly. The parent and outer scripts check their inputs and stop on an identity mismatch. Start any replacement run in a new directory.

## Check two independent runs

In the same shell, repeat the build with the same input and software. Give each run its own compiled objects, fitted state, caches and outputs. The comparison command reads both runs and writes a JSON report to standard output.

```bash
bash "$SRC/reproduce.sh" "$DATA" "$B"
"$PYTHON" -B "$SRC/mcompare.py" "$A" "$B" > "$WORK/W29_comparison.json"
```

Require a successful exit, `byte_comparison` equal to `identical` and `independent_files` equal to `true`. The comparator rebuilds the ZIP and receipt in memory, verifies the audit inventory and numerical arrays, compares the files and calls the parent comparator. It checks the parent results as well as the final product. A matching ZIP alone is insufficient for this check.

## Expected output contract

| File in the prediction ZIP | Header | Rows excluding header | Units |
| --- | --- | ---: | --- |
| `branch_references.csv` | `TreeID,Z,whorl_number` | 3,157 | Z in metres, whorl numbers start at one per tree |
| `stem_references.csv` | `TreeID,Z,D` | 1,709 | Z and diameter D in metres |

The checks require 64 trees across Finland (45), Norway (7) and Sweden (12). Both CSVs use ASCII and LF line endings. Heights have six decimal places and diameters have seven. The registered SHA-256 of the inherited whorl CSV is `5484e1b9a3b9da3a577f5426468e0cdf6d5c842d8521d791db0fb5a9c4bf6f2a`. The stem file preserves the parent's complete tree and height order.

Each output directory contains the following records alongside the prediction ZIP.

- `parent/` contains the freshly rebuilt M29 run, including `fit.json`, `core/TRAINED.sha256`, `core/REPLICA.sha256`, `members/`, `checks/`, `FILES.json` and its intermediate prediction ZIP.
- `stem_references.csv` is the new diameter table. `stem_audit/` records the input provenance, geometry, component arrays and resulting diameters. In `stem_audit/index.json`, `fi_kernel` compares the fixed Finnish kernel used by W29 with the one regenerated for M29. The per-tree `cv2_different_rows` counts compare their seven-place outputs. The audit directory also contains 64 individual CSV files in `trees/` and 64 numerical archives in `arrays/`.
- `W29.json` records the package and table digests, coverage, changed-row count and audit inventory. Check these records against the independent comparison report. Any verification record inside `parent/` concerns M29 alone.

## Documentation

[Method.txt](Method.txt) describes inference and the evidence for each method. [HISTORY.md](HISTORY.md) gives the earlier comparisons, selection order, changes to the plan, previous exposure to platform summaries and fit counts. [Risk.md](Risk.md) covers uncertainty and sensitivity. [Training.json](Training.json) identifies the fitted populations and parameters. [Deployment.json](Deployment.json) maps the components to the execution steps. [Environment.json](Environment.json) covers the runtime and [Verification.json](Verification.json) covers the two-run check. Each record states the scope of the evidence it contains. [AI.md](AI.md) and [LICENSE.md](LICENSE.md) record assistance, attribution and distribution terms.
