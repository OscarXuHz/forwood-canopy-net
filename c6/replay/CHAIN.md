# How the parent chain closes

The frozen source contains the training programs for earlier generations and fitted models for the two later replay stages. The only external data input identified on the selected full path is the original v2 ZIP. This is a source and path argument. Whether the reconstructed bytes pass the pinned numerical checks remains an empirical question.

## The three entry points

Let S be the extracted `canopy_fusion_C6` directory, H its `history` subdirectory and P the `prior` subdirectory of H. D is the absolute path of the official v2 ZIP. All output arguments are absolute, nonexistent `out` directories under different attempt directories. The launcher sets `PYTHON` to the current environment's interpreter and prefixes each child command with `taskset -c MASK nice -n 8`.

| Step | Starting directory | Mask | Arguments after the prefix | Required result |
|---|---|---|---|---|
| 0 | P | Both IDs | `bash run.sh D P_OUT` | `P_OUT/canopy_fusion_C3.zip` and 13 historical pins |
| 1, 2 | H | First ID | `bash replay.sh D H_OUT P_OUT/canopy_fusion_C3.zip` | C4, C5 and manifest at each H_OUT root |
| 3 | H | First ID | `PYTHON -B twice.py H_A H_B` | Successful comparison with all 3 expected file digests |
| 4, 5 | S | First ID | `bash replay.sh D S_OUT H_A/canopy_fusion_C4.zip` | C6 ZIP, check, manifest and seven array files |
| 6 | S | First ID | `PYTHON -B twice.py S_A S_B` | Successful comparison with all 10 expected file digests |

These are step numbers for a clean run. P_OUT, H_A, H_B, S_A and S_B denote their respective output roots. Each process runs sequentially after its dependencies have passed.

Calling H with two arguments would pass one unchanged affinity mask into P and then `anonymous.py`. The v6 full path requires exactly two CPUs, while `anonymous.py` requires one. Building P explicitly and supplying its verified ZIP as argument three to H resolves this conflict. H copies its sources into `H_OUT/work`, compiles `Whorl1/renewal.so` there, runs LP, Whorl1, J and Norway and assembles both archives at H_OUT. The plan in `history/actual.json` is C5. C6's `infer_native.py` pins **C4**. Passing the C5 sibling, or looking under `work` for C4, fails the handoff.

## What happens inside P

Each row uses the two-argument full branch of its shell script. Source locations are relative to P. Output locations are relative to P_OUT. In the table, C means `canopy_fusion_C2/canopy_fusion_C`, V means `C/v7/v6`, and O means `previous/c1/legacy/v6`.

| Source location | Expected output path | How it is obtained |
|---|---|---|
| `V/v4/v3/base/run.sh` | `O/base-v3/v2/canopy_net_v2.zip` | `replay.py` rebuilds `baseline_check.zip`, `canopy_net_no_v2.zip` and the v2 archive through `finalize.py`. |
| `V/v4/v3/reproduce.sh` | `O/base-v3/canopy_whorl_night.zip` | `pipeline.py` invokes `deploy.py` and fits two model sets under `a` and `b`. Both `lock.json` files have the consumer's pin. |
| `V/v4/run.sh` | `O/base/canopy_whorl_v4.zip` | `build.py` requires the night archive. `base-v3` is a sibling of `base`. |
| `V/run.sh` | `O/integration/canopy_whorl_v6.zip` | `control.py` consumes v4 and the two v3 model directories. Curve, cylinder and views run twice. `fuse.py` supplies the archive and `integration/{a,b}/probabilities.npz`. |
| `C/v7/run.sh` | `previous/c1/legacy/canopy_whorl_v7.zip` | `rewrite.py` consumes v6 and its probability files with the pinned decoder. |
| `C/run.sh` | `previous/c1/canopy_fusion_C.zip` | `fit.sh` runs both whorl and stem from fresh training data, twice. `render.py` combines v7, v6 probabilities and the C fits. |
| `canopy_fusion_C2/run.sh` | `previous/canopy_fusion_C2.zip` | `rebuild.py` produces `previous/weights`. Rendering and verification use the C archive. |
| `run.sh` in P | `canopy_fusion_C3.zip` | `pfit.py` creates `pnet.npz`. `render.py` uses C2, its weights and this model. `validate.py` and the expected list run in P_OUT. |

No accelerated reuse branch of P, C2, C, v7, v6, v4 or v3 is selected. The early CPU literals 18 and 23 occur in the separate `v3/train.py` environment check. In the chosen path, `pipeline.py` reads the assigned CPUs and runs `deploy.py`. The latter imports model and prediction functions. Neither the standalone `train.py` main block nor the `judge.py` standalone evaluation path is called. The legacy home-directory data loader is outside this call path. The active v2 blind feature loader remaps the supplied archive via a read callback.

## Evidence and limits

[The source audit](source-audit.json) lists the 15 shell file hashes, exact relative names, line numbers for inspected call sites, 14 prior pins, 3 history pins and 10 C6 pins. Each SHA-256 manifest covers all files in its own subtree except itself. The seven coverage counts from S through v6 are 246, 213, 148, 134, 110, 82 and 73. They overlap. The single archive contains 247 files. The two model lists cover 10 and 35 entries, the decoder list covers one, and the oldest reference checks 26 joint sources. Eight requirements files agree with both environment records and the base reference.

The outer SHA-256 is verified before ZIP parsing. The reader accepts only bounded stored regular files under the exact release root with simple relative paths. It rejects traversal, aliases, duplicate names, file-directory collisions, symlinks, special files, encrypted records and other compression modes. Files are created exclusively under a private work directory and checked before and after each stage. The launcher treats the official ZIP as an opaque file. Only the original programs interpret that data during a future real run.

The source audit parses all 120 Python files and inventories import roots. It checks embedded hashes and selected shell call sites against the exact authenticated release. It does not emulate all runtime branches. The historical stages refit models and the later stages reuse shipped parameters. This is a prediction replay with upstream reconstruction. It does not refit the native C6 model, evaluate held-out labels or measure prediction quality.
