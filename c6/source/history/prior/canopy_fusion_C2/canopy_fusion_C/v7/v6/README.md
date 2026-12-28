# Canopy Whorl v6

This package builds the FOR-wood SingleTree predictions. The prediction ZIP contains exactly two CSVs. This source tree contains the algorithms, fixed schedules, development choices and checksums. It excludes scans, learned weights and private caches.

## Environment

Use Linux x86-64, Python 3.12.3, zlib 1.3, Bash and GNU coreutils, with taskset and the exact CPU packages in [requirements.txt](requirements.txt) already available. Enable Python assertions and use an isolated environment with no conflicting modules. Use a fresh output path outside the source tree. Provide the original [FOR-wood v2 archive by Lundberg et al.](https://zenodo.org/records/24083541) with SHA-256 `e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461`. Follow the official attribution and share-alike terms for data and derivatives (CC BY-SA 4.0 under the challenge terms).

## Rebuild from the original archive

From this directory, set DATASET to the path of ST_WhorlDetection_StemEstimation_v2.zip. Replace the example cores with exactly two idle CPUs allocated to you. Keep at least 86 GB free throughout the legacy stage. Point PYTHON to the environment interpreter if needed.

    PYTHON=python3 taskset -c 0,1 bash run.sh "$DATASET" ../result

The bundled [v4 entry point](v4/README.md) first reconstructs the original geometry and training-based safeguards, then the 15 networks and Norwegian grid. Its prior stages enforce fixed numerical fingerprints. Different library builds, CPU kernels or compression versions can interrupt this chain. The v4 snapshot preserves the historical development helpers. Some of those helpers assume local working paths and are outside the release execution path. The top-level command passes the archive and all working directories explicitly. No downloads are performed.

## Reuse an exact older build

To skip reconstruction of the prior stages, provide the earlier v4 ZIP and a directory holding its two original model subdirectories a and b. For example, after the full command above, run

    PYTHON=python3 taskset -c 0 bash run.sh "$DATASET" ../fast ../result/base/canopy_whorl_v4.zip ../result/base-v3

The v4 ZIP must have SHA-256 `c0c53bb0501c4eca24aee5c5cfbb413ad8fffecea9eff1ccdd24fc3ed4f4bf25`. Each subdirectory needs lock.json with SHA-256 `f6df6aa49ff8c8def44814bd4cef43f510370266ebfa00ee444d3d2b66463c14` and its 15 matching NPZ files. The checks cover all weights, source, folds and parameters. The fast path still rebuilds all three new branches from raw scans twice.

## Release checks

Both paths write `integration/canopy_whorl_v6.zip` and `integration/receipt.json` below the output directory. Compare the resulting ZIP with [EXPECTED.sha256](EXPECTED.sha256). To check the extracted source, run `sha256sum -c MANIFEST.sha256`.

For this release we executed the fast stages separately. Each new branch ran twice in independent work directories on separate CPU cores, with single-threaded numerical libraries. Both fits recomputed their features from the archive. Each legacy model set ran separately on freshly reconstructed query profiles. Both reproduced all 57 original Finnish and Swedish whorl lists exactly. We verified all 24 new prediction files and the paired model states. The cylinder route records a hash over named tensors including shapes and dtypes. The other two routes compare stored arrays. We fused the two sets independently and required byte-identical prediction ZIPs. The public wrapper runs the same stages serially and verifies paired outputs directly. Development readiness files coordinate the parallel runs only. The complete historical retraining chain and the serial wrapper were not rerun end to end during this release.

## Fixed inference

The new routes use seeds 5027, 6027, 7027 and 8027, in that order. The training lengths are medians of the five inner validation selections in [epochs.json](epochs.json). Each network trains on all 189 training trees.

| Branch | 5027 | 6027 | 7027 | 8027 |
|---|---:|---:|---:|---:|
| Height profiles, including 34 angular and radial features | 13 | 12 | 12 | 11 |
| Cylindrical images with branch votes | 6 | 11 | 10 | 9 |
| Six orthographic views | 11 | 10 | 10 | 12 |

Within each new branch we average four probabilities per centimetre in float64. The original ensemble keeps its v4 averaging order and precision, then converts to float64. The probability is `0.5 * old + (curve + cylinder + views) / 6`. The decoder applies the original thresholds and minimum separations of 0.50 and 0.14 m for Finland and 0.40 and 0.12 m for Sweden. Sweden keeps its geometric peak supplement. Norwegian whorls and every stem CSV byte are copied from v4.

[Method.txt](Method.txt) documents attribution, tool use and the change in the validation criterion after seeing the earlier result. The new seeds test repeatability on the same grouped training folds. No hidden performance claim is made.
