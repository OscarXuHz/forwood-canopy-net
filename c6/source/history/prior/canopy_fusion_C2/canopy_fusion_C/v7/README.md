# Canopy Whorl v7

This release changes only the Swedish whorl decoder. It preserves the v6 ensemble probabilities, all stem predictions and every Finnish and Norwegian branch row. The archive contains source code and fixed parameter records. It includes no scans, labels or fitted network weights.

## Reproduce

Use Linux x86-64, Python 3.12.3, zlib 1.3, Bash, GNU coreutils, taskset and the exact CPU packages in [v6/requirements.txt](v6/requirements.txt). Enable assertions. Use a new output folder outside the source tree. The top-level command verifies file fingerprints. Use the official [FOR-wood v2 dataset by Lundberg et al.](https://zenodo.org/records/24083541) and observe the competition's attribution and share-alike terms for data and derivatives. Set DATASET to the original ST_WhorlDetection_StemEstimation_v2.zip. Set PYTHON to the environment interpreter. Replace the example CPU numbers with the idle CPUs assigned to you.

### Rebuild from the official archive

    PYTHON=python3 taskset -c 0,1 bash run.sh "$DATASET" ../result

Exactly two allocated CPUs are required by the legacy rebuild. Keep at least 86 GB free throughout. The [v6 instructions](v6/README.md) describe the pinned numerical environment and intermediate checks. The release code uses the locked training schedules and decoder settings, including the Swedish rule in [deploy.json](deploy.json). Rebuilding from raw data does not rerun model selection. To reuse the exact old v4 ZIP and its two model sets, the optional accelerated v6 command is also supported.

    PYTHON=python3 taskset -c 0 bash run.sh "$DATASET" ../accelerated "$V4_ZIP" "$V3_MODEL_DIR"

### Reuse an existing double v6 run

    PYTHON=python3 taskset -c 0 bash run.sh --reuse ../result/v6/integration ../redecoded

This path expects a and b subdirectories each holding canopy_whorl_v6.zip and probabilities.npz. Both inputs are checked against fixed SHA-256 values. A submission ZIP alone lacks the probability curves. This release used the two original v6 runs with independent decoding and ZIP generation. The entire historical training chain was not executed again during v7 preparation. Exact historical hashes require compatible CPU kernels, library versions and ZIP compression.

All three paths produce canopy_whorl_v7.zip in the requested output folder. Its expected SHA-256 is `63797cb78ea0ee3dd507b531521b64855945944509b4a27d949ae71563685965`. The two runs must match byte for byte. A per-run report contains the old and new hashes, row counts and the fingerprints of unchanged output.

## Selection and scope

We froze the existing grouped five-fold probabilities from the v6 training comparison. For each fold, the inner probabilities came solely from slot zero within that fold. Only the three legacy models fitted without that slot entered the old half of the inner ensemble. For the other half, we replayed all 20 height-profile and 20 cylindrical runs and restored 20 original six-view checkpoints. All 60 runs had to reproduce the corresponding outer probabilities exactly. The outer ensemble retained the v6 twelve-model legacy half. Two network ensembles are distinct here because the other nine old models had trained on the inner group.

Each decoder independently maximised mean per-tree F1 over 45 combinations. Thresholds range from 0.20 to 0.60 by 0.05 and distances from 0.12 to 0.20 m by 0.02. Ties use the smallest Manhattan distance from (0.40, 0.14), then lexicographic order. The score uses one-to-one matching within 5 cm and ignores predicted heights more than 5 cm above the highest label. The supplemented decoder adds isolated geometric peaks at a distance of at least 0.112 m from existing peaks. The alternative skips that step. Both keep the network's 1.5-bin smoothing, minimum height of 0.40 m and top-peak fallback.

The paired comparison used one prefix per outer fold. The supplemented method scored 0.73180427, the alternative 0.77836956 and the original v6 with its earlier rules 0.73573615. The alternative improved the mean, matched or improved 4 of five groups and had a minimum gain of 0.02775372 after removing any one group. The original v6 score was a separate reference. We selected the final rule (0.45, 0.12 m) only after passing this check. The parameter record includes the full grid, its training scores and the fingerprint of the frozen development probabilities. The grid search code is in [decisions.py](decisions.py). Historical validation probabilities are excluded from distribution and are unnecessary for inference.

The inner split used six northern trees once and seven edge trees in each of the four remaining folds. Inner labels also selected checkpoints. A previous result with the old network prompted this comparison on the same 25 trees. Proxy groups, reused trees and earlier selection choices limit generalisation. See [Method.txt](Method.txt) and [v6/Method.txt](v6/Method.txt) for attribution, tool use and the earlier revision of the v6 threshold.
