# Canopy Fusion C

The target archive is `canopy_fusion_C.zip`. Its two members are `branch_references.csv` and `stem_references.csv`. Only the Finnish branch rows and stem diameters change relative to Canopy Whorl v7. All code executes on CPU. No external training material is required.

## Rebuild

Use Linux x86-64 with Python 3.12.3, zlib 1.3, GNU Bash, coreutils, diffutils, taskset and the pinned CPU packages in [requirements.txt](v7/v6/requirements.txt). Use two allocated, idle CPUs for a complete rebuild. The legacy runner checks available disk and CPU affinity. Allow at least 86 GB free throughout the legacy stages and additional space for temporary outputs. Keep assertions enabled. Run from this source root and choose a fresh output directory outside it.

Set DATASET to the unmodified official `ST_WhorlDetection_StemEstimation_v2.zip`. Replace 0,1 with your two allocated CPU numbers.

    PYTHON=python3 taskset -c 0,1 bash run.sh "$DATASET" ../result

The runner builds the legacy probabilities and baseline, trains and queries the new components twice in separate directories, verifies both result archives independently and checks them against [EXPECTED.sha256](EXPECTED.sha256). The target is `../result/canopy_fusion_C.zip`. Each replica has its own model fingerprints, decoded result and verification report. CPU kernels, numerical libraries and compression can affect byte-level reproducibility.

If both v6 integration folders already exist, the following command regenerates v7, retrains both new components and builds both candidates. The v6 input must contain a/ and b/, each with a verified `canopy_whorl_v6.zip` and `probabilities.npz`.

    PYTHON=python3 taskset -c 0,1 bash run.sh "$DATASET" ../new ../prior/v6/integration

A fourth argument may point to already extracted C replicas from this exact version. This checks duplicate model fingerprints, compares predictions, regenerates v7, reassembles the two ZIPs, independently decodes the Finnish peaks and checks every diameter. Use the parent directory of a/ and b/ as the final argument.

    PYTHON=python3 taskset -c 0,1 bash run.sh "$DATASET" ../check ../prior/v6/integration ../new/fits

We ran [fit.sh](fit.sh) from raw data twice, in separate four-core CPU sets, with one thread per worker. We checked the resulting parameters against the frozen development fits. We used two existing v6 integration runs for the historical component and reran the last command from an extracted copy of this source archive. The entire historical training sequence was not repeated for this release.

## Decisions and limitations

We froze candidate definitions and acceptance criteria before comparing the new combinations. The evaluation used 189 training trees in 27 groups. Each outer fold held out whole groups. The four remaining blocks provided inner validation. We had previously seen results from the component models on these same trees. This is a development comparison. The group labels are proxies for acquisition sites. We do not know the platform's equal-spacing reference.

* Finnish whorls. The new sequence models are called C and D in [whorl/models.py](whorl/models.py). The inner selection considered a local classifier, both networks, the average of the two networks, and the three-model average. Each outer fold used its own selection. For deployment, the mean of the five inner validation surfaces selected the two-network average. We fit both models on each four-fold training set. The legacy output is defined by [v7](v7/README.md). We average the two probability curves equally after interpolating the new grid at half-centimetre offsets. Beyond its support we use the legacy probability.
* Decoding. The common inner slot was slot zero in each fold. Only three old networks excluded that slot. The outer ensemble used all twelve eligible old networks. The inner slot also informed historical checkpoint selection. For each source, the decoder maximised tree-mean F1 over 45 threshold and spacing pairs. The final Finnish choice maximises the mean of five inner score surfaces. [rule.json](rule.json) records the full surface and fixed parameters. We required a gain of at least 0.003 versus the incumbent, a gain over the matched reselected control, gains in at least three folds and half the groups, positive gain after dropping each group in turn and a positive average gain with ±1 cm relative shifts. The Swedish trial scored 0.77829 versus 0.77837, so its output remains unchanged. The Norwegian decoder remains unchanged.
* Stems. [stem/models.py](stem/models.py) defines 23 component predictions. Each fold fitted source-specific nonnegative unit-sum coefficients on its inner predictions, minimising mean squared error in millimetres plus the squared coefficient norm. For deployment, the same rule used all grouped cross-predictions. The release fixes these coefficients in [stem_rule.json](stem_rule.json) and refits the estimator on all training trees. The legacy stem estimator used training-only calibration, a quality safeguard and a separately estimated Norwegian inner weight. We fixed the final blend at 80% legacy and 20% new before evaluation. Acceptance required pooled RMSE improvement of at least 0.05 mm, three improved folds, positive gain after deleting each group, no source losing more than 0.10 mm and improvement after dropping the five trees with largest incumbent squared error.
* Sensitivity. The 2.5th and 97.5th percentiles of the gains over 10,000 grouped resamples were −0.00809 to +0.01899 for Finnish F1 and −0.147 to +0.428 mm for pooled RMSE reduction. The latter used resampling within sources. Lower stem error through 2 m rose from 8.365 to 8.392 mm. This resampling conditions on existing fits and excludes retraining variation.

The executable reproduces the locked prediction method. It uses fixed deployment rules and saved training-group assignments. It does not repeat the historical selection experiments. Source metadata includes split keys, coefficient tables, aggregate validation results and fingerprints. No point clouds, training labels, per-tree predictions, fitted network checkpoints, contacts or account credentials are distributed.

## Attribution

Lundberg, P., Puliti, S., Pyörälä, J., de Paula Pires, R., Mukhopadhyay, R., Persson, H. J., Olofsson, K., Ideström, P., Cattaneo, N., Fischer, C. and Astrup, R. (2026). [FOR-wood v2](https://doi.org/10.5281/zenodo.24083541). Zenodo. Follow the dataset and competition attribution and share-alike terms for data and derivatives. The development team applied CC BY-SA 4.0 to data handling. The code extracts features and generates predictions. See [Method.txt](Method.txt) for tool use and [the historical method](v7/v6/Method.txt) for earlier experiments and attribution.
