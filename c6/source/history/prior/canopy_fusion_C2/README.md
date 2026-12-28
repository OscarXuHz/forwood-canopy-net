# Canopy Fusion C2

The output is canopy_fusion_C2.zip. It contains branch_references.csv and stem_references.csv. The latter is the unchanged byte stream from the included predecessor method. The reproduction code uses the official competition archive and the locked training split metadata. It contains no LAZ files, labels, per-tree predictions, neural weights or account information.

## Run from this directory

Use Linux x86-64, Python 3.12.3 with [requirements.txt](requirements.txt), zlib 1.3, Bash, GNU coreutils, taskset and diffutils. Use the CPU builds, keep assertions enabled and allocate two available CPUs for the complete historic workflow. Set DATASET to the original ST_WhorlDetection_StemEstimation_v2.zip. Choose a fresh output directory outside the source and replace 0,1 with your assigned CPUs.

    PYTHON=python3 taskset -c 0,1 bash run.sh "$DATASET" ../out

This first executes the [C1 reproduction](canopy_fusion_C/README.md), including its historical stages. Keep at least 86 GB free through the historical stages in addition to the space needed for temporary storage. CPU kernels, package versions, compression and floating-point implementations can affect exact reproduction. The manifest and expected output hashes are checked by the runner.

If the exact previous candidate is available, pass it as argument three to bypass the historical reconstruction. C2 checks its SHA-256, retrains all 35 required networks, refits the Norwegian model, and generates and verifies the candidate.

    PYTHON=python3 bash run.sh "$DATASET" ../new ../out/c1/canopy_fusion_C.zip

Argument four can point to the 35 already rebuilt CPU checkpoints from this method. This still refits the Norwegian model, recomputes the curves and candidate, rechecks all 64 scans against both files and verifies the hashes.

    PYTHON=python3 bash run.sh "$DATASET" ../check ../out/c1/canopy_fusion_C.zip ../new/weights

## Reproduction scope

The runner reproduces the frozen predictor. It retains the original group assignments and deployment settings, including the Swedish calibration coefficients. It does not repeat the model search, development comparison or uncertainty study. For this release we used a previously verified C1 archive. We compared frozen component checkpoints against clean refits from the original competition training data and verified separate prediction runs. The entire historical pipeline was not retrained for this release.

* [rebuild.py](rebuild.py) recomputes geometry and trains seven network variants on five four-block subsets. B is a local classifier. C and F are axial convolutional models. D and G use sectors as well. H applies the D architecture to augmented views. N uses these views and a multiscale bidirectional recurrent architecture. See [fit.py](fit.py), [train.py](train.py) and [views.py](views.py) for fixed seeds, schedules and transformations.
* [render.py](render.py) averages the five models of each type. Finland uses C and D with weights 1/3 each, and F, G, H and N with 1/12 each. Sweden uses B with 1/6, C and D with 1/4 each, and F, G, H and N with 1/12 each. The overlapping C and D terms reflect the original 50/50 blend. The constituent averages retain their original floating-point conventions. Tree names serve solely for file joins, acquisition source and training splits.
* [deploy.json](deploy.json) contains the locked actions. In Sweden the A settings supply the BCD component choice only. The decision is made by [expected.py](expected.py) using a five-panel average of training-only calibration parameters. Its regular-spacing field is unused for Sweden. The expected score integrates over phases in a fitted point process. Search is approximate. In Norway the full fitting data passed the predeclared localization gate and [method_j.py](method_j.py) fits a single penalized logistic model.
* Each outer fold excluded whole groups. Its four inner blocks supplied predictions for deciding between two decoders in Finland and Sweden, and between regular spacing, local detection and deleting spacing points in Norway. The expected-score calibrator used the other three blocks to predict each inner block, then all four to predict the outer block. Lower-level fits overlap. Historical selections used inner validation. Deployment used equal averages across the five inner panels. Comparison used per-tree F1, one-to-one matching within 5 cm and omission of predictions more than 5 cm above the final reference. The gains and limitations concern a repeatedly used training set.
* [verify.py](verify.py) checks both ZIP members, formatting, scan coverage, diameter grids and byte preservation. It reconstructs both Finnish and Swedish mixtures, independently decodes Finnish and Norwegian positions, replays Swedish optimization and checks the final Swedish objective by explicit phase integration.

## Attribution

See [Method.txt](Method.txt) for methods and tool disclosure, and [the previous source](canopy_fusion_C/README.md) for full data attribution and history. We used Lundberg et al., FOR-wood v2, Zenodo 24083541. Observe the dataset and competition attribution and share-alike requirements when handling derivatives.
