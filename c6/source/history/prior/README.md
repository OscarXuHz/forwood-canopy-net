# Canopy Fusion C3

The output archive canopy_fusion_C3.zip contains branch_references.csv and stem_references.csv. The Norwegian branch rows and the complete stem file are copied byte for byte from the previous verified method. The new method is applied only to Finland and Sweden.

## Reproduction

Use Linux x86-64, Python 3.12.3, zlib 1.3, Bash, GNU coreutils, taskset, diffutils and the CPU packages in [requirements.txt](requirements.txt). Choose an empty output path outside the code tree and two assigned idle CPUs for a complete historical rebuild. Replace 0,1 with those CPUs. Set DATASET to the unmodified official ST_WhorlDetection_StemEstimation_v2.zip. Keep at least 86 GB free throughout historical processing in addition to space for temporary outputs. From the root of this source tree run

    PYTHON=python3 taskset -c 0,1 bash run.sh "$DATASET" ../out

The original [C2 workflow](canopy_fusion_C2/README.md) reconstructs the prior archive and network checkpoints. The C3 runner reuses the six needed network types and trains P on the 156 Finnish and Swedish training trees using [pfit.py](pfit.py). It checks every source file and the expected output hash. Historical stages validate exact numerical fingerprints. Kernel, package and compression versions can affect byte-level reproduction.

With a verified previous ZIP the following command skips its historical reconstruction and fits the networks from raw training data. The preceding archive is checked by SHA-256.

    PYTHON=python3 bash run.sh "$DATASET" ../new ../out/previous/canopy_fusion_C2.zip

The following replay accepts trusted checkpoints produced by this method and repeats prediction, assembly and independent validation.

    PYTHON=python3 bash run.sh "$DATASET" ../check ../out/previous/canopy_fusion_C2.zip ../out/previous/weights ../out/pnet.npz

For this release we used the verified C2 archive, original and independently refitted L checkpoints from its preparation, and both the original P model and a new fit from the official training data. We did not retrain the entire historical chain. The source includes the earlier code and fixed training group metadata. It omits scans, training labels, per-tree predictions, network checkpoints, private paths and credentials. This workflow reproduces the locked predictor and uses fixed calibration coefficients. It does not repeat historical model selection.

## Method details

Each of C, D, F, G, H and N in [the previous networks](canopy_fusion_C2/net.py) contributes 1/12 of the probability. H and N restore two augmented views and the original view to the same physical grid before averaging. P contributes 1/2. Its geometry code uses the same deterministic sampling rule for every tree, deriving the random stream from the common seed 12271227 and a file key. P uses 183 inputs, 32 hidden channels and seven dilation scales. Its training seed follows from the training list. See [feature construction](pnet/geometry.py) and [model](pnet/learn.py).

The final [deployment record](deploy.json) contains the inner validation panel scores, source decisions and fitted calibration coefficients. We fit a ridge logistic calibration to the conditional probability of a hit within 5 cm. The two accepted sources use all grid points as candidate locations. Their regular-grid fields are unused. Predictions must be at least 10 cm apart. The objective under the fitted point process is integrated exactly over phase intervals, while the search for a high-scoring set is approximate. [Validation](validate.py) checks coverage, syntax, order, finite values, retained bytes and diameter grids. It recombines all saved detector curves and verifies the expected F1 at the selected positions by explicit phase integration.

The five outer folds held out complete groups. The deployment selection averaged inner panels equally. Each source needed an improvement in mean tree F1 of at least 0.003 against its actual predecessor, improvements in at least three folds and half of the groups, and strictly positive gain after deleting each group in turn. We fixed weights and criteria before the comparison. Historical reuse, proxy group labels and deployment ensembling limit the interpretation of the development scores.

See [Method.txt](Method.txt) for tool disclosure and [prior attribution](canopy_fusion_C2/canopy_fusion_C/README.md) for the full Lundberg et al. data reference, Zenodo 24083541. Follow the attribution and share-alike requirements of the dataset and competition.
