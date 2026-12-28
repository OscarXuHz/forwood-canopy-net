# Six-view whorl probabilities

Use the same single-threaded CPU environment as the accompanying v4 source tree. Required packages are pinned in v4/v3/base/original.json and validated before training. The run needs the official [FOR-wood version 2 dataset](https://zenodo.org/records/24083541), the supplied v4 source root and the locked v6 epoch file. No data or trained weights are distributed here.

From the repository root, with PYTHON set to the interpreter, run

    bash views/run.sh "$DATASET" "$WORK" "$V4SRC" "$EPOCHS"

Pass absolute paths. WORK must be a new directory. This entry point rebuilds all projections directly from the official ZIP. It reads training whorl labels and uses the unlabeled query scans for inference. There is no training cache, network request, parameter search or model download. The output files under WORK/pred are s5027.npz, s6027.npz, s7027.npz and s8027.npz. Each contains 64 raw probability curves keyed by the original tree identifiers. The downstream ensemble retains the v4 Norwegian method. WORK/models contains the fitted CPU state tensors, including batch-normalization buffers.

The stem is straightened by subtracting the local tracked center at every point height. Six orthographic projections, at 30-degree increments over a half-turn, retain points within 72 cm of the axis. Rows are 1 cm high and columns are 4 cm wide. Features encode occupancy, log counts, absolute viewing depth and log counts beyond the local stem surface by at least 3 cm. A shared 2D encoder pools across image width. A 1D residual network then estimates whorl probabilities by height. Training samples one view per tree per epoch and randomly mirrors the view. Inference averages all six probabilities.

All 189 training trees contribute to each fit. The four run lengths are the medians of the five inner-validation selections for each seed, respectively 11, 10, 10 and 12 epochs. The original 14-step cosine schedule is retained and stopped at those fixed lengths. The two independent runs compare every state array and every prediction before integration.

Projection approach inspired by [Puliti et al.](https://arxiv.org/abs/2409.14755) and [Pehkonen et al.](https://doi.org/10.1093/forestry/cpaf006). No external code, weights or images from those papers were used. AI assistance included implementation and verification of this model.
