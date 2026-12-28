# Cylinder branch

Run bash cylinder/run.sh DATASET WORK V4SRC EPOCHS using absolute paths and a fresh work directory. Set PYTHON to the interpreter in the pinned v4 Linux x86-64 Python 3.12.3 environment. Use the original score/epochs.json without reformatting. The four raw outputs in WORK/pred use the same 1 cm bins as v4. The caller retains the v4 Norway whorls and all v4 stems.

Both training and inference use the same per-tree cylinder tracking and unsupervised branch votes. Voxel clusters in three overlapping radial bands provide robust local line intercepts at the stem surface. After suppressing nearby votes, pool 72 angular sectors to 24. The other channels encode five radial layers, surface coverage and local counts. Circular convolutions precede angular mean and maximum pooling and a temporal convolution stack. Each model is trained from scratch on all 189 official training trees, using the original 14-epoch cosine schedule stopped at its locked median epoch. Test scans are read only after fitting. No external data, pretrained weights or feature caches are needed.

Data credit: Lundberg et al., FOR-wood v2, Zenodo 24083541, CC BY-SA 4.0. OpenAI Codex assisted implementation and verification.
