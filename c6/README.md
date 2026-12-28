# Canopy Fusion C6

C6 is the current version of our entry for the FOR-wood whorl detection and stem estimation challenge ([Codabench 18295](https://www.codabench.org/competitions/18295/)). It predicts branch whorl heights and stem diameters from single-tree point clouds. [Method.txt](Method.txt) describes the approach, the validation and its limits.

| Path | Contents |
|---|---|
| [source](source) | Full source and fitted parameters, unpacked for reading |
| [canopy_fusion_C6_source.zip](canopy_fusion_C6_source.zip) | The same frozen files as one archive, used by the launcher |
| [replay](replay) | One-command launcher that rebuilds the prediction archive |

## Reproduce

Use Linux x86-64, CPython 3.12.3, g++ 13.3.0 and the CPU packages listed in [replay/README.md](replay/README.md). Download the official v2 archive from [Zenodo 24083541](https://doi.org/10.5281/zenodo.24083541). Reserve two idle CPUs and more than 86 GB of free disk space.

```bash
python3.12 -I -B replay/replay_c6.py \
  --source canopy_fusion_C6_source.zip \
  --dataset /input/ST_WhorlDetection_StemEstimation_v2.zip \
  --work /scratch/my-c6-replay --cpus 2,7
```

Add `--check` to stop after the preflight. The launcher needs absolute or relative paths without symlinks, and an empty work directory outside this repository.

We ran this command from an empty directory on Linux on 28 December 2026. It finished in 2 hours. All seven stages exited with code 0 and every output matched its expected fingerprint. The C6 prediction archive has SHA-256 `b05cb156046919f1341503bbf269f5929d836fe9d32b6d78be0cc09c4ecd3db3`. The launcher retrains the C3 models from the official training data. The later C4 and C6 stages load the fitted parameters supplied in the source archive.

## Notes on the frozen files

The files in source and replay are byte-identical to the versions used in that run, so their checksums stay valid. Some status notes inside them were written before the run and before release. This page has the current status.

Correction, 28 December 2026: the method notes inside the frozen source say that we used no leaderboard feedback. That is incomplete. The results of our first submission led us to add the general stem safeguard described in [v2](../v2/README.md). [Method.txt](Method.txt) in this folder has the corrected statement. The predictions are unchanged.

The repository contains no point clouds, reference labels or prediction archives. The dataset is by Lundberg et al. (2026). Zenodo lists it as CC BY 4.0, while the licence inside the archive and the challenge pages say CC BY-SA 4.0. We follow the stricter terms.
