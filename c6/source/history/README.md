# Canopy Fusion C5

This is the 29 December development candidate, pending independent review. The prediction archive is separate from the reproducible source and training-fitted weights. The only C5 change relative to C4 is the Norwegian whorl output. C4 had previously changed only the Finnish whorl output relative to C3. C3 remains the separate 28 December choice.

## Tested replay

Use Linux x86-64, Bash, GNU coreutils, util-linux, g++ 13.3.0 with C++17, Python 3.12.3 and the CPU dependencies in [requirements.txt](requirements.txt). [environment.json](environment.json) records the environment. Use an authorized single idle CPU and the existing official v2 ZIP. Set DATASET to its absolute path, C3_ARCHIVE to the verified C3 prediction ZIP, CPU to the assigned CPU number, and OUT to an existing empty directory outside this source tree. From the extracted source root run

    sha256sum -c --quiet MANIFEST.sha256
    PYTHON=python3 taskset -c "$CPU" nice -n 8 bash replay.sh "$DATASET" "$OUT/a" "$C3_ARCHIVE"
    PYTHON=python3 taskset -c "$CPU" nice -n 8 bash replay.sh "$DATASET" "$OUT/b" "$C3_ARCHIVE"
    OPENBLAS_NUM_THREADS=1 taskset -c "$CPU" nice -n 8 python3 -B twice.py "$OUT/a" "$OUT/b"

The runner requires new output paths, checks the parent archive, compiles the renewal model in each output directory and starts a fresh process per active method. It reads only the unlabelled test LAZ members in this replay. It reconstructs the C4 control and the C5 candidate, audits both CSV members and retained rows, and checks the expected fingerprints. Two empty-directory replays also compare every component and final prediction array, including dtype and bytes. Exact bytes can depend on the numerical stack and compression library.

## Rebuilding the parent

C3 archive SHA-256 is `3566c64e6acd26cd6539a630a0ee4fd1317f4fdff15697d64e89ad6b26134f41`. If unavailable, the full historical source is under [prior](prior/README.md). With the resources listed there, build it separately using the following command and set C3_ARCHIVE to the resulting canopy_fusion_C3.zip before the single-CPU replay.

    PYTHON=python3 taskset -c "$TWO_ASSIGNED_CPUS" bash prior/run.sh "$DATASET" "$OUT/parent"

The C5 validation used the verified C3 archive. It did not repeat all earlier training. This release reproduces prediction from fixed trained parameters, with no training samples, raw point clouds, ground truth, compiled libraries or prediction archives in the source ZIP. Frozen split membership is included for the parent workflow. Model checkpoints may contain the official training membership identifiers and configuration metadata. Use only the packaged weights.

See [Method.txt](Method.txt) for the algorithm, [Trial_history.md](Trial_history.md) for counts, seeds and selection bias, [actual.json](actual.json) for the frozen decision, [MODEL_FILES.sha256](MODEL_FILES.sha256) for model hashes and [EXPECTED.sha256](EXPECTED.sha256) for expected outputs. The submission-shaped ZIP contains only branch_references.csv and stem_references.csv. No files have been submitted or published.
