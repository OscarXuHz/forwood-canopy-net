# Canopy Fusion C6

For the tested replay, use Linux x86-64, Bash, GNU coreutils, util-linux and the CPU packages in [requirements.txt](requirements.txt). See [environment.json](environment.json) for the reference versions. Set DATASET to the official unmodified v2 ZIP, C4 to the verified C4 control archive, OUT to an existing empty folder outside the source tree and CPU to one assigned idle CPU. Run from this extracted directory.

    sha256sum -c --quiet MANIFEST.sha256
    PYTHON=python3 taskset -c "$CPU" nice -n 8 bash replay.sh "$DATASET" "$OUT/a" "$C4"
    PYTHON=python3 taskset -c "$CPU" nice -n 8 bash replay.sh "$DATASET" "$OUT/b" "$C4"
    OPENBLAS_NUM_THREADS=1 taskset -c "$CPU" nice -n 8 python3 -B twice.py "$OUT/a" "$OUT/b"

Each output path must be new. The runner verifies the code, trained parameters and C4 fingerprint. It loads only the seven Norwegian unlabelled LAZ payloads, checks the full list of 64 trees, predicts from the native M training parameters, preserves the other rows from C4 and writes canopy_fusion_C6.zip. Each run checks the CSV rows and reconstructs the selected positions from saved signals in a separate process. The paired check requires identical member, archive, manifest, raw array and array-file bytes. [EXPECTED.sha256](EXPECTED.sha256) records the expected output fingerprints.

C4 SHA-256 is `12d86f5aa276b2e68774b52d34c47e777fafc0d8b1cdbf73c8d840feec1f5a33`. To rebuild that control if necessary, follow [the parent workflow](history/README.md) in history. Each parent replay writes canopy_fusion_C4.zip alongside the earlier candidate. That workflow includes the full historical C3 source and instructions. Its optional full reconstruction needs separate resources. The C6 verification used the authenticated C4 archive, with no repetition of previous fitting experiments.

[Method.txt](Method.txt) explains adoption. [Trial_history.md](Trial_history.md) records prior knowledge and the secondary analysis. [Native_M.md](Native_M.md) describes the original training method. Those historical methods describe their own rounds. The current comparison is the one in Method.txt. The source archive is for inference from fitted parameters. It contains no prediction archive, raw cloud, reference-label table, compiled library or local user path. Historical split memberships and trained model metadata include official training identifiers. The separate candidate archive contains only branch_references.csv and stem_references.csv. No submission or publication has been made.
