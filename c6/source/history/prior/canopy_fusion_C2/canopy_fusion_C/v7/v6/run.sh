#!/bin/bash
# Full rebuild: DATASET OUT. Accelerated rebuild: DATASET OUT V4_ZIP V3_MODELS.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 4 ]] || { echo 'bash run.sh DATASET OUT [V4_ZIP V3_MODELS]' >&2; exit 2; }
src="$(cd "$(dirname "$0")" && pwd -P)"
dataset="$(realpath "$1")"
out="$(realpath -m "$2")"
[[ -f "$dataset" && ! -e "$out" && ! -L "$2" && "$out" != "$src" && "$out" != "$src/"* ]]
export PYTHON="$(command -v "${PYTHON:-python3}")"
[[ -x "$PYTHON" ]]
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=2026 MALLOC_ARENA_MAX=1
unset PYTHONOPTIMIZE
(cd "$src" && sha256sum -c MANIFEST.sha256 --quiet)
mkdir -p "$out/tmp" "$out/integration"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp"
if [[ $# == 2 ]]; then
    "$PYTHON" -B -c 'import os; assert len(os.sched_getaffinity(0))==2, "Allocate two idle CPUs for the legacy pipeline"'
    bash "$src/v4/run.sh" "$dataset" "$out/base"
    base="$out/base/canopy_whorl_v4.zip"
    models="$out/base-v3"
else
    base="$(realpath "$3")"
    models="$(realpath "$4")"
    [[ -f "$base" && -d "$models/a" && -d "$models/b" ]]
fi
for rep in a b; do
    "$PYTHON" -Bu "$src/control.py" "$dataset" "$base" "$models/$rep" "$out/integration/$rep"
done
cmp "$out/integration/a/control.json" "$out/integration/b/control.json"
cmp "$out/integration/a/control.npz" "$out/integration/b/control.npz"
for route in curve cylinder views; do
    mkdir "$out/$route"
    for rep in a b; do
        bash "$src/$route/run.sh" "$dataset" "$out/$route/$rep" "$src/v4" "$src/epochs.json"
    done
done
"$PYTHON" -Bu "$src/fuse.py" "$base" "$out" "$out/integration" rebuild
cmp "$out/integration/a/canopy_whorl_v6.zip" "$out/integration/b/canopy_whorl_v6.zip"
(cd "$out/integration" && sha256sum -c "$src/EXPECTED.sha256")
printf '%s\n' "$out/integration/canopy_whorl_v6.zip"
