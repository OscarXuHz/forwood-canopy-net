#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ $# -ge 2 && $# -le 4 ]] || { echo "bash run.sh DATASET NEW_OUTPUT [C1_ARCHIVE [WEIGHTS]]" >&2;exit 2; }
src="$(cd "$(dirname "$0")" && pwd -P)"
export DATASET="$(realpath "$1")"
out="$(realpath -m "$2")"
export PYTHON="$(realpath "$(command -v "${PYTHON:-python3}")" -s)"
export PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=1 PYTHONHASHSEED=2026 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
unset PYTHONOPTIMIZE
[[ ! -e "$out" && ! -L "$2" && "$out" != "$src" && "$out" != "$src/"* ]]
(cd "$src" && sha256sum -c MANIFEST.sha256 --quiet)
echo "e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461  $DATASET" | sha256sum -c --quiet
mkdir -p "$out/tmp"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp"
if [[ $# == 2 ]]; then
  bash "$src/canopy_fusion_C/run.sh" "$DATASET" "$out/c1"
  base="$out/c1/canopy_fusion_C.zip"
else
  base="$(realpath "$3")"
fi
if [[ $# == 4 ]]; then
  weights="$(realpath "$4")"
else
  weights="$out/weights"
  (cd "$out" && "$PYTHON" -Bu "$src/rebuild.py")
fi
cd "$out"
"$PYTHON" -Bu "$src/render.py" "$base" "$weights"
"$PYTHON" -Bu "$src/verify.py" "$DATASET" "$base"
sha256sum -c "$src/EXPECTED.sha256"
