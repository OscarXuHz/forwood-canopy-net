#!/bin/bash
set -euo pipefail
[[ $# == 2 || $# == 3 ]]
src="$(cd "$(dirname "$0")" && pwd -P)"
inp="$(realpath "$1")"
out="$(realpath -m "$2")"
[[ ! -e "$out" && "$out" != "$src/"* ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=2026 MALLOC_ARENA_MAX=1
export PYTHON="${PYTHON:-python3}"
if [[ $# == 2 ]]; then
  bash "$src/v3/reproduce.sh" "$inp" "$out-v3"
  control="$out-v3/canopy_whorl_night.zip"
else
  control="$(realpath "$3")"
fi
exec "$PYTHON" -Bu "$src/build.py" "$inp" "$control" "$out"
