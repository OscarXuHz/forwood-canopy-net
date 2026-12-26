#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && -f "$1" && ! -e "$2" ]] || { echo "Usage: bash run.sh DATA_ZIP NEW_OUTPUT_DIRECTORY" >&2; exit 2; }
src="$(cd "$(dirname "$0")" && pwd -P)"
dest="$(realpath -m "$2")"
[[ "$dest" != "$src" && "$dest" != "$src/"* ]] || { echo 'Use an output folder outside the source tree.' >&2; exit 2; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=2026 MALLOC_ARENA_MAX=1
exec "${PYTHON:-python3}" -B "$src/replay.py" "$1" "$dest"
