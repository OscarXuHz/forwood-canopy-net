#!/bin/bash
set -euo pipefail
[[ $# == 4 && ! -e "$2" ]]
for p in "$@"; do [[ "$p" = /* ]]; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=2026 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=1
exec "${PYTHON:-python3}" -Bu "$(dirname "$0")/full.py" "$@"
