#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 ]] || { echo 'Expected DATASET WORK V4SRC EPOCHS' >&2; exit 2; }
: "${PYTHON:?Set PYTHON to the Python interpreter}"
export PYTHONHASHSEED=2026 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
unset PYTHONOPTIMIZE
exec "$PYTHON" -Bu "$(cd "$(dirname "$0")" && pwd)/full.py" "$@"
