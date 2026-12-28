#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 4 ]]
for p in "$@";do [[ "$p" == /* ]];done
[[ -f "$1" && ! -e "$2" && -d "$3/v3/base" && -f "$4" ]]
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=2026 CUDA_VISIBLE_DEVICES=''
src="$(cd "$(dirname "$0")" && pwd -P)"
exec "${PYTHON:-python3}" -Bu "$src/full.py" "$@"
