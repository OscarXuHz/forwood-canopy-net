#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ $# == 3 ]]
src="$(cd "$(dirname "$0")" && pwd -P)"
input="$(realpath "$1")"
out="$(realpath -m "$2")"
parent="$(realpath "$3")"
[[ ! -e "$out" && ! -L "$2" && "$out" != "$src" && "$out" != "$src/"* ]]
py="$(realpath -s "$(command -v "${PYTHON:-python3}")")"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MALLOC_ARENA_MAX=1 PYTHONHASHSEED=2026 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
(cd "$src"; sha256sum --quiet -c MANIFEST.sha256)
mkdir -p "$out/tmp"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp" TORCH_HOME="$out/tmp"
cd "$out"
"$py" -Bu "$src/infer_native.py" "$input" "$out" "$parent"
"$py" -Bu "$src/check_rows.py" "$out" "$parent"
if [[ -e "$src/EXPECTED.sha256" ]]; then sha256sum -c "$src/EXPECTED.sha256"; fi
