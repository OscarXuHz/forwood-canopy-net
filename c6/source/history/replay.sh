#!/usr/bin/env bash
# Linux x86-64, one assigned CPU, use an empty output path.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 ]]
src="$(cd "$(dirname "$0")" && pwd -P)"
export DATASET="$(realpath "$1")"
out="$(realpath -m "$2")"
[[ ! -e "$out" && ! -L "$2" && "$out" != "$src" && "$out" != "$src/"* ]]
export PYTHON="$(realpath -s "$(command -v "${PYTHON:-python3}")")"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MALLOC_ARENA_MAX=1 PYTHONHASHSEED=2026 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
(cd "$src" && sha256sum --quiet -c MANIFEST.sha256)
mkdir -p "$out/tmp" "$out/work"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp" TORCH_HOME="$out/tmp"
if [[ $# == 3 ]];then
  base="$(realpath "$3")"
else
  bash "$src/prior/run.sh" "$DATASET" "$out/upstream"
  base="$out/upstream/canopy_fusion_C3.zip"
fi
echo "3566c64e6acd26cd6539a630a0ee4fd1317f4fdff15697d64e89ad6b26134f41  $base" | sha256sum -c --quiet
cp -R "$src/." "$out/work/"
cd "$out/work"
(cd Whorl1 && bash build.sh)
if [[ -d Point ]];then
 (cd Point && for name in spine traces boost;do g++ -O3 -std=c++17 -fPIC -shared -o "$name.so" "$name.cpp";done)
fi
if [[ -d Target ]];then (cd Target && bash build.sh);fi
for name in LP Whorl1 J Point Field Norway Upper Target;do
  if [[ "$name" == LP || "$name" == J || -d "$name" ]];then
    "$PYTHON" -Bu anonymous.py "$name" "$base" "$out"
  fi
done
"$PYTHON" -Bu assemble.py "$base" "$out"
"$PYTHON" -Bu audit_run.py "$base" "$out"
if [[ -e "$src/EXPECTED.sha256" ]];then (cd "$out" && sha256sum -c "$src/EXPECTED.sha256");fi
