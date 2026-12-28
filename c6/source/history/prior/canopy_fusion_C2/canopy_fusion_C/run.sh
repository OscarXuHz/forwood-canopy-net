#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ $# -ge 2 && $# -le 4 ]] || { echo "bash run.sh DATASET NEW_OUTPUT [V6_INTEGRATION [C_DUAL_FITS]]" >&2;exit 2; }
src="$(cd "$(dirname "$0")" && pwd -P)"
export DATASET="$(realpath "$1")"
out="$(realpath -m "$2")"
export PYTHON="$(command -v "${PYTHON:-python3}")"
export PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=1 PYTHONHASHSEED=2026 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
unset PYTHONOPTIMIZE
[[ ! -e "$out" && ! -L "$2" && "$out" != "$src" && "$out" != "$src/"* ]]
(cd "$src" && sha256sum -c MANIFEST.sha256 --quiet)
echo "e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461  $DATASET" | sha256sum -c --quiet
mkdir -p "$out/tmp"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp"
if [[ $# == 2 ]]; then
  bash "$src/v7/run.sh" "$DATASET" "$out/legacy"
  old="$out/legacy/v6/integration"
else
  old="$(realpath "$3")"
  bash "$src/v7/run.sh" --reuse "$old" "$out/legacy"
fi
if [[ $# == 4 ]]; then
  fits="$(realpath "$4")"
else
  fits="$out/fits"
  for run in a b; do bash "$src/fit.sh" "$DATASET" "$fits/$run"; done
fi
for comp in stem whorl; do
  cmp "$fits/a/$comp/models.json" "$fits/b/$comp/models.json"
  diff -qr "$fits/a/$comp/pred" "$fits/b/$comp/pred"
done
for run in a b; do
  "$PYTHON" -Bu "$src/render.py" "$out/legacy/$run/canopy_whorl_v7.zip" "$old/$run/probabilities.npz" "$fits/$run" "$out/$run"
  "$PYTHON" -Bu "$src/verify.py" "$DATASET" "$out/legacy/$run/canopy_whorl_v7.zip" "$old/$run/probabilities.npz" "$fits/$run" "$out/$run"
done
for name in canopy_fusion_C.zip render.json check.json; do cmp "$out/a/$name" "$out/b/$name"; done
cp "$out/a/canopy_fusion_C.zip" "$out/"
(cd "$out" && sha256sum -c "$src/EXPECTED.sha256")
