#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 2 || $# == 4 || ( $# == 3 && "$1" == --reuse ) ]] || { echo 'bash run.sh DATASET OUT [V4_ZIP MODEL_DIR] or bash run.sh --reuse V6_INTEGRATION OUT' >&2; exit 2; }
src="$(cd "$(dirname "$0")" && pwd -P)"
export PYTHON="$(command -v "${PYTHON:-python3}")"
export PYTHONHASHSEED=2026 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MALLOC_ARENA_MAX=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
unset PYTHONOPTIMIZE
(cd "$src" && sha256sum -c MANIFEST.sha256 --quiet)
if [[ $# == 3 ]]; then
  old="$(realpath "$2")"
  out="$(realpath -m "$3")"
  [[ "$out" != "$old/"* ]]
else
  out="$(realpath -m "$2")"
  old="$out/v6/integration"
fi
[[ ! -e "$out" && "$out" != "$src" && "$out" != "$src/"* ]]
mkdir -p "$out/tmp"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp"
if [[ $# != 3 ]]; then
  bash "$src/v6/run.sh" "$1" "$out/v6" "${@:3}"
fi
for rep in a b;do
  "$PYTHON" -Bu "$src/rewrite.py" "$src/v6" "$old/$rep" "$out/$rep" "$src/deploy.json"
done
cmp "$out/a/report.json" "$out/b/report.json"
cmp "$out/a/canopy_whorl_v7.zip" "$out/b/canopy_whorl_v7.zip"
cp "$out/a/canopy_whorl_v7.zip" "$out/"
(cd "$out" && sha256sum -c "$src/EXPECTED.sha256")
