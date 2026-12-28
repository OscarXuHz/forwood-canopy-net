set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd -P)"
export DATASET="$(realpath "$1")"
out="$(realpath -m "$2")"
export PYTHONPATH="$src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=1 PYTHONHASHSEED=2026 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
unset PYTHONOPTIMIZE
echo "e31b324172cc3125f0456c6a0668b00b2cf1681112a5a0c62cb9dd5292b2f461  $DATASET" | sha256sum -c --quiet
[[ ! -e "$out" && "$out" != "$src" && "$out" != "$src/"* ]]
mkdir -p "$out"/{tmp,stem,whorl}
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp"
for what in train infer; do
  for comp in whorl stem; do
    date -Is
    (cd "$out/$comp" && "${PYTHON:-python3}" -Bu "$src/$comp/rebuild.py" "$what")
  done
done
date -Is
