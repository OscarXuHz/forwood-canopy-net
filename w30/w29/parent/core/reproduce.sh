#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# != 2 ]]; then echo 'bash reproduce.sh OFFICIAL_V2_ZIP NEW_OUTPUT_DIRECTORY' >&2; exit 2; fi
src=$(cd "$(dirname "$0")" && pwd -P)
export DATASET=$(realpath "$1")
out=$(realpath -m "$2")
[[ -f "$DATASET" && ! -e "$out" && ! -L "$2" && "$out" != "$src" && "$out" != "$src/"* ]]
py=$(realpath -s "$(command -v "${PYTHON:-python3}")")
[[ -x "$py" ]]
export PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=1 PYTHONHASHSEED=2026 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$src:${PYTHONPATH:-}"
unset PYTHONOPTIMIZE
(cd "$src" && sha256sum --quiet -c IMPLEMENTATION.sha256)
mkdir -m 700 "$out"
cd "$out"
mkdir lib temp
export TMPDIR="$out/temp" XDG_CACHE_HOME="$out/temp" TORCH_HOME="$out/temp/torch"
export TORCHINDUCTOR_CACHE_DIR="$out/temp/compiler"
step() {
    [[ ! -e STOP && ! -e ../STOP ]]
    printf '%s begin %s\n' "$(date -u +%FT%TZ)" "$*"
    "$py" -B -u "$src/$1" "${@:2}"
    [[ $(du -s -k . | cut -f1) -lt 5500000 ]]
    printf '%s finish %s\n' "$(date -u +%FT%TZ)" "$*"
}
step support.py
for name in spine traces; do
    g++ -O3 -std=c++17 -fPIC -shared "$src/transfer/$name.cpp" -o "lib/$name.so"
done
g++ -std=c++17 -Wall -O3 -fopenmp-simd -ffp-contract=off -fPIC -shared "$src/fi/renewal.cpp" -o lib/renewal.so
for mod in base.rebuild stack.rebuild layer.rebuild fi.rebuild no.rebuild transfer.full transfer.deploy; do
    component=${mod%.*}
    script=${mod#*.}
    (cd "$out" && PYTHONPATH="$src/$component:$PYTHONPATH" "$py" -B -c "import $script")
done
export C8_PHASE=fit
step transfer/full.py
step layer/rebuild.py fit
step layer/rebuild.py held
step transfer/deploy.py fit
step stack/rebuild.py fit
step base/rebuild.py
sha256sum --quiet -c TRAINED.sha256
export C8_PHASE=blind
step layer/rebuild.py predict
step transfer/deploy.py predict
step fi/rebuild.py
step no/rebuild.py
step stack/rebuild.py predict
sha256sum --quiet -c TRAINED.sha256
step assemble.py
step verify.py
if [[ -f "$src/EXPECTED.sha256" ]]; then sha256sum -c "$src/EXPECTED.sha256"; fi
printf '%s\n' "$out/canopy_fusion_C8.zip"
