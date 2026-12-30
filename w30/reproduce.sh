#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# != 2 && $# != 3 ]]; then
    echo 'Usage: bash reproduce.sh OFFICIAL_V2_ZIP OUTPUT [all|train|finish]' >&2
    exit 2
fi
mode=${3:-all}
case "$mode" in all|train|finish) ;; *) exit 2 ;; esac
SRC=$(cd "$(dirname "$0")" && pwd -P)
DATASET=$(realpath -- "$1")
OUT=$(realpath -m -- "$2")
[[ -f "$DATASET" && -d "$(dirname "$OUT")" && ! -L "$2" && "$OUT" != "$SRC" && "$OUT" != "$SRC/"* ]]
PYTHON=$(realpath -s -- "$(command -v "${PYTHON:-python3}")")
[[ -x "$PYTHON" && -f "$SRC/w30_run.py" && -f "$SRC/w29/reproduce.sh" ]]
export DATASET PYTHON PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=2026 MALLOC_ARENA_MAX=1 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PYTHONOPTIMIZE PYTHONSAFEPATH C8_PHASE
check() (
    [[ ! -e "$OUT/../STOP" && ! -e "$OUT/STOP" && ! -e "$OUT/w29/STOP" ]]
    cd "$SRC"
    sha256sum --quiet -c IMPLEMENTATION.sha256
    if [[ -f MANIFEST.sha256 ]]; then sha256sum --quiet -c MANIFEST.sha256; fi
)
run() {
    "$PYTHON" -B -u "$SRC/w30_run.py" "$1" "$DATASET" "$OUT"
}
check
if [[ "$mode" != finish ]]; then
    [[ ! -e "$OUT" && ! -L "$OUT" ]]
    mkdir -m 700 -- "$OUT"
    run train
    check
    if [[ "$mode" == train ]]; then exit 0; fi
fi
run preflight
check
bash "$SRC/w29/reproduce.sh" "$DATASET" "$OUT/w29"
check
run finish
check
if [[ -f "$SRC/EXPECTED.sha256" ]]; then (cd "$OUT" && sha256sum --quiet -c "$SRC/EXPECTED.sha256"); fi
printf '%s\n' "$OUT/canopy_fusion_W30.zip"
