#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# != 2 ]]; then
    echo 'Usage: bash reproduce.sh OFFICIAL_V2_ZIP NEW_OUT' >&2
    exit 2
fi
SRC=$(cd "$(dirname "$0")" && pwd -P)
DATASET=$(realpath -- "$1")
OUT=$(realpath -m -- "$2")
[[ -f "$DATASET" && ! -e "$OUT" && ! -L "$2" && "$OUT" != "$SRC" && "$OUT" != "$SRC/"* ]]
PYTHON=$(realpath -s -- "$(command -v "${PYTHON:-python3}")")
[[ -x "$PYTHON" && -f "$SRC/mstem.py" && -f "$SRC/mcombine.py" ]]
export DATASET PYTHON PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=2026 MALLOC_ARENA_MAX=1 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PYTHONOPTIMIZE PYTHONSAFEPATH C8_PHASE
basepath="${PYTHONPATH:-}"

check_stop() {
    [[ ! -e "$OUT/../STOP" && ! -e "$OUT/STOP" && ! -e "$OUT/parent/STOP" && ! -e "$OUT/parent/core/STOP" ]]
}
check_source() (
    cd "$SRC"
    for manifest in IMPLEMENTATION.sha256 MANIFEST.sha256; do
        if [[ -f "$manifest" ]]; then sha256sum --quiet -c "$manifest"; fi
    done
    cd parent
    sha256sum --quiet -c IMPLEMENTATION.sha256
    sha256sum --quiet -c MANIFEST.sha256
)
check_source
(cd "$SRC" && "$PYTHON" -B -c 'import os, pathlib, mpackage as m; m.preflight(pathlib.Path.cwd(), pathlib.Path(os.environ["DATASET"]))')
mkdir -m 700 -- "$OUT"
check_stop
bash "$SRC/parent/reproduce.sh" "$DATASET" "$OUT/parent"
check_stop
cd "$OUT/parent/core"
sha256sum --quiet -c TRAINED.sha256
sha256sum --quiet -c REPLICA.sha256
export C8_PHASE=blind PYTHONPATH="$OUT/parent/runtime:$OUT/parent/runtime/one:$SRC/parent:$SRC/parent/core:$basepath"
export TMPDIR="$OUT" XDG_CACHE_HOME="$OUT" TORCH_HOME="$OUT/torch" TORCHINDUCTOR_CACHE_DIR="$OUT/compiler"
"$PYTHON" -B -u "$SRC/mstem.py" "$OUT"
check_stop
cd "$OUT"
export PYTHONPATH="$basepath"
"$PYTHON" -B -u "$SRC/mpackage.py" "$OUT"
check_stop
check_source
if [[ -f "$SRC/EXPECTED.sha256" ]]; then sha256sum --quiet -c "$SRC/EXPECTED.sha256"; fi
printf '%s\n' "$OUT/canopy_fusion_W29.zip"
