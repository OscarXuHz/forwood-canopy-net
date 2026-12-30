#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# != 2 ]]; then echo 'Usage: bash reproduce.sh OFFICIAL_V2_ZIP NEW_OUTPUT_DIRECTORY' >&2; exit 2; fi
src=$(cd "$(dirname "$0")" && pwd -P)
export DATASET=$(realpath "$1")
out=$(realpath -m "$2")
[[ -f "$DATASET" && ! -e "$out" && ! -L "$2" && "$out" != "$src" && "$out" != "$src/"* ]]
py=$(realpath -s "$(command -v "${PYTHON:-python3}")")
[[ -x "$py" ]]
export PYTHON="$py" PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=1 PYTHONHASHSEED=2026 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PYTHONOPTIMIZE
(cd "$src" && sha256sum --quiet -c IMPLEMENTATION.sha256)
if [[ -f "$src/MANIFEST.sha256" ]]; then (cd "$src" && sha256sum --quiet -c MANIFEST.sha256); fi
mkdir -m 700 "$out"
cd "$out"
mkdir temp
export TMPDIR="$out/temp" XDG_CACHE_HOME="$out/temp" TORCH_HOME="$out/temp/torch"
export TORCHINDUCTOR_CACHE_DIR="$out/temp/compiler"
step() {
    [[ ! -e "$out/STOP" && ! -e "$out/../STOP" && ! -e "$out/core/STOP" ]]
    printf '%s start %s\n' "$(date -u +%FT%TZ)" "$*"
    "$py" -B -u "$src/$1" "${@:2}"
    printf '%s end %s\n' "$(date -u +%FT%TZ)" "$*"
}
cp -R "$src/native" runtime
sh runtime/one/native.sh
"$py" -B runtime/se_v2/build.py
for name in spine traces; do
    g++ -O3 -std=c++17 -fPIC -shared "runtime/w2fi/$name.cpp" -o "runtime/w2fi/$name.so"
done
basepath="${PYTHONPATH:-}"
export PYTHONPATH="$src/core:$basepath" C8_PHASE=fit
step phase_kernel.py
export PYTHONPATH="$basepath"
bash "$src/core/reproduce.sh" "$DATASET" "$out/core"
cd core
sha256sum --quiet -c TRAINED.sha256
sha256sum --quiet -c REPLICA.sha256
export C8_PHASE=blind PYTHONPATH="$out/runtime:$out/runtime/one:$src:$src/core:$basepath"
for name in link s1s3 s2 x2c whorl; do step members.py "$name"; done
step fuse.py
cd "$out"
step inventory.py
(cd "$src" && sha256sum --quiet -c IMPLEMENTATION.sha256)
if [[ -f "$src/EXPECTED.sha256" ]]; then sha256sum -c "$src/EXPECTED.sha256"; fi
printf '%s\n' "$out/canopy_fusion_M29.zip"
