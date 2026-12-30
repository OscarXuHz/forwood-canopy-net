#!/bin/sh
# Optional S1 dependencies only, in a fresh copy of this portable source.
set -eu
cd "$(dirname "$0")"
for d in stem_ports/_target stem_ports/_radius; do
    test ! -e "$d/rings.so" || { echo "$d/rings.so already exists" >&2; exit 2; }
done
"${CXX:-g++}" -O3 -std=c++17 -fno-fast-math -ffp-contract=off -fPIC -shared stem_ports/_target/rings.cpp -o stem_ports/_target/rings.so
"${CXX:-g++}" -std=c++17 -O3 -fPIC -shared stem_ports/_radius/rings.cpp -o stem_ports/_radius/rings.so
