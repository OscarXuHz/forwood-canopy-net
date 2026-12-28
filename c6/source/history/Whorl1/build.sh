set -eu
g++ -std=c++17 -Wall -O3 -fopenmp-simd -ffp-contract=off -fPIC -shared renewal.cpp -o renewal.so
