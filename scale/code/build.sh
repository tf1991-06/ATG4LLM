#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
gcc -O3 -ffp-contract=off -shared -fPIC rounding.c -lm -o rounding.so
gcc -O3 -mavx2 -mfma -ffp-contract=fast -fopenmp -shared -fPIC mdelta.c -lm -o mdelta.so
gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -fPIC -shared threshold.c -lm -o threshold_native.so
gcc -O3 -mavx2 -mfma -ffast-math -fopenmp -shared -fPIC vocab.c -lm -o vocab_native.so
gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -shared -fPIC pilot.c -lm -o pilot_native.so
