set -eu
gcc -O3 -ffp-contract=off -shared -fPIC rounding.c -lm -o rounding.so
gcc -O3 -mavx2 -mfma -ffp-contract=fast -fopenmp -shared -fPIC fast/delta.c -lm -o fast/delta.so
gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -fPIC -shared threshold.c -lm -o threshold_native.so
gcc -O3 -mavx2 -mfma -ffast-math -fopenmp -shared -fPIC vocab.c -lm -o vocab_native.so
OMP_NUM_THREADS=2 python threshold.py
OMP_NUM_THREADS=2 python vocab.py
