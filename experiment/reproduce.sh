#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if test -e results || test -e state; then
  echo "Use a separate copy of this package and move the results/ and state/ folders aside before retraining." >&2
  exit 1
fi
mkdir results state
source env.sh
export FAST_DELTA=1 STREAM=1
python bootstrap.py --direct
python nlp/data.py
bash build.sh
CORES=5 python -u train.py
CORES=5 python -u make_states.py learn
CORES=5 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python -u matched.py score
CORES=5 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python -u matched.py calibrate
export CORES=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
python -u make_states.py base
python -u make_states.py plain
python -u make_states.py test
python -u eval_new.py ptb
python -u eval_new.py sst
python -u eval_new.py confirm
CORES=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python -u sweep_new.py
CORES=5 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python -u direct_ptb.py
python aggregate.py
python retained.py
python reanalyze.py --extract results --output results/summary
