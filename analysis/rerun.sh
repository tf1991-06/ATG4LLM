#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../experiment"
test -e state/test.pt && test -e results/ptb_tokens.npz || {
    echo 'Run experiment/reproduce.sh first.' >&2
    exit 1
}
source env.sh
export FAST_DELTA=1 STREAM=1 PYTHONPATH=".:${PYTHONPATH:-}"
python ../analysis/ablate_score.py
python ../analysis/ptb_masks.py
CORES=5 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python -u ../analysis/budget_study.py
export CORES=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -u ../analysis/format_control.py
python -u ../analysis/wikitext.py
python ../analysis/wiki_summary.py results/wikilines.csv
