#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source setup.sh
export M="${1:-2B}"
P="${PYTHON:-python}"
runstep() {
    local stage="$1"
    shift
    echo "$(date +%T) $stage $M $*"
    local logfile="../run/$M/$stage.log"
    "$P" -u "$@" > "$logfile" 2>&1 || { tail "$logfile"; exit 1; }
    tail -n 1 "$logfile"
}
case "$M" in
    2B) samples=1664 ;;
    4B) samples=512 ;;
    9B) samples=256 ;;
    *) echo 'Use bash run.sh 2B, 4B or 9B' >&2; exit 2 ;;
esac
mkdir -p "../run/$M"
runstep train train.py
runstep fit states.py fit
if [[ "$M" == 2B ]]; then
    CORES=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 runstep cal calibration.py
else
    runstep cal calibration.py
fi
runstep base states.py base
runstep orig evaluate.py base
runstep whitespace newline.py score
runstep test states.py test 872 "$samples" "$samples"
runstep eval evaluate.py selected
runstep statistics analysis.py "$M"
